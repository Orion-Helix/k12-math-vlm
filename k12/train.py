"""Local curriculum. Stage snapshots are portable across CPU, MPS and CUDA."""

import argparse
import json
import random
import time
from pathlib import Path

import torch
from torch.nn import functional as F

from .data import read, sha
from .model import Cache, MathLM, response


def save(model, path, meta, opt=None, rng=None):
    state = dict(weights=model.state_dict(), meta=meta)
    if opt is not None:
        state.update(
            opt=opt.state_dict(), rng=rng.getstate(), cpu=torch.get_rng_state()
        )
    tmp = path.with_suffix(".partial")
    torch.save(state, tmp)
    tmp.replace(path)


def restore(path, model, opt=None, rng=None):
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    if ckpt["meta"]["data"] != sha("data/items.jsonl"):
        raise ValueError("different corpus")
    if ckpt["meta"]["config"]["full"] != model.bridge.full:
        raise ValueError("different prefix configuration")
    model.load_state_dict(ckpt["weights"], strict=True)
    if opt is not None:
        opt.load_state_dict(ckpt["opt"])
        rng.setstate(ckpt["rng"])
        torch.set_rng_state(ckpt["cpu"])
    return ckpt["meta"]


def supervised(model, cache, stage, rows, i):
    if stage == "cpt":
        # Text-domain continual LM, predict the entire math paragraph after BOS.
        q = [[1] for _ in rows]
        a = [
            model.encode(
                f"左列{r['a']}格，右列{r['b']}格。" + r["q"] + response(r, True)
            )
            + [2]
            for r in rows
        ]
        images = None
    else:
        think = [stage == "sft" and j % 4 != 0 for j in range(len(rows))]
        view = "text" if stage == "sft" and i % 5 == 0 else "clear"
        q = model.questions(rows, view, think)
        a = [model.encode(response(r, t)) + [2] for r, t in zip(rows, think)]
        images = cache.get(rows, view, model.device)
    lp, mask, slots = model.score(q, a, images)
    nll = -lp.sum() / mask.sum()
    aux = nll.new_zeros(())
    if slots is not None:
        target = torch.tensor(
            [[r["a"] - 1, r["b"] - 1] for r in rows], device=model.device
        )
        aux = F.cross_entropy(slots.flatten(0, 1), target.flatten())
    loss = nll + aux * (1 if stage == "align" else 0.25)
    return loss, {"nll": float(nll.detach()), "slot_ce": float(aux.detach())}


def record(path, entry):
    with path.open("a", encoding="utf8") as f:
        f.write(json.dumps(entry, allow_nan=False) + "\n")


def train(cfg, out, device, stages, resume=False):
    torch.set_num_threads(4)
    if cfg["batch"] % 4:
        raise ValueError("SFT needs batch divisible by 4")
    out = Path(out)
    out.mkdir(exist_ok=True, parents=True)
    cache = Cache()
    rows = [r for r in read("data/items.jsonl") if r["split"] == "train"]
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError("duplicate training item")
    data = sha("data/items.jsonl")
    for stage in stages:
        seed = cfg["seed"] + ["cpt", "align", "sft", "grpo", "gspo"].index(stage)
        if stage == "gspo":
            seed -= 1
        torch.manual_seed(seed)
        rng = random.Random(seed)
        model = MathLM(cfg["full"]).to(device)
        rl = stage in ["grpo", "gspo"]
        name = "rl" if rl else stage
        prev = {"align": "cpt", "sft": "align", "rl": "sft"}.get(name)
        if prev:
            restore(out / f"{prev}.pt", model)
        model.set_stage(name)
        if rl:
            from .rl import PolicyStep

            policy = PolicyStep(model, cfg, cache)
        params = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=cfg["lr"][name], weight_decay=0.01)
        n = cfg[name]
        if n < 1:
            raise ValueError("stage requires at least one step")
        path = out / f"{stage}.pt"
        latest = out / f"{stage}.resume"
        log = out / f"{stage}.jsonl"
        start = 0
        if resume and latest.exists():
            meta = restore(latest, model, opt, rng)
            if meta["config"] != cfg:
                raise ValueError("resume config mismatch")
            start = meta["step"]
            if log.exists():
                from .data import write

                write(log, [r for r in read(log) if r["step"] <= start])
        elif path.exists() or latest.exists() or log.exists():
            raise FileExistsError(
                f"Existing run {stage}, use --resume or choose a new --out"
            )
        print(
            stage,
            "trainable",
            sum(p.numel() for p in params),
            "start",
            start,
            flush=True,
        )
        t = time.perf_counter()
        for i in range(start + 1, n + 1):
            if rl:
                op = rng.randrange(4)
                pool = [r for r in rows if r["op"] == op]
                # One example per distinct fact in a group of prompts.
                unique = {}
                rng.shuffle(pool)
                for r in pool:
                    unique.setdefault(r["group"], r)
                batch = rng.sample(list(unique.values()), cfg["prompts"])
                stats = policy.update(model, batch, stage, opt)
            else:
                batch = rng.sample(rows, cfg["batch"])
                opt.zero_grad(set_to_none=True)
                loss, stats = supervised(model, cache, stage, batch, i)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
                opt.step()
            entry = dict(
                stage=stage, step=i, elapsed=round(time.perf_counter() - t, 3), **stats
            )
            record(log, entry)
            if i == 1 or i % 20 == 0 or i == n:
                print(entry, flush=True)
            if i % 50 == 0 or i == n:
                meta = dict(
                    stage=stage,
                    step=i,
                    config=cfg,
                    data=data,
                    trainable=sum(p.numel() for p in params),
                )
                save(model, latest, meta, opt, rng)
        save(model, path, meta)
        if rl:
            policy.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/mac.json")
    p.add_argument("--device", default="cpu")
    p.add_argument("--out", default="weights/mac")
    p.add_argument(
        "--stages",
        nargs="+",
        default=["cpt", "align", "sft", "grpo", "gspo"],
        choices=["cpt", "align", "sft", "grpo", "gspo"],
    )
    p.add_argument("--resume", action="store_true")
    a = p.parse_args()
    train(json.loads(Path(a.config).read_text()), a.out, a.device, a.stages, a.resume)
