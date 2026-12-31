"""Memory-bounded LoRA training, independent SFT -> GRPO and SFT -> GSPO runs."""

import argparse
import json
import random
from pathlib import Path

import torch

from k12.data import read, sha, write
from k12.reward import grade
from k12.rl import group_advantages, objective, summarize

from .qwen import Runner


def update_sft(m, optimizer, items):
    optimizer.zero_grad(set_to_none=True)
    total = 0.0
    for row, think in items:
        lp = m.logp(m.prompt(row, think), m.target(row, think))
        loss = -lp.mean() / len(items)
        loss.backward()
        total += loss.detach().item()
    torch.nn.utils.clip_grad_norm_(
        list(m.params().values()), 1.0, error_if_nonfinite=True
    )
    optimizer.step()
    return {"nll": total, "updates": 1}


def update_rl(m, optimizer, row, kind, cfg, samples=None):
    temp = cfg["temperature"]
    x = m.prompt(row)
    ys = m.sample(x, cfg["k"], temp) if samples is None else samples
    scores = torch.tensor(
        [[grade(m.decode(t), row["answer"], t[-1] == m.eos)[0] for t in ys]],
        dtype=torch.float32,
    )
    adv, _ = group_advantages(scores)
    stats = summarize(scores, kind)
    stats.update(id=row["id"], updates=0, kl=0.0, clip=0.0)
    if not stats["mixed"]:
        return stats
    # Sequential recomputation allows one full-size activation graph at a time.
    with torch.no_grad():
        old = [m.logp(x, y, temp) for y in ys]
        with m.reference():
            ref = [m.logp(x, y, temp) for y in ys]
    for _ in range(cfg["epochs"]):
        optimizer.zero_grad(set_to_none=True)
        kls = []
        clips = []
        for j, y in enumerate(ys):
            lp = m.logp(x, y, temp)[None, :]
            loss, kl, clip = objective(
                lp,
                old[j][None, :],
                ref[j][None, :],
                torch.ones_like(lp),
                adv[0, j : j + 1].to(m.device),
                kind,
                cfg["beta"],
            )
            (loss / len(ys)).backward()
            kls.append(kl.item())
            clips.append(clip.item())
        torch.nn.utils.clip_grad_norm_(
            list(m.params().values()), 1.0, error_if_nonfinite=True
        )
        optimizer.step()
        stats.update(
            kl=sum(kls) / len(kls),
            clip=sum(clips) / len(clips),
            updates=stats["updates"] + 1,
        )
    return stats


def snapshot(m, opt, rng, step, meta, path):
    state = dict(
        params={k: v.detach().cpu() for k, v in m.params().items()},
        optimizer=opt.state_dict(),
        rng=rng.getstate(),
        cpu=torch.get_rng_state(),
        mps=torch.mps.get_rng_state() if m.device.type == "mps" else None,
        cuda=torch.cuda.get_rng_state() if m.device.type == "cuda" else None,
        step=step,
        meta=meta,
    )
    tmp = path.with_suffix(".partial")
    torch.save(state, tmp)
    tmp.replace(path)


def load(m, path, meta, opt=None, rng=None):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state["meta"] != meta:
        raise ValueError("training configuration, data or parent checkpoint changed")
    if set(m.params()) != set(state["params"]):
        raise ValueError("different adapter layout")
    with torch.no_grad():
        for key, param in m.params().items():
            param.copy_(state["params"][key])
    if opt is not None:
        opt.load_state_dict(state["optimizer"])
        rng.setstate(state["rng"])
        torch.set_rng_state(state["cpu"])
        if m.device.type == "cuda" and state["cuda"] is not None:
            torch.cuda.set_rng_state(state["cuda"])
        if m.device.type == "mps" and state["mps"] is not None:
            torch.mps.set_rng_state(state["mps"])
    return state["step"]


def evaluate(m, rows, path, views):
    output = []
    for r in rows:
        d = dict(id=r["id"], topic=r["topic"], answer=r["answer"])
        for view in views:
            x = m.prompt(r, view=view)
            y = m.sample(x)[0]
            text = m.decode(y)
            score, _ = grade(text, r["answer"], y[-1] == m.eos)
            d[view] = dict(text=text, correct=score == 3, valid=score > 0)
        output.append(d)
        if len(output) % 20 == 0:
            print(path.name, len(output), flush=True)
    write(path, output)
    metrics = {v: sum(r[v]["correct"] for r in output) for v in views}
    metrics["n"] = len(output)
    path.with_suffix(".json").write_text(json.dumps(metrics, indent=2))
    print(path.name, metrics, flush=True)
    return metrics


def run(cfg, out, tiny=False, test=None, device="cuda"):
    if device == "mps":
        torch.mps.set_per_process_memory_fraction(0.88)
    if not tiny and device == "cuda":
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise RuntimeError("Need CUDA with BF16")
        print(
            torch.cuda.get_device_name(),
            torch.cuda.get_device_properties(0).total_memory // 2**20,
            "MiB",
        )
    torch.set_num_threads(4)
    out = Path(out)
    out.mkdir(exist_ok=True, parents=True)
    torch.manual_seed(cfg["seed"])
    m = Runner(device, tiny, cfg["rank"], cfg["layers"], pixels=cfg["pixels"])
    print("trainable", sum(p.numel() for p in m.params().values()), flush=True)
    geo = read("data/geo/train.jsonl")
    charts = [r for r in read("data/items.jsonl") if r["split"] == "train"]
    valid = read("data/geo/validation.jsonl")[: cfg["validate"]]
    metadata = dict(
        config=cfg,
        tiny=tiny,
        geo=sha("data/geo/train.jsonl"),
        chart=sha("data/items.jsonl"),
        base=sha("assets/qwen/model.safetensors.index.json"),
    )
    sft = out / "sft.pt"
    if test is None and not (out / "base.validation.json").exists():
        evaluate(m, valid, out / "base.validation.jsonl", ["clear", "missing"])
    for stage in [test] if test else ["sft", "grpo", "gspo"]:
        rl = stage != "sft"
        path = out / f"{stage}.pt"
        if rl:
            completed = load(m, sft, dict(metadata, stage="sft", parent=None))
            if completed != cfg["sft"]:
                raise ValueError("finish SFT first")
            m.snapshot()
        meta = dict(metadata, stage=stage, parent=sha(sft) if rl else None)
        n = cfg["rl"] if rl else cfg["sft"]
        if test:
            if load(m, path, meta) != n:
                raise RuntimeError("incomplete run")
            evaluate(
                m,
                read("data/geo/test.jsonl"),
                out / f"{stage}.test.jsonl",
                ["clear", "blur", "missing"],
            )
            return
        seed = cfg["seed"] + int(rl)
        rng = random.Random(seed)
        torch.manual_seed(seed)
        opt = torch.optim.AdamW(
            m.params().values(), lr=cfg["rl_lr"] if rl else cfg["lr"]
        )
        start = load(m, path, meta, opt, rng) if path.exists() else 0
        log = out / f"{stage}.jsonl"
        records = [r for r in read(log) if r["step"] <= start] if log.exists() else []
        if len(records) != start:
            raise ValueError("history/checkpoint mismatch")
        print(stage, "resume", start, "target", n, flush=True)
        for i in range(start + 1, n + 1):
            if rl:
                stats = update_rl(m, opt, rng.choice(geo), stage, cfg)
            else:
                # Real records contain no rationale. Use verified derivations only on the chart subset.
                items = [(r, False) for r in rng.sample(geo, 3)] + [
                    (rng.choice(charts), i % 4 != 0)
                ]
                stats = update_sft(m, opt, items)
            records.append(dict(step=i, **stats))
            if i % cfg["save_every"] == 0 or i == n or i == 1:
                tmp = log.with_suffix(".tmp")
                write(tmp, records)
                tmp.replace(log)
                snapshot(m, opt, rng, i, meta, path)
                print(stage, i, stats, flush=True)
        if rl and not any(r["updates"] for r in records):
            print("WARNING: zero mixed groups. No RL updates.", flush=True)
        if not (out / f"{stage}.validation.json").exists():
            evaluate(m, valid, out / f"{stage}.validation.jsonl", ["clear", "missing"])
        if device == "cuda":
            print("peak MiB", torch.cuda.max_memory_allocated() // 2**20, flush=True)
    print(
        "Validation complete. Select one checkpoint before running --test.", flush=True
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/rtx.json")
    p.add_argument("--out", default="weights/qwen")
    p.add_argument("--tiny", action="store_true")
    p.add_argument("--device", choices=["mps", "cuda"], default="cuda")
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--test", choices=["sft", "grpo", "gspo"])
    a = p.parse_args()
    cfg = json.loads(Path(a.config).read_text())
    if a.tiny:
        cfg.update(sft=1, rl=1, k=2, validate=1, pixels=112**2)
    elif a.pilot:
        cfg.update(sft=8, rl=4, validate=4, save_every=2)
    run(
        cfg,
        a.out + ("-tiny" if a.tiny else "-pilot" if a.pilot else ""),
        a.tiny,
        a.test,
        "cpu" if a.tiny else a.device,
    )
