"""Full 196-patch projection on held-out Geometry3K. Do not reuse the synthetic count head."""

import argparse
import json
import random
import time
from collections import Counter
from pathlib import Path
from statistics import mean

import torch

from .data import read, sha, write
from .model import MathLM
from .reward import grade, number
from .train import record


class GeometryLM(MathLM):
    def __init__(self):
        super().__init__(full=True)

    def prefix(self, images):
        if images is None:
            return None, None
        return self.bridge.proj(self.bridge.norm(images)) * 0.08, None


class GeoCache:
    def __init__(self):
        obj = torch.load("data/geo.pt", map_location="cpu", weights_only=True)
        for file, digest in obj["splits"].items():
            if sha(Path("data/geo") / file) != digest:
                raise ValueError("mismatched geometry cache")
        self.idx = {k: i for i, k in enumerate(obj["keys"])}
        self.patches = obj["patches"]

    def get(self, rows, device):
        return self.patches[[self.idx[r["image"]] for r in rows]].to(
            device, dtype=torch.float32
        )


def train(model, cache, trainset, root, epochs, seed, device):
    rng = random.Random(seed)
    t = time.perf_counter()
    steps = 0
    for stage in ["align", "sft"]:
        model.set_stage(stage)
        model.bridge.readout.requires_grad_(False)
        params = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=0.0008 if stage == "align" else 0.000065)
        for epoch in range(1 if stage == "align" else epochs):
            ordered = list(trainset)
            rng.shuffle(ordered)
            ordered.sort(key=lambda r: len(r["q"]) // 22)
            batches = [ordered[i : i + 8] for i in range(0, len(ordered), 8)]
            rng.shuffle(batches)
            for rows in batches:
                x = cache.get(rows, device)
                q = model.questions(rows, "clear", [False] * len(rows))
                ans = [model.encode("答案：" + r["answer"]) + [2] for r in rows]
                opt.zero_grad(set_to_none=True)
                lp, mask, _ = model.score(q, ans, x)
                loss = -lp.sum() / mask.sum()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
                opt.step()
                steps += 1
                stat = dict(
                    stage=stage,
                    epoch=epoch + 1,
                    step=steps,
                    nll=loss.item(),
                    elapsed=round(time.perf_counter() - t, 2),
                )
                record(root / "train.jsonl", stat)
                if steps % 40 == 0 or steps == 1:
                    print(stat, flush=True)
            path = root / f"{stage}.pt"
            tmp = path.with_suffix(".partial")
            torch.save(
                dict(
                    weights=model.state_dict(),
                    train_sha=sha("data/geo/train.jsonl"),
                    stage=stage,
                    epoch=epoch + 1,
                    seed=seed,
                ),
                tmp,
            )
            tmp.replace(path)


@torch.inference_mode()
def evaluate(model, cache, rows, device, out, prior):
    q = model.questions(rows, "clear", [False] * len(rows))
    order = sorted(range(len(q)), key=lambda i: len(q[i]))
    preds = [dict(id=r["id"], answer=r["answer"], topic=r["topic"]) for r in rows]
    for mode in ("clear", "missing"):
        for i in range(0, len(order), 24):
            idx = order[i : i + 24]
            x = cache.get([rows[j] for j in idx], device) if mode == "clear" else None
            samples = model.generate([q[j] for j in idx], x, max_new=14)
            for j, s in zip(idx, samples):
                text = model.text(s)
                score, _ = grade(text, rows[j]["answer"], s[-1] == 2)
                preds[j][mode] = dict(text=text, valid=score > 0, correct=score == 3)
        print(out, mode, sum(r[mode]["correct"] for r in preds), len(rows), flush=True)
    write(out, preds)
    return dict(
        n=len(rows),
        clear=sum(r["clear"]["correct"] for r in preds),
        missing=sum(r["missing"]["correct"] for r in preds),
        valid=sum(r["clear"]["valid"] for r in preds),
        prior_hits=sum(number(r["answer"]) == prior for r in rows),
        prior=str(prior),
        by_topic={
            topic: mean(r["clear"]["correct"] for r in preds if r["topic"] == topic)
            for topic in sorted(set(r["topic"] for r in rows))
        },
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="cpu")
    p.add_argument("--out", default="weights/geometry")
    p.add_argument("--report", default="reports/geometry")
    p.add_argument("--epochs", default=2, type=int)
    p.add_argument("--seed", default=73, type=int)
    p.add_argument("--eval-only", action="store_true")
    a = p.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(a.seed)
    root = Path(a.out)
    root.mkdir(parents=True, exist_ok=True)
    report = Path(a.report)
    report.mkdir(parents=True, exist_ok=True)
    trainset = read("data/geo/train.jsonl")
    prior = Counter(number(r["answer"]) for r in trainset).most_common(1)[0][0]
    cache = GeoCache()
    model = GeometryLM().to(a.device)
    if not a.eval_only:
        if (root / "train.jsonl").exists():
            raise FileExistsError("use a fresh run directory")
        train(model, cache, trainset, root, a.epochs, a.seed, a.device)
    ck = torch.load(root / "sft.pt", weights_only=True, map_location="cpu")
    assert ck["train_sha"] == sha("data/geo/train.jsonl")
    model.load_state_dict(ck["weights"])
    results = {}
    for split in ["validation", "test"]:
        rows = read(f"data/geo/{split}.jsonl")
        results[split] = evaluate(
            model.eval(), cache, rows, a.device, report / f"{split}.jsonl", prior
        )
        (report / "results.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
