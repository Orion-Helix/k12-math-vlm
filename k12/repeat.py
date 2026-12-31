"""Fixed SFT checkpoint, paired random seeds. Varies rollouts, not the synthetic holdout."""

import argparse
import json
import shutil
from pathlib import Path
from statistics import mean, stdev
import torch
from .data import read, write, sha
from .model import Cache, MathLM
from .eval import predictions
from .train import train, restore


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="cpu")
    p.add_argument("--weights", default="weights/mac")
    p.add_argument("--report", default="reports/repeated")
    a = p.parse_args()
    wd = Path(a.weights)
    out = Path(a.report)
    out.mkdir(exist_ok=True, parents=True)
    config = json.loads(Path("configs/mac.json").read_text())
    results = []
    rows = [r for r in read("data/items.jsonl") if r["split"] == "test"]
    torch.set_num_threads(4)
    cache = Cache()
    for seed in (42, 43, 44, 45, 46):
        root = wd if seed == 42 else wd.parent / "repeated" / str(seed)
        if seed != 42:
            root.mkdir(exist_ok=True, parents=True)
            if not (root / "sft.pt").exists():
                shutil.copyfile(wd / "sft.pt", root / "sft.pt")
            assert sha(wd / "sft.pt") == sha(root / "sft.pt")
            train(
                dict(config, seed=seed), root, a.device, ["grpo", "gspo"], resume=True
            )
        for stage in ("grpo", "gspo"):
            model = MathLM().to(a.device).eval()
            restore(root / f"{stage}.pt", model)
            pred = predictions(model, cache, rows, ["clear"], 24)
            write(out / f"{seed}.{stage}.jsonl", pred)
            log = read(root / f"{stage}.jsonl")
            results.append(
                dict(
                    seed=seed,
                    policy=stage,
                    n=len(pred),
                    hits=sum(r["clear"]["correct"] for r in pred),
                    active=sum(r["mixed"] for r in log),
                    updates=sum(r["updates"] for r in log),
                )
            )
            write(out / "runs.jsonl", results)
    stats = {}
    for stage in ("grpo", "gspo"):
        scores = [r["hits"] / r["n"] for r in results if r["policy"] == stage]
        stats[stage] = {
            "mean": mean(scores),
            "sd": stdev(scores),
            "min": min(scores),
            "max": max(scores),
        }
    (out / "summary.json").write_text(json.dumps(stats, indent=2))
    print(stats)


if __name__ == "__main__":
    main()
