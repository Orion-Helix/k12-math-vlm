"""Preflight on real weights, no optimization. Same validation subset on both machines."""

import argparse
from pathlib import Path

import torch

from k12.data import read, write
from k12.reward import grade

from .qwen import Runner


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="cuda")
    p.add_argument("--n", type=int, default=32)
    p.add_argument("--out", default="reports/qwen-probe")
    a = p.parse_args()
    torch.set_num_threads(4)
    if a.device == "mps":
        torch.mps.set_per_process_memory_fraction(0.88)
        print("MPS recommended", torch.mps.recommended_max_memory(), flush=True)
    runner = Runner(a.device)
    print(
        "loaded",
        sum(p.numel() for p in runner.net.parameters()),
        "adapter",
        sum(p.numel() for p in runner.params().values()),
        flush=True,
    )
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = read("data/geo/validation.jsonl")[: a.n]
    results = []
    for i, r in enumerate(rows):
        d = dict(id=r["id"], answer=r["answer"])
        for v in ["clear", "missing"]:
            x = runner.prompt(r, view=v, legacy=True)
            y = runner.sample(x, limit=20)[0]
            txt = runner.decode(y)
            reward, _ = grade(txt, r["answer"], y[-1] == runner.eos)
            d[v] = dict(text=txt, correct=reward == 3, valid=reward > 0)
        results.append(d)
        write(out / "validation.jsonl", results)
        if (i + 1) % 4 == 0 or i == 0:
            print(
                i + 1,
                [sum(r[v]["correct"] for r in results) for v in ["clear", "missing"]],
                flush=True,
            )


if __name__ == "__main__":
    main()
