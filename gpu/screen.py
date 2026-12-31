"""Train-only adaptive screening. Stop at the first mixed group and check two independent parameter updates."""

import argparse
import random
from pathlib import Path
import torch
from k12.data import read, write, sha
from k12.reward import grade
from .qwen import Runner
from .train import load, update_rl, snapshot


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="cuda")
    p.add_argument("--source", default="weights/qwen-pilot/sft.pt")
    p.add_argument("--out", default="weights/screen")
    p.add_argument("--limit", default=24, type=int)
    a = p.parse_args()
    if a.device == "mps":
        torch.mps.set_per_process_memory_fraction(0.88)
    torch.set_num_threads(4)
    torch.manual_seed(131)
    rnd = random.Random(131)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    meta = torch.load(a.source, map_location="cpu", weights_only=True)["meta"]
    assert (
        meta["stage"] == "sft"
        and meta["geo"] == sha("data/geo/train.jsonl")
        and meta["chart"] == sha("data/items.jsonl")
    )
    cfg = meta["config"]
    m = Runner(a.device, meta["tiny"], cfg["rank"], cfg["layers"], pixels=cfg["pixels"])
    load(m, a.source, meta)
    m.snapshot()
    geo = read("data/geo/train.jsonl")
    charts = [r for r in read("data/items.jsonl") if r["split"] == "train"]
    rnd.shuffle(geo)
    rnd.shuffle(charts)
    records = []
    for i in range(a.limit):
        row = (geo if i % 2 == 0 else charts)[i // 2]
        ys = m.sample(m.prompt(row), cfg["k"], cfg["temperature"])
        answers = [m.decode(y) for y in ys]
        scores = [
            grade(s, row["answer"], y[-1] == m.eos)[0] for s, y in zip(answers, ys)
        ]
        records.append(
            dict(
                id=row["id"], answer=row["answer"], completions=answers, rewards=scores
            )
        )
        write(out / "rollouts.jsonl", records)
        print(row["id"], scores, flush=True)
        if min(scores) == 3 or max(scores) < 3:
            continue
        stats = []
        for kind in ["grpo", "gspo"]:
            load(m, a.source, meta)
            before = {k: v.detach().clone() for k, v in m.params().items()}
            opt = torch.optim.AdamW(m.params().values(), lr=cfg["rl_lr"])
            result = update_rl(m, opt, row, kind, cfg, samples=ys)
            result["delta_l2"] = (
                sum(
                    (v.detach() - before[k]).square().sum()
                    for k, v in m.params().items()
                )
                .sqrt()
                .item()
            )
            assert result["delta_l2"] > 0
            snapshot(
                m,
                opt,
                rnd,
                1,
                dict(stage=kind, parent=sha(a.source), sample=row["id"]),
                out / f"{kind}.pt",
            )
            print(result, flush=True)
            stats.append(result)
            write(out / "updates.jsonl", stats)
        return
    print("No mixed groups, no updates.")


if __name__ == "__main__":
    main()
