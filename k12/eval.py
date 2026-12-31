"""Unconstrained greedy generation, never teacher-forced evaluation."""

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path
from statistics import mean

import torch

from .data import read, sha, write
from .model import Cache, MathLM
from .reward import grade, number
from .train import restore


def bootstrap(rows, x="clear", y="wrong", reps=2000):
    grouped = defaultdict(list)
    for r in rows:
        grouped[r["group"]].append(int(r[x]["correct"]) - int(r[y]["correct"]))
    diffs = list(map(mean, grouped.values()))
    randomizer = random.Random(439)
    runs = sorted(mean(randomizer.choices(diffs, k=len(diffs))) for _ in range(reps))
    return dict(
        gap=mean(diffs),
        lo=runs[int(0.025 * reps)],
        hi=runs[int(0.975 * reps)],
        groups=len(grouped),
    )


def summary(rows):
    metrics = {}
    for view in ["clear", "blur", "missing", "wrong", "text", "reason"]:
        metrics[view] = mean(r[view]["correct"] for r in rows)
    metrics.update(
        n=len(rows),
        parsed=mean(r["clear"]["valid"] for r in rows),
        follows_foil=mean(r["wrong"]["foil"] for r in rows),
        exact_step=mean(r["reason"]["step"] for r in rows),
        by_op=[
            mean(r["clear"]["correct"] for r in rows if r["op"] == op)
            for op in range(4)
        ],
        paired=bootstrap(rows),
        paired_missing=bootstrap(rows, y="missing"),
    )
    return metrics


@torch.inference_mode()
def predictions(model, cache, rows, views, batch):
    out = [
        {
            k: r[k]
            for k in ["id", "image", "group", "q", "answer", "wrong", "foil", "op"]
            if k in r
        }
        for r in rows
    ]
    for view in views:
        reason = view == "reason"
        questions = model.questions(rows, view, [reason] * len(rows))
        order = sorted(range(len(rows)), key=lambda j: len(questions[j]))
        for i in range(0, len(order), batch):
            ids = order[i : i + batch]
            images = cache.get([rows[j] for j in ids], view, model.device)
            samples = model.generate(
                [questions[j] for j in ids], images, max_new=24 if reason else 10
            )
            for j, s in zip(ids, samples):
                text = model.text(s)
                score, pred = grade(text, rows[j]["answer"], s[-1] == 2, reason)
                d = dict(text=text, valid=score > 0, correct=score == 3)
                if view == "wrong":
                    d["foil"] = pred is not None and number(pred) == number(
                        rows[j]["foil"]
                    )
                if reason:
                    d["step"] = score == 3 and text.splitlines()[0] == rows[j]["step"]
                out[j][view] = d
    return out


def evaluate(args):
    torch.set_num_threads(4)
    cache = Cache()
    wd = Path(args.weights)
    out = Path(args.report)
    out.mkdir(parents=True, exist_ok=True)
    rows = [r for r in read("data/items.jsonl") if r["split"] == args.split]
    ext = read("data/external.jsonl")
    all_stats = {}
    for stage in args.stages:
        ck = wd / f"{stage}.pt"
        full = torch.load(ck, weights_only=True, map_location="cpu")["meta"]["config"][
            "full"
        ]
        model = MathLM(full)
        meta = restore(ck, model)
        model.to(args.device).eval()
        assert meta["stage"] == stage
        p = predictions(
            model,
            cache,
            rows,
            ["clear", "blur", "missing", "wrong", "text", "reason"],
            args.batch,
        )
        write(out / f"{stage}.{args.split}.jsonl", p)
        stats = summary(p)
        stats["checkpoint"] = sha(ck)
        print(
            stage,
            {k: round(v, 3) for k, v in stats.items() if isinstance(v, float)},
            stats["by_op"],
            flush=True,
        )
        if args.external and ext:
            external = predictions(model, cache, ext, ["clear"], args.batch)
            write(out / f"{stage}.external.jsonl", external)
            stats["external"] = dict(
                n=len(external),
                strict_numeric_hits=sum(r["clear"]["correct"] for r in external),
                numeric=sum(number(r["answer"]) is not None for r in external),
                valid=sum(r["clear"]["valid"] for r in external),
            )
        all_stats[stage] = stats
        (out / f"{args.split}.json").write_text(json.dumps(all_stats, indent=2))
    return all_stats


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--weights", default="weights/mac")
    p.add_argument("--report", default="reports/mac")
    p.add_argument("--device", default="cpu")
    p.add_argument("--split", choices=["test", "dev"], default="test")
    p.add_argument("--batch", type=int, default=24)
    p.add_argument("--stages", nargs="+", default=["align", "sft", "grpo", "gspo"])
    p.add_argument("--external", action="store_true")
    evaluate(p.parse_args())
