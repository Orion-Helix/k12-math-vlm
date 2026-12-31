"""Post-hoc verification on the four supported chart templates. Never pass a record or target to a solver."""

import argparse
import json
import re
from pathlib import Path
from statistics import mean

from .data import read, write
from .reward import number


def operation(question):
    if "一共" in question:
        return "sum"
    if "相差" in question:
        return "diff"
    if "左列" in question and "右列" not in question:
        return "left"
    if "右列" in question and "左列" not in question:
        return "right"
    return None


def execute(question, text):
    op = operation(question)
    first = text.partition("\n")[0]
    if op in ("left", "right"):
        m = re.fullmatch(("左" if op == "left" else "右") + r"列([1-9])格", first)
        return int(m[1]) if m else None
    m = re.fullmatch(r"([1-9])([+-])([1-9])=([0-9]{1,2})", first)
    if not m:
        return None
    a, b = int(m[1]), int(m[3])
    if op == "sum" and m[2] == "+":
        return a + b
    if op == "diff" and m[2] == "-":
        return abs(a - b)
    return None


def posterior(question, left, right):
    # Marginalize all 81 operand pairs. No use of answer keys, operand metadata or file names.
    op = operation(question)
    if not op:
        return None, 0.0
    probs = [0.0] * 19
    for a, p in enumerate(left, 1):
        for b, q in enumerate(right, 1):
            value = {"left": a, "right": b, "sum": a + b, "diff": abs(a - b)}[op]
            probs[value] += p * q
    return probs.index(max(probs)), max(probs)


def verify(device, weights, report):
    import torch

    from .model import Cache, MathLM
    from .train import restore

    torch.set_num_threads(4)
    root = Path(report)
    cache = Cache()
    model = MathLM().to(device).eval()
    restore(Path(weights) / "sft.pt", model)
    for split in ["dev", "test"]:
        rows = [r for r in read("data/items.jsonl") if r["split"] == split]
        raw = read(root / f"sft.{split}.jsonl")
        assert [r["id"] for r in rows] == [r["id"] for r in raw]
        out = [
            dict(
                id=r["id"],
                group=r["group"],
                question=r["q"],
                answer=r["answer"],
                step=p["reason"]["text"],
                executed=execute(r["q"], p["reason"]["text"]),
            )
            for r, p in zip(rows, raw)
        ]
        with torch.no_grad():
            for view in ["clear", "blur", "wrong"]:
                for i in range(0, len(rows), 32):
                    x = cache.get(rows[i : i + 32], view, device)
                    _, logits = model.prefix(x)
                    for d, probs in zip(out[i : i + 32], logits.softmax(-1).tolist()):
                        pred, prob = posterior(d["question"], *probs)
                        d[view] = dict(
                            value=pred,
                            prob=prob,
                            counts=[z.index(max(z)) + 1 for z in probs],
                        )
        write(root / f"verify.{split}.jsonl", out)
        stats = {
            v: mean(r[v]["value"] == number(r["answer"]) for r in out)
            for v in ["clear", "blur", "wrong"]
        }
        stats.update(
            n=len(out),
            executed=mean(r["executed"] == number(r["answer"]) for r in out),
            covered=mean(r["executed"] is not None for r in out),
        )
        (root / f"verify.{split}.json").write_text(json.dumps(stats, indent=2))
        print(split, stats)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="cpu")
    p.add_argument("--weights", default="weights/mac")
    p.add_argument("--report", default="reports/mac")
    a = p.parse_args()
    verify(a.device, a.weights, a.report)
