"""Audit the recorded SFT outputs and render a self-contained HTML report without weights."""

import base64
import csv
import json
from pathlib import Path
from statistics import mean, stdev
from tempfile import TemporaryDirectory
from .data import make_records, read
from .reward import number, grade
from .verify import execute


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def replay(folder):
    src = Path("results")
    test = load(src / "chart.json")
    with (src / "sft.csv").open(encoding="utf-8", newline="") as stream:
        raw = list(csv.DictReader(stream))
    original = {r["id"]: r for r in make_records(folder) if r["split"] == "test"}
    if len(raw) != len(original) or {p["id"] for p in raw} != set(original):
        raise ValueError("Recorded IDs differ from generated holdout")
    examples = []
    imgs = {}
    hits = {k: 0 for k in ("clear", "blur", "missing", "wrong", "text", "reason")}
    recomputed = 0
    for p in raw:
        row = original[p["id"]]
        step = p["reason"].replace("|", "\n")
        for view in hits:
            score, _ = grade(
                step if view == "reason" else p[view],
                row["answer"],
                thinking=view == "reason",
            )
            hits[view] += int(score == 3)
        result = execute(row["q"], step)
        ok = result == number(row["answer"])
        recomputed += int(ok)
        status = (
            "step"
            if not ok
            else "ok"
            if grade(step, row["answer"], thinking=True)[0] == 3
            else "fixed"
        )
        for image in [row["image"], row["wrong"]]:
            if image not in imgs:
                imgs[image] = "data:image/png;base64," + base64.b64encode(
                    (Path(folder) / image).read_bytes()
                ).decode("ascii")
        examples.append(
            dict(
                key=p["id"],
                q=row["q"],
                answer=row["answer"],
                direct=p["clear"],
                step=step,
                executed=result,
                state=status,
                image=row["image"],
                wrong=row["wrong"],
                foil=row["foil"],
                prediction=p["wrong"],
            )
        )
    for key, value in hits.items():
        if value != round(test["sft"][key] * len(raw)):
            raise ValueError(f"Mismatch in {key}")
    print("SFT", hits, "recomputed", recomputed, "n", len(raw))
    return test, examples, imgs, recomputed


def main():
    with TemporaryDirectory() as folder:
        test, examples, imgs, recomputed = replay(folder)
    geo = load("results/geometry.json")["test"]
    runs = read("results/runs.jsonl")
    rl = {}
    for stage in ["grpo", "gspo"]:
        scores = [r["hits"] / r["n"] for r in runs if r["policy"] == stage]
        rl[stage] = dict(mean=mean(scores), sd=stdev(scores))
    verify = {"executed": recomputed / len(examples)}
    n = test["sft"]["n"]

    def pct(x):
        return f"{x * 100:.1f}%"

    def score(x):
        return f"{round(x * n)} / {n}"

    table = "".join(
        "<tr><td>"
        + name
        + "</td>"
        + "".join(
            f"<td>{pct(test[stage][k])}</td>"
            for k in ["clear", "blur", "missing", "wrong", "text", "reason"]
        )
        + "</tr>"
        for name, stage in [
            ("投影对齐", "align"),
            ("混合 SFT", "sft"),
            ("GRPO", "grpo"),
            ("GSPO", "gspo"),
        ]
    )
    gap = test["sft"]["paired"]
    ext = test["sft"]["external"]
    content = Path("docs/report.tpl").read_text(encoding="utf8")
    slots = dict(
        table=table,
        directPct=pct(test["sft"]["clear"]),
        reasonPct=pct(test["sft"]["reason"]),
        geoHits=geo["clear"],
        geo=f"{geo['clear']} / {geo['n']}",
        gpct=pct(geo["clear"] / geo["n"]),
        missing=geo["missing"],
        prior=geo["prior_hits"],
        clear=score(test["sft"]["clear"]),
        reason=score(test["sft"]["reason"]),
        executed=score(verify["executed"]),
        fixed=pct(verify["executed"]),
        gap=round(gap["gap"] * 100, 1),
        lo=round(gap["lo"] * 100, 1),
        hi=round(gap["hi"] * 100, 1),
        ext=f"{ext['strict_numeric_hits']} / {ext['numeric']}",
        grpo=pct(rl["grpo"]["mean"]),
        gspo=pct(rl["gspo"]["mean"]),
        gsd=round(rl["grpo"]["sd"] * 100, 2),
        ssd=round(rl["gspo"]["sd"] * 100, 2),
        images=json.dumps(imgs),
        examples=json.dumps(examples, ensure_ascii=False).replace("<", "\\u003c"),
    )
    for k, v in slots.items():
        content = content.replace("@@" + k + "@@", str(v))
    assert "@@" not in content
    Path("reports").mkdir(exist_ok=True)
    Path("reports/index.html").write_text(content, encoding="utf8")
    print("reports/index.html")


if __name__ == "__main__":
    main()
