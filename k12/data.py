"""A small counterfactual chart benchmark. No test pixels or answers in training."""

import hashlib
import io
import json
import random
from itertools import combinations
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter

OPS = ["左列有多少格？", "右列有多少格？", "两列一共有多少格？", "两列相差多少格？"]


def arithmetic(a, b, op):
    return (a, b, a + b, abs(a - b))[op]


def chart(a, b, source, style):
    rng = random.Random(743 + style)
    colors = [
        ("#1866b5", "#cd571c"),
        ("#21715d", "#923c83"),
        ("#6449a5", "#e68913"),
        ("#168584", "#cd345b"),
    ]
    im = Image.new("RGB", (224, 224), "white")
    draw = ImageDraw.Draw(im)
    w = rng.randrange(38, 65)
    for side, n in enumerate([a, b]):
        x = (62 if side == 0 else 162) + rng.randrange(-8, 9)
        for i in range(9):
            y = 203 - i * 21
            xy = (x - w // 2, y - 17, x + w // 2, y)
            if source == "tiles":
                draw.rounded_rectangle(
                    xy,
                    3,
                    fill=colors[style % 4][side] if i < n else "#f4f5f8",
                    outline="#c8d0da",
                )
            elif i < n:
                draw.rectangle(xy, fill=colors[style % 4][side])
    draw.line((12, 208, 212, 208), fill="#455364", width=2)
    return im


def make_records(folder):
    directory = Path(folder)
    (directory / "images").mkdir(exist_ok=True, parents=True)
    # Deterministic holdout of unordered pairs, balanced across low/high counts.
    dev = {(1, 4), (2, 6), (3, 8), (7, 9)}
    test = {(1, 2), (3, 5), (4, 7), (2, 8), (4, 9), (5, 9)}
    rows = []
    for low, high in combinations(range(1, 10), 2):
        group = f"{low}-{high}"
        split = (
            "test" if (low, high) in test else "dev" if (low, high) in dev else "train"
        )
        for a, b in [(low, high), (high, low)]:
            for source in ["tiles", "bars"]:
                for style in range(4) if split == "train" else [0, 1]:
                    stem = f"{source}_{style}_{a}_{b}"
                    file = f"images/{stem}.png"
                    chart(a, b, source, style).save(directory / file)
                    for op, q in enumerate(OPS):
                        answer = str(arithmetic(a, b, op))
                        step = [
                            f"左列{a}格",
                            f"右列{b}格",
                            f"{a}+{b}={answer}",
                            f"{high}-{low}={answer}",
                        ][op]
                        rows.append(
                            dict(
                                id=f"{stem}_{op}",
                                group=group,
                                source=source,
                                style=style,
                                split=split,
                                image=file,
                                a=a,
                                b=b,
                                op=op,
                                q=q,
                                step=step,
                                answer=answer,
                            )
                        )
    for r in rows:
        if r["split"] == "train":
            continue
        candidates = [
            s
            for s in rows
            if s["split"] == r["split"]
            and s["op"] == r["op"]
            and s["source"] == r["source"]
            and s["style"] == r["style"]
            and s["answer"] != r["answer"]
        ]
        s = random.Random(r["id"]).choice(candidates)
        r.update(wrong=s["image"], foil=s["answer"])
    write(directory / "items.jsonl", rows)
    return rows


def write(path, rows):
    Path(path).write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf8"
    )


def read(path):
    return [
        json.loads(l)
        for l in Path(path).read_text(encoding="utf8").splitlines()
        if l.strip()
    ]


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for part in iter(lambda: f.read(1024 * 1024), b""):
            h.update(part)
    return h.hexdigest()


def vista(folder, limit):
    import pyarrow.parquet as pq

    paths = sorted(Path("local/eval/data").glob("testmini*.parquet"))
    if not paths:
        raise FileNotFoundError("Missing testmini parquet")
    result = []
    for chunk in pq.ParquetFile(paths[0]).iter_batches(batch_size=32):
        for row in chunk.to_pylist():
            if len(result) >= limit:
                return result
            key = "mathvista_" + row["pid"]
            name = f"images/{key}.png"
            im = Image.open(io.BytesIO(row["decoded_image"]["bytes"])).convert("RGB")
            im.thumbnail((512, 512))
            im.save(Path(folder) / name)
            q = row["question"]
            choices = row["choices"] or []
            if choices:
                q += " Options: " + " | ".join(choices) + " . Reply with the value."
            result.append(
                dict(
                    id=key,
                    source="MathVista",
                    group=key,
                    split="external",
                    image=name,
                    q=q,
                    answer=row["answer"],
                    choices=choices,
                    precision=row.get("precision"),
                )
            )
    return result


def prepare(device, limit):
    import torch
    from transformers import CLIPImageProcessor, CLIPVisionModel

    torch.set_num_threads(4)
    rows = make_records("data")
    ext = vista("data", limit) if limit else []
    write("data/external.jsonl", ext)
    model = (
        CLIPVisionModel.from_pretrained("assets/clip", local_files_only=True)
        .requires_grad_(False)
        .eval()
        .to(device)
    )
    processor = CLIPImageProcessor.from_pretrained("assets/clip", local_files_only=True)
    keys = sorted(
        set(
            [r["image"] for r in rows + ext]
            + ["blur:" + r["image"] for r in rows if r["split"] != "train"]
        )
    )
    values = []
    with torch.inference_mode():
        for i in range(0, len(keys), 16):
            images = []
            for key in keys[i : i + 16]:
                im = Image.open(Path("data") / key.split(":")[-1]).convert("RGB")
                if key.startswith("blur:"):
                    im = im.filter(ImageFilter.GaussianBlur(3))
                images.append(im)
            x = processor(images=images, return_tensors="pt").pixel_values
            z = model(x.to(device)).last_hidden_state[:, 1:]
            assert z.shape[1:] == (196, 768)
            values.append(z.half().cpu())
            if i % 80 == 0:
                print(i, len(keys), flush=True)
    packed = torch.cat(values)
    assert packed.isfinite().all()
    torch.save(
        dict(
            keys=keys,
            patches=packed,
            items=sha("data/items.jsonl"),
            external=sha("data/external.jsonl"),
            model=sha("assets/clip/pytorch_model.bin"),
            pixels={
                k: sha(Path("data") / k) for k in keys if not k.startswith("blur:")
            },
        ),
        "data/clip.pt",
    )
    print(len(rows), len(ext), packed.shape)


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--device", default="cpu")
    p.add_argument("--external", default=0, type=int)
    p.add_argument(
        "--charts-only",
        action="store_true",
        help="Generate raw charts without loading CLIP",
    )
    a = p.parse_args()
    if a.charts_only:
        print(len(make_records("data")), "chart prompts")
    else:
        prepare(a.device, a.external)
