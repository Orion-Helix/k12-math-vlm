"""Prepare original Geometry3K splits; no cross-split images and no manufactured rationales."""

import hashlib
import io
import json
from collections import Counter
from pathlib import Path

from PIL import Image, ImageOps

from .data import read, sha, write
from .reward import number


def category(q):
    q = q.lower()
    for k, keywords in [
        ("area", ["area", "volume"]),
        ("angle", ["angle", "circ", "degree", "widehat"]),
        ("length", ["length", "overline", "perimeter", "radius"]),
    ]:
        if any(word in q for word in keywords):
            return k
    return "other"


def prepare():
    import pyarrow.parquet as pq

    d = Path("data/geo")
    d.mkdir(parents=True, exist_ok=True)
    held = set()
    stats = {}
    images = []
    for split in ["test", "validation", "train"]:
        src = next(Path("local/geometry/data").glob(f"{split}-*.parquet"))
        rows = []
        counts = Counter()
        known = set()
        fingerprints = set()
        for i, ex in enumerate(pq.read_table(src).to_pylist()):
            counts["source"] += 1
            label = ex["answer"].strip()
            q = ex["problem"].replace("<image>", "").strip()
            if not q or len(ex["images"]) != 1:
                counts["incomplete"] += 1
                continue
            im = Image.open(io.BytesIO(ex["images"][0]["bytes"])).convert("RGB")
            fingerprint = hashlib.sha256(
                str(im.size).encode() + im.tobytes()
            ).hexdigest()
            fingerprints.add(fingerprint)
            key = (fingerprint, " ".join(q.lower().split()))
            if fingerprint in held:
                counts["cross_image"] += 1
                continue
            if key in known:
                counts["duplicate"] += 1
                continue
            known.add(key)
            if number(label) is None:
                counts["non_numeric"] += 1
                continue
            name = f"geo/{fingerprint}.png"
            if not (Path("data") / name).exists():
                im.save(Path("data") / name)
            images.append(name)
            rows.append(
                dict(
                    id=f"g3k_{split}_{i}",
                    split=split,
                    source="Geometry3K",
                    image=name,
                    q=q,
                    answer=label,
                    group=fingerprint,
                    topic=category(q),
                )
            )
        write(d / (split + ".jsonl"), rows)
        counts.update(kept=len(rows))
        stats[split] = {
            **counts,
            "sha256": sha(src),
            "topics": dict(Counter(r["topic"] for r in rows)),
        }
        held.update(fingerprints)
    (d / "stats.json").write_text(json.dumps(stats, indent=2))
    print(stats, flush=True)


def encode(device):
    import torch
    from transformers import CLIPImageProcessor, CLIPVisionModel

    torch.set_num_threads(4)
    vision = (
        CLIPVisionModel.from_pretrained("assets/clip", local_files_only=True)
        .requires_grad_(False)
        .eval()
        .to(device)
    )
    processor = CLIPImageProcessor.from_pretrained("assets/clip", local_files_only=True)
    paths = [Path(f"data/geo/{s}.jsonl") for s in ["train", "validation", "test"]]
    keys = sorted({r["image"] for p in paths for r in read(p)})
    parts = []
    with torch.inference_mode():
        for i in range(0, len(keys), 16):
            imgs = [
                ImageOps.pad(
                    Image.open(Path("data") / name).convert("RGB"),
                    (224, 224),
                    color="white",
                )
                for name in keys[i : i + 16]
            ]
            x = processor(images=imgs, return_tensors="pt").pixel_values
            z = vision(x.to(device)).last_hidden_state[:, 1:]
            parts.append(z.half().cpu())
            if i % 256 == 0:
                print(i, len(keys), flush=True)
    patches = torch.cat(parts)
    assert patches.isfinite().all() and patches.shape[1:] == (196, 768)
    torch.save(
        dict(keys=keys, patches=patches, splits={p.name: sha(p) for p in paths}),
        "data/geo.pt",
    )


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--device", default="cpu")
    p.add_argument("--features", action="store_true")
    args = p.parse_args()
    prepare()
    if args.features:
        encode(args.device)
