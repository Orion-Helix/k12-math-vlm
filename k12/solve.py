"""Single-image demo. Only the image and the supplied question are passed to the model."""

import argparse
import json
from PIL import Image, ImageOps
import torch
from transformers import CLIPImageProcessor, CLIPVisionModel
from .model import MathLM
from .real import GeometryLM
from .verify import execute, posterior


@torch.inference_mode()
def solve(image, question, task, weights, device):
    torch.set_num_threads(4)
    model = GeometryLM() if task == "geometry" else MathLM()
    state = torch.load(weights, map_location="cpu", weights_only=True)
    if task == "geometry" and "train_sha" not in state:
        raise ValueError("Expected Geometry3K checkpoint")
    if task == "chart" and (state.get("meta", {}).get("config", {}).get("full", True)):
        raise ValueError("Expected compact chart checkpoint")
    model.load_state_dict(state["weights"])
    model.to(device).eval()
    vision = (
        CLIPVisionModel.from_pretrained("assets/clip", local_files_only=True)
        .to(device)
        .eval()
    )
    processor = CLIPImageProcessor.from_pretrained("assets/clip", local_files_only=True)
    img = ImageOps.pad(Image.open(image).convert("RGB"), (224, 224), color="white")
    x = processor(images=[img], return_tensors="pt").pixel_values.to(device)
    patches = vision(x).last_hidden_state[:, 1:].half().float()

    def respond(think):
        q = model.questions([{"q": question}], "clear", [think])
        y = model.generate(q, patches, max_new=24)[0]
        return model.text(y)

    result = {"question": question, "direct": respond(False)}
    if task == "chart":
        result["solution"] = respond(True)
        result["recomputed"] = execute(question, result["solution"])
        _, slots = model.prefix(patches)
        result["slot_answer"] = posterior(question, *slots[0].softmax(-1).tolist())[0]
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("image")
    p.add_argument("question")
    p.add_argument("--task", choices=["chart", "geometry"], default="chart")
    p.add_argument("--device", default="cpu")
    p.add_argument("--weights")
    a = p.parse_args()
    default = (
        "weights/geometry/sft.pt" if a.task == "geometry" else "weights/mac/sft.pt"
    )
    print(
        json.dumps(
            solve(a.image, a.question, a.task, a.weights or default, a.device),
            ensure_ascii=False,
            indent=2,
        )
    )
