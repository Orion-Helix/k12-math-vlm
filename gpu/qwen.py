"""Single-GPU Qwen2.5-VL LoRA. A frozen backbone is shared between policy and reference."""

from contextlib import contextmanager
from pathlib import Path

import torch
from PIL import Image, ImageFilter
from torch import nn
from torch.nn import functional as F
from transformers import (
    AutoProcessor,
    GenerationConfig,
    Qwen2_5_VLConfig,
    Qwen2_5_VLForConditionalGeneration,
)


class Adapter(nn.Module):
    def __init__(self, base, rank):
        super().__init__()
        self.base = base
        self.down = nn.Linear(
            base.in_features,
            rank,
            bias=False,
            device=base.weight.device,
            dtype=torch.float32,
        )
        self.up = nn.Linear(
            rank,
            base.out_features,
            bias=False,
            device=base.weight.device,
            dtype=torch.float32,
        )
        nn.init.zeros_(self.up.weight)
        self.reference = False

    def snapshot(self):
        self.register_buffer(
            "start_down", self.down.weight.detach().clone(), persistent=False
        )
        self.register_buffer(
            "start_up", self.up.weight.detach().clone(), persistent=False
        )

    def forward(self, x):
        if self.reference:
            z = F.linear(F.linear(x.float(), self.start_down), self.start_up)
        else:
            z = self.up(self.down(x.float()))
        return self.base(x) + 2.0 * z.to(x.dtype)


class Runner:
    def __init__(
        self,
        device="cuda",
        tiny=False,
        rank=8,
        layers=16,
        root="assets/qwen",
        pixels=384 * 384,
    ):
        self.device = torch.device(device)
        self.proc = AutoProcessor.from_pretrained(
            root,
            local_files_only=True,
            use_fast=False,
            min_pixels=4 * 28**2,
            max_pixels=pixels,
        )
        self.tok = self.proc.tokenizer
        self.eos = self.tok.eos_token_id
        self.tiny = tiny
        if tiny:
            config = Qwen2_5_VLConfig.from_pretrained(root, local_files_only=True)
            text = config.text_config
            text.hidden_size = 64
            text.intermediate_size = 128
            text.num_attention_heads = 4
            text.num_key_value_heads = 2
            text.num_hidden_layers = 2
            text.layer_types = ["full_attention"] * 2
            text.rope_scaling = {"rope_type": "default", "mrope_section": [2, 3, 3]}
            vision = config.vision_config
            vision.hidden_size = 64
            vision.intermediate_size = 128
            vision.depth = 2
            vision.num_heads = 4
            vision.fullatt_block_indexes = [1]
            vision.out_hidden_size = 64
            self.net = Qwen2_5_VLForConditionalGeneration(config)
        else:
            self.net = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                root,
                dtype=torch.bfloat16,
                local_files_only=True,
                attn_implementation="sdpa",
                use_safetensors=True,
                low_cpu_mem_usage=True,
            )
        self.net.requires_grad_(False).to(device)
        self.adapters = []
        for block in self.net.model.language_model.layers[-layers:]:
            for key in ("q_proj", "k_proj", "v_proj", "o_proj"):
                adapter = Adapter(getattr(block.self_attn, key), rank)
                setattr(block.self_attn, key, adapter)
                self.adapters.append(adapter)
        if not self.adapters:
            raise ValueError("no trainable text projections")
        self.net.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
        self.net.train()
        self.net.model.visual.eval()

    def params(self):
        return {k: v for k, v in self.net.named_parameters() if v.requires_grad}

    def snapshot(self):
        for a in self.adapters:
            a.snapshot()

    @contextmanager
    def reference(self):
        try:
            for a in self.adapters:
                a.reference = True
            yield
        finally:
            for a in self.adapters:
                a.reference = False

    def prompt(self, r, think=False, view="clear", legacy=False):
        if think and "step" not in r:
            raise ValueError("missing verified derivation")
        content = []
        imgs = None
        if view != "missing":
            path = Path("data") / (r["wrong"] if view == "wrong" else r["image"])
            image = Image.open(path).convert("RGB")
            if view == "blur":
                image = image.filter(ImageFilter.GaussianBlur(3))
            imgs = [image]
            content.append(dict(type="image"))
        style = (
            "写一行算式或读数，下一行写答案：数值。"
            if think
            else "请解题。只写一行，先写“答案：”，紧接着写你计算出的阿拉伯数字。不写单位、变量或过程。"
        )
        if legacy:
            style = "仅输出“答案：数值”，不带单位和解释。"
        content.append(dict(type="text", text=r["q"] + "\n" + style))
        txt = self.proc.apply_chat_template(
            [dict(role="user", content=content)],
            tokenize=False,
            add_generation_prompt=True,
        )
        x = self.proc(text=[txt], images=imgs, return_tensors="pt")
        return {
            k: v.to(self.device)
            for k, v in x.items()
            if k in ("input_ids", "attention_mask", "pixel_values", "image_grid_thw")
        }

    def target(self, r, think=False):
        answer = (r["step"] + "\n" if think else "") + "答案：" + r["answer"]
        return self.tok.encode(answer, add_special_tokens=False) + [self.eos]

    def logp(self, inputs, tokens, temp=1.0):
        # Forward only assistant-token logits. No loss on vision, instruction or padding.
        suffix = torch.tensor([tokens], device=self.device)
        ids = torch.cat([inputs["input_ids"], suffix[:, :-1]], dim=1)
        model_inputs = dict(inputs, input_ids=ids, attention_mask=torch.ones_like(ids))
        logits = self.net(
            **model_inputs, use_cache=False, logits_to_keep=len(tokens)
        ).logits.float()
        return -F.cross_entropy(logits[0] / temp, suffix[0], reduction="none")

    @torch.no_grad()
    def sample(self, x, n=1, temp=0.0, limit=20):
        self.net.eval()
        # A fresh config avoids hidden top-k/top-p/repetition penalties in the base model's defaults.
        opts = dict(
            do_sample=bool(temp),
            max_new_tokens=limit,
            pad_token_id=self.tok.pad_token_id,
            eos_token_id=self.eos,
            bos_token_id=self.tok.bos_token_id,
            use_cache=True,
        )
        if temp:
            opts.update(temperature=temp, top_k=0, top_p=1.0)
        generation = GenerationConfig(**opts)
        try:
            return [
                self.net.generate(
                    **x, generation_config=generation, use_model_defaults=False
                )[0, x["input_ids"].size(1) :].tolist()
                for _ in range(n)
            ]
        finally:
            self.net.train()
            self.net.model.visual.eval()

    def decode(self, tokens):
        return self.tok.decode(
            tokens[:-1] if tokens[-1] == self.eos else tokens, skip_special_tokens=False
        ).strip()


def smoke():
    from k12.data import read

    torch.set_num_threads(4)
    torch.manual_seed(43)
    r = read("data/geo/train.jsonl")[0]
    runner = Runner("cpu", True, pixels=112**2)
    runner.snapshot()
    x = runner.prompt(r)
    y = runner.target(r)
    assert x["input_ids"].eq(151655).sum() > 0 and x["input_ids"].shape[1] > 1
    opt = torch.optim.AdamW(runner.params().values(), lr=0.003)
    lp = runner.logp(x, y)
    (-lp.mean()).backward()
    assert any(
        p.grad is not None and p.grad.abs().sum() > 0 for p in runner.params().values()
    )
    assert all(p.grad is None for p in runner.net.model.visual.parameters())
    opt.step()
    with torch.no_grad():
        updated = runner.logp(x, y)
        with runner.reference():
            original = runner.logp(x, y)
    assert torch.allclose(original, lp, atol=1e-5) and not torch.allclose(updated, lp)
    seq = runner.sample(x, 2, temp=1.0, limit=3)
    assert len(seq) == 2 and len(seq[0]) > 0
    print(
        "PASS tiny Qwen2.5-VL, production tokenizer, frozen vision, backward, reference snapshot and KV sampling",
        "trainable",
        sum(p.numel() for p in runner.params().values()),
        "loss",
        (-lp.mean()).item(),
    )


if __name__ == "__main__":
    smoke()
