"""Train MiniMind2-Small using the public Transformers interface."""

import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoTokenizer, AutoModelForCausalLM

from .data import sha


class VisionProj(nn.Module):
    """Keep the checkpoint key bridge.proj.vision_proj.0 compatible."""

    def __init__(self):
        super().__init__()
        self.vision_proj = nn.Sequential(nn.Linear(768, 512))

    def forward(self, tokens):
        return self.vision_proj(tokens)


class Cache:
    def __init__(self, path="data/clip.pt"):
        obj = torch.load(path, weights_only=True, map_location="cpu")
        assert obj["items"] == sha("data/items.jsonl") and obj["external"] == sha(
            "data/external.jsonl"
        )
        self.values = obj["patches"]
        self.index = {k: i for i, k in enumerate(obj["keys"])}
        self.pixels = obj["pixels"]
        assert tuple(self.values.shape) == (len(self.index), 196, 768)

    def get(self, rows, view, device):
        if view in ("missing", "text"):
            return None
        ids = [
            self.index[
                r["wrong"]
                if view == "wrong"
                else ("blur:" if view == "blur" else "") + r["image"]
            ]
            for r in rows
        ]
        return self.values[ids].to(device, dtype=torch.float32)


def prompt(r, view, think):
    givens = f"左列{r['a']}格，右列{r['b']}格。" if view == "text" else ""
    return givens + r["q"] + ("列式解答" if think else "直接回答") + "\n"


def response(r, think):
    return (r["step"] + "\n" if think else "") + "答案：" + r["answer"]


class Bridge(nn.Module):
    """196 CLIP tokens -> projected patches plus two differentiable local count slots."""

    def __init__(self, full):
        super().__init__()
        self.full = full
        self.norm = nn.LayerNorm(768)
        self.proj = VisionProj()
        self.readout = nn.Sequential(
            nn.Linear(768, 48),
            nn.SiLU(),
            nn.Flatten(-2),
            nn.Linear(14 * 48, 128),
            nn.SiLU(),
            nn.Linear(128, 9),
        )

    def forward(self, x, digits):
        # Share a vertical reader across left and right halves. No access to labels.
        x = self.norm(x)
        grid = x.view(-1, 14, 2, 7, 768)
        counts = self.readout(grid.mean(3).transpose(1, 2))
        soft = counts.softmax(-1) @ digits
        patches = self.proj(x) * 0.08
        if not self.full:
            patches = patches.view(-1, 2, 7, 2, 7, 512).mean((2, 4)).reshape(-1, 4, 512)
        return torch.cat([patches, soft], 1), counts


class MathLM(nn.Module):
    def __init__(self, full=False):
        super().__init__()
        self.tok = AutoTokenizer.from_pretrained("assets/mm", local_files_only=True)
        self.lm = AutoModelForCausalLM.from_pretrained(
            "assets/mm",
            local_files_only=True,
            use_safetensors=True,
            attn_implementation="sdpa",
            dtype=torch.float32,
        )
        self.bridge = Bridge(full)
        ids = [self.encode(str(i)) for i in range(1, 10)]
        assert all(len(x) == 1 for x in ids)
        self.register_buffer("digits", torch.tensor(ids).flatten())

    def encode(self, s):
        return self.tok.encode(s, add_special_tokens=False)

    @property
    def device(self):
        return self.digits.device

    def set_stage(self, stage):
        self.lm.requires_grad_(False)
        self.bridge.requires_grad_(stage in ("align", "sft"))
        if stage in ("cpt", "sft", "rl"):
            for block in self.lm.model.layers[-(2 if stage == "rl" else 4) :]:
                block.requires_grad_(True)

    def prefix(self, images):
        if images is None:
            return None, None
        return self.bridge(images, self.lm.model.embed_tokens(self.digits))

    def decode(self, h, past=None, cache=False):
        out = self.lm.model(
            inputs_embeds=h, past_key_values=past, use_cache=cache, return_dict=True
        )
        return out.last_hidden_state, out.past_key_values

    def pack(self, questions, answers, images):
        # Right padding cannot affect a preceding supervised token under causal attention.
        n = max(len(q) + len(a) for q, a in zip(questions, answers))
        prefix, slots = self.prefix(images)
        v = prefix.size(1) if prefix is not None else 0
        ids = []
        labels = []
        for q, a in zip(questions, answers):
            padding = n - len(q) - len(a)
            ids.append(q + a + [0] * padding)
            labels.append([-100] * (v + len(q)) + a + [-100] * padding)
        emb = self.lm.model.embed_tokens(torch.tensor(ids, device=self.device))
        if prefix is not None:
            emb = torch.cat([prefix, emb], 1)
        return emb, torch.tensor(labels, device=self.device), slots

    def score(self, questions, answers, images, temp=1.0):
        h, labels, slots = self.pack(questions, answers, images)
        hidden, _ = self.decode(h[:, :-1])
        v = h.size(1) - max(len(q) + len(a) for q, a in zip(questions, answers))
        start = v + min(map(len, questions)) - 1
        logits = self.lm.lm_head(hidden[:, start:]).float() / temp
        target = labels[:, start + 1 :]
        mask = target != -100
        logp = -F.cross_entropy(logits.transpose(1, 2), target, reduction="none")
        return logp, mask, slots

    @torch.no_grad()
    def generate(self, questions, images, max_new=10, temp=0.0):
        # Batch questions of identical token length. Different lengths use separate KV caches.
        buckets = {}
        for i, q in enumerate(questions):
            buckets.setdefault(len(q), []).append(i)
        result = [None] * len(questions)
        for idx in buckets.values():
            ids = torch.tensor([questions[i] for i in idx], device=self.device)
            h = self.lm.model.embed_tokens(ids)
            if images is not None:
                h = torch.cat([self.prefix(images[idx])[0], h], 1)
            past = None
            gen = []
            done = torch.zeros(len(idx), dtype=torch.bool, device="cpu")
            for _ in range(max_new):
                hidden, past = self.decode(h, past, True)
                logits = self.lm.lm_head(hidden[:, -1]).float()
                nxt = (
                    torch.multinomial((logits / temp).softmax(-1).cpu(), 1)
                    if temp
                    else logits.argmax(-1, keepdim=True).cpu()
                )
                gen.append(nxt)
                done |= nxt[:, 0] == 2
                if done.all():
                    break
                h = self.lm.model.embed_tokens(nxt.to(self.device))
            for i, seq in zip(idx, torch.cat(gen, 1).tolist()):
                result[i] = seq[: seq.index(2) + 1] if 2 in seq else seq
        return result

    def text(self, tokens):
        return self.tok.decode(
            tokens[:-1] if tokens[-1] == 2 else tokens, skip_special_tokens=False
        ).strip()

    def questions(self, rows, view, thinking):
        return [
            [1] + self.encode(prompt(r, view, t))[:680] for r, t in zip(rows, thinking)
        ]
