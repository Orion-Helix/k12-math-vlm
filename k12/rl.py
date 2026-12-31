"""Clipped group-relative objectives, identical sampling/reference conventions."""

import copy
from concurrent.futures import ThreadPoolExecutor

import torch

from .reward import grade, pass_k


def group_advantages(scores):
    sd = scores.std(dim=1, unbiased=False, keepdim=True)
    return (scores - scores.mean(1, keepdim=True)) / sd.clamp(min=1e-6), sd.squeeze(
        1
    ) > 1e-6


def objective(current, old, reference, mask, adv, kind, beta=0.04):
    if kind not in ("grpo", "gspo"):
        raise ValueError(kind)

    def avg(x):
        return (x * mask).sum(-1) / mask.sum(-1).clamp(min=1)

    delta = current - old.detach()
    if kind == "gspo":
        delta = avg(delta).unsqueeze(1)
        eps = 0.01
    else:
        eps = 0.2
    ratio = delta.clamp(-15, 15).exp()
    clipped = ratio.clamp(1 - eps, 1 + eps)
    gain = torch.minimum(ratio * adv[:, None], clipped * adv[:, None])
    # k3 KL estimator on sampled tokens, regularization separate from the clipped objective.
    d = (reference.detach() - current).clamp(-15, 15)
    kl = avg(torch.expm1(d) - d)
    loss = (beta * kl - avg(gain)).mean()
    return loss, kl.detach().mean(), avg(((ratio - 1).abs() > eps).float()).mean()


def summarize(scores, kind):
    n = scores.size(1)
    counts = (scores == 3).sum(1).tolist()
    return dict(
        reward=scores.mean().item(),
        valid=(scores > 0).float().mean().item(),
        pass1=sum(pass_k(n, c, 1) for c in counts) / len(counts),
        passk=sum(pass_k(n, c, n) for c in counts) / len(counts),
        mixed=sum(0 < c < n for c in counts),
        groups=len(counts),
        policy=kind,
    )


class PolicyStep:
    def __init__(self, model, cfg, cache):
        self.ref = copy.deepcopy(model).requires_grad_(False).eval()
        self.cfg = cfg
        self.cache = cache
        self.pool = ThreadPoolExecutor(max_workers=2)

    def close(self):
        self.pool.shutdown()

    def update(self, model, batch, kind, opt):
        k, temp = self.cfg["group"], self.cfg["temperature"]
        rows = [r for r in batch for _ in range(k)]
        questions = model.questions(rows, "clear", [False] * len(rows))
        images = self.cache.get(rows, "clear", model.device)
        # No top-p, no grammar mask. Re-score under the same temperature and full support.
        samples = model.generate(questions, images, max_new=10, temp=temp)
        pending = self.pool.submit(
            lambda: [
                grade(model.text(y), r["answer"], y[-1] == 2)[0]
                for y, r in zip(samples, rows)
            ]
        )
        with torch.no_grad():
            old, mask, _ = model.score(questions, samples, images, temp)
            ref = self.ref.score(questions, samples, images, temp)[0]
        scores = torch.tensor(pending.result(), dtype=torch.float32).reshape(-1, k)
        stats = summarize(scores, kind)
        adv, variable = group_advantages(scores)
        # Only use questions containing both a correct and an incorrect sampled solution.
        useful = variable & (scores == 3).any(1) & (scores != 3).any(1)
        stats.update(updates=0, kl=0.0, clip=0.0)
        if not useful.any():
            return stats
        active = useful.repeat_interleave(k).to(model.device)
        advantages = adv.flatten().to(model.device)
        for _ in range(self.cfg["epochs"]):
            opt.zero_grad(set_to_none=True)
            current = model.score(questions, samples, images, temp)[0]
            loss, kl, clip = objective(
                current[active],
                old[active],
                ref[active],
                mask[active],
                advantages[active],
                kind,
                self.cfg["beta"],
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad],
                1.0,
                error_if_nonfinite=True,
            )
            opt.step()
            stats.update(updates=stats["updates"] + 1, kl=kl.item(), clip=clip.item())
        return stats
