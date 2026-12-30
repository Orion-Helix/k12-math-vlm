"""Train a one-token visual arithmetic policy on synthetic dot grids."""

import copy
import random

import torch
from torch import nn
from torch.nn import functional as F

QUESTIONS = {
    "图中有几个点？": 0,
    "再添一个点，现有几个？": 1,
    "擦去一个点，还剩几个？": -1,
    "再添两个点，现有几个？": 2,
    "擦去两个点，还剩几个？": -2,
}


def grids(seed=42):
    """Split by image before pairing each grid with multiple questions."""
    rng = random.Random(seed)
    train, test = [], []
    for count in range(2, 8):
        seen = set()
        while len(seen) < 32:
            cells = tuple(sorted(rng.sample(range(36), count)))
            if cells in seen:
                continue
            seen.add(cells)
            image = torch.zeros(36)
            image[list(cells)] = 1
            split = train if len(seen) <= 24 else test
            split.append((image.reshape(6, 6), count))
    rng.shuffle(test)
    return train, test


def pairs(rows, questions):
    triples = [(image, q, count + QUESTIONS[q]) for image, count in rows for q in questions]
    x, q, y = zip(*triples)
    vocab = list(QUESTIONS)
    return torch.stack(x), torch.tensor([vocab.index(t) for t in q]), torch.tensor(y)


class DotPolicy(nn.Module):
    """Each 1x1 patch and the question token project to a shared space."""

    def __init__(self):
        super().__init__()
        self.project = nn.Linear(1, 24, bias=False)
        self.prompt = nn.Embedding(len(QUESTIONS), 24)
        self.head = nn.Sequential(nn.Linear(24, 64), nn.Tanh(), nn.Linear(64, 10))

    def forward(self, images, prompts):
        patches = images.flatten(1).unsqueeze(-1)
        visual = self.project(patches).sum(dim=1) / 4
        return self.head(visual + self.prompt(prompts))


def supervised(model, batch, steps):
    images, prompts, answers = batch
    opt = torch.optim.Adam(model.parameters(), lr=0.025)
    for _ in range(steps):
        # The answer is the only supervised token.
        loss = F.cross_entropy(model(images, prompts), answers)
        opt.zero_grad()
        loss.backward()
        opt.step()


def group_advantage(rewards):
    centered = rewards - rewards.mean(dim=1, keepdim=True)
    return centered / rewards.std(dim=1, correction=0, keepdim=True).clamp_min(1e-6)


def grpo(model, batch, steps=15, group=8):
    images, prompts, answers = batch
    reference = copy.deepcopy(model).eval().requires_grad_(False)
    ref = reference(images, prompts).log_softmax(-1)
    opt = torch.optim.Adam(model.parameters(), lr=0.001)
    for _ in range(steps):
        with torch.no_grad():
            old = model(images, prompts).log_softmax(-1)
            samples = torch.multinomial(old.exp(), group, replacement=True)
            reward = (samples == answers[:, None]).float()
            advantage = group_advantage(reward)
            old_chosen = old.gather(1, samples)
        # Reuse the same on-policy group for two clipped updates.
        for _ in range(2):
            logp = model(images, prompts).log_softmax(-1)
            ratio = (logp.gather(1, samples) - old_chosen).exp()
            gain = torch.minimum(ratio * advantage, ratio.clamp(0.8, 1.2) * advantage)
            kl = (logp.exp() * (logp - ref)).sum(-1)
            loss = -gain.mean() + 0.04 * kl.mean()
            opt.zero_grad()
            loss.backward()
            opt.step()


@torch.no_grad()
def evaluate(model, batch):
    images, prompts, answers = batch
    # Rotate by one image group, preserving the question and the gold answer.
    stride = len(QUESTIONS) - 1
    variants = {"full": images, "no_image": torch.zeros_like(images),
                "shuffle_image": images.roll(stride, dims=0)}
    for name, pixels in variants.items():
        predictions = model(pixels, prompts).argmax(-1)
        hits = (predictions == answers).sum().item()
        print(f"{name:14} {hits:3}/{len(answers)}  {hits / len(answers):.1%}")


def main():
    torch.manual_seed(7)
    torch.set_num_threads(1)
    train, test = grids()
    count, *arithmetic = QUESTIONS
    model = DotPolicy()
    supervised(model, pairs(train, [count]), steps=100)
    training = pairs(train, arithmetic)
    holdout = pairs(test, arithmetic)
    supervised(model, training, steps=60)
    print("SFT")
    evaluate(model, holdout)
    grpo(model, training)
    print("SFT + GRPO")
    evaluate(model, holdout)


if __name__ == "__main__":
    main()
