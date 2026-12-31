import unittest
import tempfile
import random
from pathlib import Path
import torch
from k12.data import read
from gpu.qwen import Runner
from gpu.train import snapshot, load, update_rl, update_sft


@unittest.skipUnless(
    Path("assets/qwen/tokenizer.json").is_file()
    and Path("data/geo/train.jsonl").is_file(),
    "prepare Qwen processor and geometry data",
)
class TestAdapter(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(4)
        torch.manual_seed(3)
        cls.net = Runner("cpu", True, pixels=112**2)
        cls.r = read("data/geo/train.jsonl")[0]

    def test_reference(self):
        m = self.net
        m.snapshot()
        x = m.prompt(self.r)
        y = m.target(self.r)
        with torch.no_grad():
            base = m.logp(x, y)
        opt = torch.optim.AdamW(m.params().values(), lr=1e-3)
        update_sft(m, opt, [(self.r, False)])
        with torch.no_grad(), m.reference():
            ref = m.logp(x, y)
        self.assertTrue(torch.allclose(ref, base, atol=1e-5))
        self.assertFalse(torch.allclose(m.logp(x, y), ref))
        self.assertTrue(all(p.grad is None for p in m.net.model.visual.parameters()))

    def test_mixed_and_uniform(self):
        m = self.net
        m.snapshot()
        y = m.target(self.r)
        bad = m.target(dict(self.r, answer="9921"))
        opt = torch.optim.AdamW(m.params().values(), lr=1e-4)
        cfg = {"temperature": 1.0, "epochs": 2, "beta": 0.04}
        for kind in ["grpo", "gspo"]:
            before = [p.detach().clone() for p in m.params().values()]
            self.assertEqual(
                update_rl(m, opt, self.r, kind, cfg, [y, y, y, y])["updates"], 0
            )
            self.assertEqual(
                update_rl(m, opt, self.r, kind, cfg, [y, bad, bad, y])["updates"], 2
            )
            self.assertTrue(
                any(not torch.equal(a, b) for a, b in zip(before, m.params().values()))
            )

    def test_snapshot(self):
        m = self.net
        rng = random.Random(123)
        opt = torch.optim.AdamW(m.params().values(), lr=1e-4)
        update_sft(m, opt, [(self.r, False)])
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "save.pt"
            snapshot(m, opt, rng, 5, {"test": True}, path)
            expected = rng.random(), torch.rand(3)
            update_sft(m, opt, [(self.r, False)])
            self.assertEqual(load(m, path, {"test": True}, opt, rng), 5)
            self.assertEqual(expected[0], rng.random())
            self.assertTrue(torch.equal(expected[1], torch.rand(3)))
            with self.assertRaises(ValueError):
                load(m, path, {}, opt, rng)


@unittest.skipUnless(
    Path("assets/mm/model.safetensors").exists(),
    "download MiniMind assets for integration tests",
)
class TestMiniMind(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from k12.model import MathLM

        cls.model = MathLM(full=True).eval()

    def test_masks(self):
        m = self.model
        images = torch.randn(2, 196, 768)
        h, labels, counts = m.pack([[1, 23], [1, 2, 4]], [[6, 2], [7, 8, 2]], images)
        self.assertEqual(h.size(1), 204)
        self.assertEqual(tuple(counts.shape), (2, 2, 9))
        self.assertTrue((labels[:, :200] == -100).all())
        self.assertEqual(labels[0, 200:].tolist(), [6, 2, -100, -100])
        self.assertEqual(labels[1, 200:].tolist(), [-100, 7, 8, 2])

    def test_decode_kv(self):
        m = self.model
        ids = torch.tensor([[1, 2, 3, 4]])
        emb = m.lm.model.embed_tokens(ids)
        with torch.no_grad():
            full, _ = m.decode(emb)
            _, past = m.decode(emb[:, :-1], cache=True)
            last, _ = m.decode(emb[:, -1:], past, cache=True)
            self.assertTrue(torch.allclose(full[:, -1], last[:, 0], atol=1.0e-4))

    def test_teacher_mask(self):
        m = self.model
        with torch.no_grad():
            a, mask, _ = m.score([[1, 2], [1, 2, 3]], [[5, 2], [6, 3, 2]], None)
            b, _, _ = m.score([[1, 2]], [[5, 2]], None)
        self.assertEqual(mask.sum().item(), 5)
        self.assertTrue(torch.allclose(a[0, :2], b[0], atol=1.0e-4))

    def test_freeze(self):
        self.model.set_stage("align")
        self.assertTrue(all(not p.requires_grad for p in self.model.lm.parameters()))
        self.assertTrue(all(p.requires_grad for p in self.model.bridge.parameters()))
