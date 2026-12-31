import unittest
import tempfile
from pathlib import Path
from itertools import combinations
import torch
from k12.data import read, arithmetic, make_records
from k12.reward import grade, number, pass_k
from k12.rl import group_advantages, objective
from k12.verify import execute, posterior


class TestCorpus(unittest.TestCase):
    def test_charts(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        rows = make_records(tmp.name)
        self.assertEqual(len(rows), len({r["id"] for r in rows}))
        groups = {}
        bykey = {(r["image"], r["op"]): r for r in rows}
        for r in rows:
            self.assertEqual(str(arithmetic(r["a"], r["b"], r["op"])), r["answer"])
            groups.setdefault(r["split"], set()).add(r["group"])
            self.assertTrue((Path(tmp.name) / r["image"]).exists())
            if r["split"] != "train":
                other = bykey[r["wrong"], r["op"]]
                self.assertNotEqual(other["answer"], r["answer"])
                for k in ("source", "split", "q", "style"):
                    self.assertEqual(r[k], other[k])
        for a, b in combinations(groups.values(), 2):
            self.assertFalse(a & b)

    @unittest.skipUnless(
        Path("data/geo/train.jsonl").is_file(),
        "prepare Geometry3K to check real splits",
    )
    def test_real(self):
        groups = []
        for split in ["train", "validation", "test"]:
            rows = read(f"data/geo/{split}.jsonl")
            images = {r["image"] for r in rows}
            self.assertTrue(all((Path("data") / name).is_file() for name in images))
            self.assertTrue(
                all(
                    number(r["answer"]) is not None and r["split"] == split
                    for r in rows
                )
            )
            self.assertTrue(all("step" not in r for r in rows))
            groups.append(images)
        for a, b in combinations(groups, 2):
            self.assertFalse(a & b)

    def test_chart_posteriors(self):
        p = [0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        q = [0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0]
        self.assertEqual(posterior("两列相差多少格？", p, q), (3, 1.0))
        self.assertEqual(posterior("x", p, q), (None, 0.0))
        self.assertEqual(execute("两列一共有多少格？", "3+5=7\n答案：7"), 8)
        self.assertIsNone(execute("两列一共有多少格？", "3-5=7\n答案：7"))


class TestReward(unittest.TestCase):
    def test_equal(self):
        for s in ["0.50", "1/2", "50%", "０．５"]:
            self.assertEqual(grade("答案：" + s, "0.5")[0], 3)
        self.assertEqual(grade("答案：-2", "2")[0], 1)
        self.assertEqual(grade("3+2=5\n答案：5", "5", thinking=True)[0], 3)

    def test_invalid(self):
        for s in [
            "答案：1/0",
            "答案：2\n答案：2",
            "2",
            "答案：2+0",
            "答案：nan",
            "答案：1e10",
            "答案：1 2",
            "答案：" + "9" * 200,
            "答案：2。",
            "答案：1；答案：2",
        ]:
            self.assertEqual(grade(s, "2")[0], 0)
        self.assertEqual(grade("答案：2", "2", stopped=False)[0], 0)

    def test_pass(self):
        self.assertAlmostEqual(pass_k(4, 1, 2), 0.5)
        self.assertEqual(pass_k(4, 3, 4), 1.0)
        with self.assertRaises(ValueError):
            pass_k(4, 1, 5)


class TestPolicy(unittest.TestCase):
    def test_groups(self):
        adv, mixed = group_advantages(
            torch.tensor([[1.0, 1.0, 3.0, 3.0], [0.0, 0.0, 0.0, 0.0]])
        )
        self.assertEqual(mixed.tolist(), [True, False])
        self.assertEqual(adv.tolist(), [[-1, -1, 1, 1], [0, 0, 0, 0]])

    def test_masks_and_clipping(self):
        for kind in ["grpo", "gspo"]:
            old = torch.tensor([[-2.0, -2.0, -2.0]])
            mask = torch.tensor([[True, True, False]])
            cur = torch.tensor([[-1.0, -1.0, -5.0]], requires_grad=True)
            loss, kl, clip = objective(cur, old, old, mask, torch.ones(1), kind)
            self.assertAlmostEqual(clip.item(), 1.0)
            self.assertGreater(kl.item(), 0.0)
            loss.backward()
            self.assertEqual(cur.grad[0, 2].item(), 0.0)

    def test_length_ratio(self):
        x = torch.tensor([[0.02, -0.02]])
        old = torch.zeros_like(x)
        args = (x, old, old, torch.ones_like(x), torch.ones(1))
        self.assertAlmostEqual(
            objective(*args, "gspo", beta=0.0)[0].item(), -1.0, places=6
        )
        self.assertLess(objective(*args, "grpo", beta=0.0)[0].item(), -1.0)

    def test_kl_identical(self):
        x = torch.tensor([[-1.0, -1.0]])
        self.assertEqual(objective(x, x, x, x.bool(), torch.ones(1), "grpo")[1], 0.0)
