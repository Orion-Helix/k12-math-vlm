"""Audit recorded results offline, including cases where a policy made no updates."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from k12.data import read
from k12.report import replay


class EvidenceTests(unittest.TestCase):
    def test_replay_sft(self):
        with TemporaryDirectory() as tmp:
            metrics, examples, images, executed = replay(tmp)
        self.assertEqual(len(examples), metrics["sft"]["n"])
        self.assertEqual(len(images), 48)
        self.assertEqual(executed, 180)
        self.assertEqual(sum(e["state"] == "fixed" for e in examples), 84)
        self.assertTrue(
            all(e["wrong"] != e["image"] and e["answer"] != e["foil"] for e in examples)
        )

    def test_seeds(self):
        runs = read("results/runs.jsonl")
        self.assertEqual(len(runs), 10)
        self.assertEqual(
            {(r["policy"], r["seed"]) for r in runs},
            {(name, seed) for name in ("grpo", "gspo") for seed in range(42, 47)},
        )
        self.assertTrue(
            all(
                0 <= r["hits"] <= r["n"] and 0 < r["updates"] <= 2 * r["active"]
                for r in runs
            )
        )

    def test_screen_is_separate(self):
        q = json.loads(Path("results/qwen-pilot.json").read_text(encoding="utf-8"))
        self.assertEqual(set(q["initial_updates"].values()), {0})
        self.assertEqual(set(q["mixed_example"]["rewards"]), {1, 3})
        self.assertTrue(
            all(r["delta_l2"] > 0 and r["updates"] == 2 for r in q["updates"])
        )
