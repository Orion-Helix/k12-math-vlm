import unittest

import torch

from train import QUESTIONS, DotPolicy, grids, group_advantage, grpo, pairs


class PipelineTests(unittest.TestCase):
    def test_holdout_keeps_image_families_intact(self):
        train, test = grids()
        keys = lambda rows: {tuple(x.flatten().tolist()) for x, _ in rows}
        self.assertFalse(keys(train) & keys(test))
        self.assertEqual(len(keys(test)), 48)

    def test_answers_follow_question_order(self):
        x, q, y = pairs(grids()[0][:3], list(QUESTIONS)[1:])
        self.assertEqual(q.tolist(), [1, 2, 3, 4] * 3)
        self.assertEqual((y - x.sum((1, 2))).tolist(), [1, -1, 2, -2] * 3)

    def test_groups_do_not_share_reward_statistics(self):
        rewards = torch.tensor([[0., 0.], [0., 1.], [1., 1.]])
        self.assertEqual(group_advantage(rewards).tolist(), [[0, 0], [-1, 1], [0, 0]])

    def test_policy_update_is_finite(self):
        torch.manual_seed(4)
        policy = DotPolicy()
        batch = pairs(grids()[0][:8], list(QUESTIONS)[1:])
        before = policy.head[-1].weight.detach().clone()
        grpo(policy, batch, steps=2)
        self.assertFalse(torch.equal(before, policy.head[-1].weight))
        self.assertTrue(all(torch.isfinite(p).all() for p in policy.parameters()))


if __name__ == "__main__":
    unittest.main()
