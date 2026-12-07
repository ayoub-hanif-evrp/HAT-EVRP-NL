from pathlib import Path
import sys
import unittest

import numpy as np

try:
    import torch
except ModuleNotFoundError as error:
    if error.name != "torch":
        raise
    raise unittest.SkipTest("The matched policy tests require the explicit learning dependency") from error

from rf_nco.charging import Status
from rf_nco.decode import decode, encode
from rf_nco.environment import Environment
from rf_nco.policy import Features, MODES, Policy, attainable
from rf_nco.validate import Stop, validate_prefix, validate_solution

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_v4_contract import mechanism


class PolicyTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(821)
        self.instance = mechanism()
        self.env = Environment(self.instance)
        self.model = Policy(dict(width=16, heads=4, ff_width=32, layers=1))

    def test_attainable_and_no_scalar_leakage(self):
        i, env = self.instance, self.env
        start = env.initial()
        branch = env.transition(start, 1).state
        features = Features(i)
        obs = [features.observe([(start, env.actions(start)), (branch, env.actions(branch))], mode) for mode in MODES]
        for observation in obs[1:]:
            for field in ("last", "pending", "legal", "context"):
                np.testing.assert_array_equal(getattr(observation, field), getattr(obs[0], field))
        for time, energy in attainable(i, branch):
            plan, actual = branch.frontier.witness(energy)
            physical = validate_prefix(i, plan, order=(1,))
            self.assertAlmostEqual(actual, energy)
            self.assertAlmostEqual(physical.departure_h[-1], time)
            self.assertAlmostEqual(physical.departure_kwh[-1], energy)
        self.assertEqual(obs[0].valid[1].sum(), 1)
        self.assertEqual(obs[1].valid[1].sum(), 2)
        self.assertGreater(obs[2].valid[1].sum(), 2)
        np.testing.assert_array_equal(obs[1].compatibility[1, :, 0], obs[2].compatibility[1, :, 0])

    def test_mask_and_gradients(self):
        i, env = self.instance, self.env
        start = env.initial()
        state = env.transition(start, 1).state
        obs = Features(i)
        embedding = encode(self.model, obs, "cpu")
        tensor = obs.observe([(start, env.actions(start)), (state, env.actions(state))], "DC-RF")
        logits = self.model(embedding, *tensor.tensors("cpu"))
        self.assertTrue(torch.isneginf(logits[~torch.as_tensor(tensor.legal)]).all())
        self.assertTrue(torch.isfinite(logits[torch.as_tensor(tensor.legal)]).all())
        (-logits.log_softmax(dim=1)[0, 1]).backward()
        gradient = self.model.compatibility.weight.grad
        self.assertTrue(torch.isfinite(gradient).all())
        self.assertGreater(float(gradient.norm()), 0.)

    def test_bounded_decoder_returns_checked_plans(self):
        for mode in MODES:
            row, _ = decode(self.instance, self.model, mode, width=4, expansion_cap=6, wall_s=2.)
            self.assertEqual(row["status"], Status.FEASIBLE.value)
            paths = [[Stop(**s) for s in route] for route in row["result"]["routes"]]
            result = validate_solution(self.instance, paths)
            self.assertAlmostEqual(result.objective_h, row["result"]["objective_h"])
            self.assertEqual(len(paths), 1)
            self.assertLessEqual(row["first_feasible_s"], 2.)
        failed, _ = decode(self.instance, self.model, "DC-RF", width=4, expansion_cap=6, wall_s=0.)
        self.assertEqual(failed["status"], "NO_SOLUTION_WITHIN_BUDGET")
        self.assertIsNone(failed["result"])


if __name__ == "__main__":
    unittest.main()
