import unittest
from unittest.mock import patch

import numpy as np

from charging import check_solution
from evrp_v2.classical import METHODS, Search
from evrp_v2.moves import moves
from evrp_v2.ranked_search import RankedSearch, new_search
from evrp_v2.ranking import FEATURES, GEOMETRY, MoveFeatures, outcomes, rank_matrix
from evrp_v2.ranking_model import Ranker
from scripts.experiments.stage3_data import ROOT, SETTINGS, development_cases, read
from scripts.experiments.stage3_evaluate import reached, relative_saving


class Stage3RankingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.settings = read(SETTINGS)
        cls.protocol = read(ROOT / cls.settings["frozen_gate"])
        case, instance, _ = next(development_cases(cls.settings, cls.protocol, "validation"))
        cls.instance = instance
        search = Search(instance, METHODS["B4"], seed=case.seed, policy=cls.protocol["pilot"],
                        wall_limit=60)
        cls.state = search.construct()

    def engine(self, method="B4_adapt", model=None):
        return new_search(self.instance, method, self.settings, "B5_geometry", model=model,
                          seed=1, policy=self.protocol["pilot"], wall_limit=60)

    def test_features_do_not_call_oracle(self):
        engine = self.engine()
        subset = [engine.prepare(self.state, move, "charging", False)
                  for _, move in zip(range(25), moves(self.state.routes))]
        with patch.object(engine.oracle, "solve", side_effect=AssertionError("feature leakage")):
            builder = MoveFeatures(engine.bounds, self.state)
            physics = rank_matrix(builder, subset, False)
            geometry = rank_matrix(builder, subset, True)
        self.assertEqual(physics.shape, (25, len(FEATURES)))
        self.assertEqual(geometry.shape, (25, len(GEOMETRY)))
        np.testing.assert_array_equal(physics[:, :len(GEOMETRY)], geometry)
        self.assertTrue(np.isfinite(physics).all())

    def test_joint_score_does_not_multiply_feasibility_twice(self):
        ranker = Ranker(np.zeros(1), np.ones(1),
                        [(np.zeros((1, 3)), np.asarray([0, 0, np.log1p(60)]))],
                        np.array([[1, 1], [0, 0]]))
        self.assertAlmostEqual(ranker.score(np.zeros((1, 1)))[0], 0.5)
        self.assertIsNone(outcomes("ERROR", None))
        self.assertIsNone(outcomes("TIMEOUT", None))

    def test_invalid_model_falls_back_to_b4(self):
        class Invalid:
            def score(self, features):
                return np.full(len(features), np.nan)

        engine = self.engine("L1", Invalid())
        prepared = list(engine.prepared_moves(self.state))
        self.assertTrue(prepared)
        expected = sorted(prepared, key=lambda item: (item.priority, item.move))
        self.assertEqual(engine.ordered(self.state), expected)
        self.assertEqual(engine.counters["model_fallbacks"], 1)

    def test_expansion_distinguishes_deferral_and_exhaustion(self):
        engine = self.engine()
        prepared = [object()] * 70
        with (
            patch.object(engine, "ordered", return_value=prepared),
            patch.object(engine, "evaluate", return_value=None) as exact,
        ):
            self.assertIs(engine.improve(self.state, cap=65), self.state)
            self.assertEqual(exact.call_count, 65)
        self.assertEqual(engine.counters["ranking_deferred_moves"], 5)
        self.assertEqual(engine.counters["fallback_expansions"], 2)
        self.assertEqual(engine.counters["exhausted_local_optima"], 0)
        with (
            patch.object(engine, "ordered", return_value=prepared[:3]),
            patch.object(engine, "evaluate", return_value=None),
        ):
            engine.improve(self.state, cap=65)
        self.assertEqual(engine.counters["exhausted_local_optima"], 1)

    def test_ranking_keeps_checked_incumbent(self):
        engine = self.engine("B4_adapt")
        self.assertIsInstance(engine, RankedSearch)
        result = engine.improve(self.state, cap=24)
        self.assertTrue(check_solution(self.instance, list(result.plans))[0])

    def test_target_restricts_unreached_rows(self):
        row = dict(status="FEASIBLE", target_h=2.0,
                   trace=[dict(wall_s=4.1, full_h=2.0, calls=8)])
        self.assertEqual(reached(row, 4), (False, 4, None))
        self.assertEqual(reached(row, 5), (True, 4.1, 8))

    def test_effect_threshold_returns_a_json_compatible_predicate(self):
        effect = relative_saving(np.float64(2), np.float64(3))
        self.assertAlmostEqual(effect, 1 / 3)
        self.assertIs(type(effect >= 0.3), bool)


if __name__ == "__main__":
    unittest.main()
