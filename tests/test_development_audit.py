from pathlib import Path
import tempfile
import unittest

from scripts.experiments.development_audit import cluster_effect, solution_at_target, validate_trace
from scripts.experiments.report_development import report


class DevelopmentReportAuditTests(unittest.TestCase):
    def test_target_at_cutoff_and_later_events(self):
        row = {"validated": True, "target_h": 2.0, "trace": [{"wall_s": 12.0, "full_h": 2.0, "calls": 0}]}
        self.assertEqual(solution_at_target(row, 12.0), (12.0, 0))
        self.assertEqual(solution_at_target(row, 11.9), (11.9, None))

    def test_calls_with_no_positive_reference_are_undefined(self):
        treatment = {("case", "wall", 0, "L2", seed): (1.0, 0) for seed in (3, 4)}
        effect = cluster_effect(treatment, {("case", "wall", 0): (2.0, 0)})
        self.assertEqual(effect["pairs"], 2)
        self.assertEqual(effect["common_successes"], 2)
        self.assertEqual(effect["restricted_time_saving"], 0.5)
        self.assertEqual(effect["time_ci95"], [0.5, 0.5])
        self.assertIsNone(effect["call_saving"])
        self.assertIsNone(effect["calls_ci95"])
        self.assertEqual(effect["calls_defined_resamples"], 0)

    def test_rejects_late_trace_before_reporting(self):
        row = {"validated": True, "status": "FEASIBLE", "full_h": 2.0, "deadline_s": 1.0,
               "trace": [{"wall_s": 1.1, "full_h": 2.0, "calls": 0}], "oracle_solver_executions": 0}
        with self.assertRaisesRegex(ValueError, "late"):
            validate_trace(row)

    def test_report_cannot_replace_an_existing_artifact(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            summary = path / "summary.json"
            summary.write_text("retained", encoding="utf-8")
            with self.assertRaises(FileExistsError):
                report(path)
            self.assertEqual(summary.read_text(encoding="utf-8"), "retained")


if __name__ == "__main__":
    unittest.main()
