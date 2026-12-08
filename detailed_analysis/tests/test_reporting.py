"""Reporting tests use small synthetic paths; they do not train a policy."""
import sys
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from detailed_analysis.reporting import (burst_probability_flags, summarize_arrays,
                                         decomposition_arrays, event_aligned, _validate_receipts,
                                         _study_protocol, _protocol_note)


class ReportingTests(unittest.TestCase):
    def test_closed_sliding_burst_boundary_and_duplicate_events(self):
        groups = [[.99, 1.01, 1.5], [0, .5, 1.00001], [.2, .2, .2], [], [0, .5, 1.]]
        np.testing.assert_array_equal(burst_probability_flags(groups), [True, False, True, False, True])
        # Not fixed bins: .99 and 1.01 belong to the same sliding burst.
        times = np.array([1.5, .99, 1.01, 0, .5, 1.00001])
        paths = np.array([0, 0, 0, 1, 1, 1])
        np.testing.assert_array_equal(burst_probability_flags(times, paths, 3), [True, False, False])

    def test_paired_receipts_reject_different_batch_noise_schedule(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            specs = [dict(id="a"), dict(id="b")]
            receipt = dict(status="complete", paths_per_start=8, batch_size=4,
                           common_evaluation_seed=12, starts=dict(AI=dict(n=8), Human=dict(n=8)))
            for spec in specs:
                folder = root / "runs" / spec["id"] / "evaluation"
                folder.mkdir(parents=True)
                (folder / "receipt.json").write_text(json.dumps(receipt))
            self.assertEqual(len(_validate_receipts(root, specs)), 2)
            receipt["batch_size"] = 8
            (root / "runs/b/evaluation/receipt.json").write_text(json.dumps(receipt))
            with self.assertRaisesRegex(ValueError, "Paired contrasts"):
                _validate_receipts(root, specs)

    def test_receipts_validate_time_grid_and_training_budget_with_legacy_defaults(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            specs = [dict(id="a"), dict(id="b")]
            original = dict(status="complete", paths_per_start=8, batch_size=4,
                            common_evaluation_seed=12, starts=dict(AI=dict(n=8), Human=dict(n=8)))
            def save(identifier, receipt):
                folder = root / "runs" / identifier / "evaluation"
                folder.mkdir(parents=True, exist_ok=True)
                (folder / "receipt.json").write_text(json.dumps(receipt))
            save("a", original)
            save("b", dict(original, simulation_dt=.01, decision_dt=.05))
            legacy = _validate_receipts(root, specs)
            self.assertEqual(legacy["a"]["simulation_dt"], .01)
            self.assertIsNone(legacy["a"]["training_transitions"])
            self.assertEqual(legacy["a"]["proposal_slots"], 10)
            fast = dict(original, simulation_dt=.02, decision_dt=.1, training_transitions=1_048_576, proposal_slots=12)
            save("a", fast)
            save("b", fast)
            normalized = _validate_receipts(root, specs)
            protocol = _study_protocol(normalized["a"])
            self.assertTrue(protocol["exploratory"])
            self.assertEqual(protocol["microsteps_per_horizon"], 400)
            self.assertEqual(protocol["decisions_per_horizon"], 80)
            self.assertEqual(protocol["training_transitions"], 1_048_576)
            self.assertEqual(protocol["proposal_slots"], 12)
            self.assertIn("1,048,576", _protocol_note(protocol))
            for field, changed in (("simulation_dt", .01), ("decision_dt", .2), ("training_transitions", 2_097_152), ("proposal_slots", 10)):
                with self.subTest(field=field):
                    save("b", dict(fast, **{field: changed}))
                    with self.assertRaisesRegex(ValueError, "Paired contrasts"):
                        _validate_receipts(root, specs)

    def test_adaptive_budgets_require_opt_in_and_preserve_crn_checks(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            specs = [dict(id="a"), dict(id="b")]
            base = dict(status="complete", paths_per_start=8, batch_size=4,
                        common_evaluation_seed=12, simulation_dt=.02, decision_dt=.1,
                        proposal_slots=12, starts=dict(AI=dict(n=8), Human=dict(n=8)))
            a = dict(base, training_transitions=3_145_728, actual_training_transitions=2_883_584,
                     best_checkpoint_transitions=2_621_440)
            b = dict(base, training_transitions=5_242_880, actual_training_transitions=5_242_880,
                     best_checkpoint_transitions=4_980_736)
            def save(identifier, receipt):
                folder = root / "runs" / identifier / "evaluation"
                folder.mkdir(parents=True, exist_ok=True)
                (folder / "receipt.json").write_text(json.dumps(receipt))
            save("a", a)
            save("b", b)
            with self.assertRaisesRegex(ValueError, "training_transitions"):
                _validate_receipts(root, specs)
            receipts = _validate_receipts(root, specs, allow_variable_training_budgets=True)
            protocol = _study_protocol(receipts["a"], receipts=receipts, allow_variable_training_budgets=True)
            self.assertIsNone(protocol["training_transitions"])
            self.assertTrue(protocol["adaptive_training"])
            self.assertTrue(protocol["variable_training_budgets"])
            self.assertEqual(protocol["training_transitions_by_scenario"], {"a": 3_145_728, "b": 5_242_880})
            self.assertEqual(protocol["actual_training_transitions_by_scenario"]["a"], 2_883_584)
            self.assertEqual(protocol["best_checkpoint_transitions_by_scenario"]["b"], 4_980_736)
            self.assertIn("adaptive training", _protocol_note(protocol))
            self.assertIn("3,145,728", _protocol_note(protocol))
            self.assertIn("5,242,880", _protocol_note(protocol))
            for field, changed in (("batch_size", 8), ("common_evaluation_seed", 13),
                                   ("simulation_dt", .01), ("decision_dt", .2), ("proposal_slots", 10)):
                with self.subTest(field=field):
                    save("b", dict(b, **{field: changed}))
                    with self.assertRaisesRegex(ValueError, "Paired contrasts"):
                        _validate_receipts(root, specs, allow_variable_training_budgets=True)

    def test_effort_is_pooled_exposure_ratio(self):
        arrays = dict(value=np.zeros(3), human_time=np.array([0., 1., 7.]),
                      human_e=np.array([0., 1., 0.]), switches=np.zeros(3),
                      state_events=np.zeros(3), action_events=np.zeros(3), x=np.zeros(3), qv=np.ones(3))
        result = summarize_arrays(arrays, burst_flags=[0, 0, 1])
        self.assertAlmostEqual(result['human_effort']['mean'], .125)
        self.assertAlmostEqual(result['effort_exposure']['mean'], 1 / 24)
        self.assertGreater(result['human_effort']['se'], 0)
        arrays['human_time'] *= 0
        arrays['human_e'] *= 0
        self.assertTrue(np.isnan(summarize_arrays(arrays)['human_effort']['mean']))

    def test_decomposition_reconciles_and_detects_missing_cost(self):
        arrays = {k: np.array([1., 2.]) for k in ('running', 'terminal_project', 'human_fixed', 'human_action_cost', 'human_effort_cost', 'ai_fixed', 'ai_action_cost', 'rate_cost', 'switch_cost', 'qv_diff', 'qv_jump')}
        arrays['operating'] = 5 * np.array([1., 2.])
        arrays['value'] = -55 * np.array([1., 2.])
        terms = decomposition_arrays(arrays)
        np.testing.assert_allclose(sum(terms.values()), arrays['value'])
        arrays['value'] += .02
        with self.assertRaises(ValueError):
            decomposition_arrays(arrays)

    def test_event_windows_cluster_paths_and_exclude_boundaries_overlap(self):
        t = np.arange(0., 8., .01)
        shape = (len(t), 2)
        trace = dict(t=t, I=np.zeros(shape), e=np.full(shape, .5), nu=np.ones(shape),
                     X=np.ones(shape), lambda_S=np.ones(shape), lambda_A=np.ones(shape),
                     event_path=np.array([0, 0, 0, 0, 1]),
                     event_time=np.array([.1, 2., 2.1, 5., 3.]), event_kind=np.zeros(5, dtype=int))
        result = event_aligned(trace)
        self.assertTrue((result.n_anchors == 3).all())
        self.assertTrue((result.n == 2).all())
        self.assertAlmostEqual(result.query("metric == 'human_effort'")['mean'].mean(), .5)
        self.assertTrue(np.isnan(result.query("metric == 'takeover_intensity'")['mean']).all())
        # There is only one close pair on path zero, hence no >=3 incident cluster.
        empty = event_aligned(trace, kind='cluster_onset')
        self.assertTrue((empty.n_anchors == 0).all())


if __name__ == '__main__':
    unittest.main()
