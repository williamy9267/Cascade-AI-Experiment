"""CPU-only guards for the original-protocol comparative runner."""
from dataclasses import asdict
import importlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from detailed_analysis import matched_study as study
from detailed_analysis.specs import SCENARIOS, get_scenario


class MatchedStudyTests(unittest.TestCase):
    def test_import_never_launches_work(self):
        with patch.object(study.subprocess, "Popen", side_effect=AssertionError("import launched process")), patch.object(study.shared, "_json", side_effect=AssertionError("import wrote output")):
            importlib.reload(study)
        # Reload after removing patches so module aliases never retain mocks.
        importlib.reload(study)

    def test_original_training_config_matches_saved_metadata(self):
        original = json.loads((study.REPO / "metadata/training_budgets.json").read_text(encoding="utf-8"))["ppo_on"]["config"]
        self.assertEqual(asdict(study.training_config()), original)
        self.assertTrue(study.training_config().filters)
        self.assertEqual(study.TRAIN_TRANSITIONS, 480 * 1024 * 32)
        with self.assertRaises(ValueError):
            study.training_config(seed=2)

    def test_evaluation_precision_matches_archived_baseline(self):
        import torch
        expected = {"matmul_allow_tf32": False, "cudnn_allow_tf32": False,
                    "float32_matmul_precision": "highest"}
        self.assertEqual(study.EVALUATION_PRECISION, expected)
        training_before = asdict(study.training_config())
        previous = {"matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
                    "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
                    "float32_matmul_precision": torch.get_float32_matmul_precision()}
        try:
            # Reproduce the incompatible process defaults without launching CUDA work.
            torch.set_float32_matmul_precision("high")
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            self.assertEqual(study._set_evaluation_precision(), expected)
            self.assertFalse(torch.backends.cuda.matmul.allow_tf32)
            self.assertFalse(torch.backends.cudnn.allow_tf32)
            self.assertEqual(torch.get_float32_matmul_precision(), "highest")
            self.assertEqual(asdict(study.training_config()), training_before)
        finally:
            torch.backends.cuda.matmul.allow_tf32 = previous["matmul_allow_tf32"]
            torch.backends.cudnn.allow_tf32 = previous["cudnn_allow_tf32"]
            torch.set_float32_matmul_precision(previous["float32_matmul_precision"])

    def test_evaluation_identity_records_precision_and_invalidates_old_results(self):
        scenario = get_scenario("baseline")
        training_before = asdict(study.training_config())
        receipt = {"signature": "training-fixture", "checkpoint_sha256": "checkpoint-fixture"}
        with patch.object(study, "_read", return_value=receipt), patch.object(study, "_training_complete", return_value=True):
            identity = study._evaluation_identity(scenario)
        expected = {"matmul_allow_tf32": False, "cudnn_allow_tf32": False,
                    "float32_matmul_precision": "highest"}
        self.assertEqual(identity["evaluation_precision"], expected)
        old_identity = {k: v for k, v in identity.items() if k != "evaluation_precision"}
        self.assertNotEqual(study.shared._signature(identity), study.shared._signature(old_identity))
        incompatible = dict(identity, evaluation_precision={
            "matmul_allow_tf32": True, "cudnn_allow_tf32": True,
            "float32_matmul_precision": "high"})
        self.assertNotEqual(study.shared._signature(identity), study.shared._signature(incompatible))
        self.assertEqual(identity["training_signature"], receipt["signature"])
        self.assertEqual(asdict(study.training_config()), training_before)

    def test_plan_reuses_only_baseline(self):
        plan = study.plan()
        self.assertEqual(len(plan), 13)
        self.assertEqual(plan["id"].nunique(), 13)
        self.assertEqual(plan["training"].str.startswith("Fresh").sum(), 12)
        self.assertEqual(plan.loc[plan["training"].str.startswith("Reuse"), "id"].tolist(), ["baseline"])
        self.assertTrue((plan["transitions"] == 15_728_640).all())
        self.assertTrue((plan["simulation_dt"] == .01).all())
        self.assertTrue((plan["decision_dt"] == .05).all())

    def test_concurrency_candidates(self):
        self.assertEqual(study.concurrency_candidates(), [1, 2, 4, 6, 8, 10, 12])
        self.assertEqual(study.concurrency_candidates(7), [1, 2, 4, 6, 7])
        self.assertEqual(study.concurrency_candidates(1), [1])
        for invalid in (0, 13, -1, True, 2.5, "12"):
            with self.subTest(value=invalid), self.assertRaises(ValueError):
                study.concurrency_candidates(invalid)

    @staticmethod
    def trial(jobs, rate, free=2048, status="complete"):
        return dict(jobs=jobs, transitions_per_second=rate, minimum_free_mib=free, status=status)

    def test_selector_nonmonotonic(self):
        self.assertEqual(study.select_concurrency([self.trial(2, 60), self.trial(4, 100), self.trial(8, 85)]), 4)

    def test_selector_near_peak_prefers_fewer(self):
        self.assertEqual(study.select_concurrency([self.trial(4, 97), self.trial(6, 100), self.trial(2, 96)]), 4)

    def test_selector_rejects_oom_low_headroom_and_bad_rates(self):
        trials = [self.trial(1, 10, 1024), self.trial(2, 40, 1023), self.trial(4, 50, status="out_of_memory"), self.trial(6, 0)]
        self.assertEqual(study.select_concurrency(trials), 1)
        with self.assertRaises(RuntimeError):
            study.select_concurrency(trials[1:])

    def test_training_complete_requires_budget_signature_and_checkpoint_hash(self):
        scenario = get_scenario("excitation_050")
        with tempfile.TemporaryDirectory() as name:
            checkpoint = Path(name) / "checkpoint.pt"
            checkpoint.write_bytes(b"fixture")
            receipt = dict(status="complete", signature="expected", actual_transitions=study.TRAIN_TRANSITIONS, checkpoint=str(checkpoint), checkpoint_sha256=study._sha(checkpoint))
            with patch.object(study, "_read", return_value=receipt), patch.object(study, "_training_signature", return_value="expected"):
                self.assertTrue(study._training_complete(scenario))
                for key, value in (("status", "running"), ("signature", "old"), ("actual_transitions", 4_980_736), ("checkpoint_sha256", "wrong")):
                    original = receipt[key]
                    receipt[key] = value
                    self.assertFalse(study._training_complete(scenario), key)
                    receipt[key] = original
                checkpoint.unlink()
                self.assertFalse(study._training_complete(scenario))

    def test_evaluation_complete_requires_all_files_and_matching_receipt(self):
        scenario = get_scenario("excitation_050")
        with tempfile.TemporaryDirectory() as name:
            runs = Path(name)
            folder = runs / scenario.id / "evaluation"
            folder.mkdir(parents=True)
            files = [folder / f"{start}{suffix}.npz" for start in ("AI", "Human") for suffix in ("", "_trace")]
            for file in files:
                file.touch()
            identity = {"fixture": "evaluation"}
            receipt = dict(status="complete", matched_evaluation_signature=study.shared._signature(identity))
            with patch.object(study, "RUNS", runs), patch.object(study, "_training_complete", return_value=True), patch.object(study, "_evaluation_identity", return_value=identity), patch.object(study, "_read", return_value=receipt):
                self.assertTrue(study._evaluation_complete(scenario))
                files[-1].unlink()
                self.assertFalse(study._evaluation_complete(scenario))
                files[-1].touch()
                receipt["matched_evaluation_signature"] = "old"
                self.assertFalse(study._evaluation_complete(scenario))

    def test_baseline_evaluation_requires_matching_parity_gate(self):
        scenario = get_scenario("baseline")
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            runs = root / "runs"
            folder = runs / "baseline/evaluation"
            folder.mkdir(parents=True)
            for start in ("AI", "Human"):
                for suffix in ("", "_trace"):
                    (folder / f"{start}{suffix}.npz").touch()
            identity = {"fixture": "baseline"}
            sig = study.shared._signature(identity)
            receipt = dict(status="complete", matched_evaluation_signature=sig, checkpoint_sha256="checkpoint")
            parity = dict(status="passed", evaluation_signature=sig, checkpoint_sha256="checkpoint")
            def read(path):
                return parity if Path(path).name == "baseline_reproduction.json" else receipt
            with patch.object(study, "OUTPUT_ROOT", root), patch.object(study, "RUNS", runs), patch.object(study, "_training_complete", return_value=True), patch.object(study, "_evaluation_identity", return_value=identity), patch.object(study, "_read", side_effect=read):
                self.assertTrue(study._evaluation_complete(scenario))
                for key, value in (("status", "failed"), ("evaluation_signature", "stale"), ("checkpoint_sha256", "other")):
                    previous = parity[key]
                    parity[key] = value
                    self.assertFalse(study._evaluation_complete(scenario), key)
                    parity[key] = previous


if __name__ == "__main__":
    unittest.main()
