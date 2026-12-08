"""Integration contracts for batching and resumable completed-run checks."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
from detailed_analysis import workflow as w
from detailed_analysis.specs import get_scenario


class WorkflowTests(unittest.TestCase):
    def test_fast_training_schedule_is_complete_and_uses_all_checkpoints(self):
        from cascade_ai.native import lr_multiplier
        cfg=w.training_config()
        unit=cfg.worlds*cfg.rollout
        self.assertEqual(cfg.transitions,1_048_576)
        self.assertEqual(cfg.transitions//unit,32)
        self.assertEqual(cfg.validate_every//unit,4)
        self.assertEqual(cfg.transitions//cfg.validate_every,8)
        self.assertEqual((cfg.dt,cfg.decision_dt),(.02,.1))
        self.assertEqual(round(8/cfg.decision_dt),80)
        self.assertEqual(lr_multiplier(cfg.matched_transitions,cfg),1.)
        self.assertAlmostEqual(lr_multiplier(cfg.decay_end,cfg),.1)
        self.assertAlmostEqual(lr_multiplier(cfg.transitions,cfg),.1)
        self.assertEqual(w.OUTPUT_ROOT.name,"fast_study")
        self.assertEqual(w.RUNS,w.OUTPUT_ROOT/"runs")
        self.assertFalse(w.baseline_compatibility(parity=False)["compatible"])

    def test_trace_batch_merge_offsets_paths_but_preserves_time(self):
        def part(n, event_path):
            return {"t":np.array([0.,.01]),"I":np.ones((2,n)),
                    "event_path":np.array(event_path,dtype=np.int32),
                    "event_time":np.array([.001]*len(event_path)),
                    "event_proposal_time":np.array([.001]*len(event_path)),
                    "event_kind":np.array([0]*len(event_path)),
                    "event_regime":np.array([1]*len(event_path))}
        merged=w._merge_trace([part(2,[0,1]),part(3,[0,2])],[0,2])
        np.testing.assert_array_equal(merged["event_path"],[0,1,2,4])
        self.assertEqual(merged["I"].shape,(2,5))
        np.testing.assert_array_equal(merged["t"],[0.,.01])
        self.assertEqual(len(merged["event_proposal_time"]),4)

    def test_completed_requires_checkpoint_content_to_match(self):
        with tempfile.TemporaryDirectory() as tmp:
            runs=Path(tmp)/"runs"
            scenario=get_scenario("baseline")
            folder=runs/scenario.id
            checkpoint=Path(tmp)/"best.pt"
            checkpoint.write_bytes(b"selected-policy")
            identity={"test":"identity"}
            sig=w._signature(identity)
            w._json(folder/"status.json",{"status":"complete","baseline_reused":False})
            w._json(folder/"training_identity.json",{"signature":sig})
            w._json(folder/"training_receipt.json",{"checkpoint":str(checkpoint)})
            w._json(folder/"evaluation_identity.json",{
                "checkpoint_sha256":w._sha(checkpoint),"paths":4,"batch":2,
                "burst_window":1.,"burst_threshold":3,
                "reporting_sha256":w._sha(w.ROOT/"reporting.py"),
                "simulation_dt":w.SIMULATION_DT,"decision_dt":w.DECISION_DT,
                "training_transitions":w.TRAIN_TRANSITIONS,"proposal_slots":w.PROPOSAL_SLOTS})
            for start in ("AI","Human"):
                for suffix in ("","_trace"):
                    target=folder/"evaluation"/f"{start}{suffix}.npz"
                    target.parent.mkdir(parents=True,exist_ok=True)
                    target.touch()
            with patch.object(w,"RUNS",runs), patch.object(w,"_training_identity",return_value=identity):
                self.assertTrue(w._completed(scenario,1,4,2,1.,3,True))
                checkpoint.write_bytes(b"changed-policy")
                self.assertFalse(w._completed(scenario,1,4,2,1.,3,True))
                checkpoint.unlink()
                self.assertFalse(w._completed(scenario,1,4,2,1.,3,True))


if __name__=="__main__":
    unittest.main()
