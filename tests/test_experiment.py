"""Checks on the frozen numerical package and its information interface."""
import hashlib,json,unittest
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from cascade_ai.paths import ROOT,DATA

class ExperimentChecks(unittest.TestCase):
    def test_frozen_artifact_hashes(self):
        entries=json.loads((ROOT/"metadata/source_artifacts.json").read_text())
        for row in entries:
            with self.subTest(path=row["artifact"]):
                self.assertEqual(hashlib.sha256((ROOT/row["artifact"]).read_bytes()).hexdigest(),row["sha256"])

    def test_evaluation_statistics_and_accounting(self):
        from cascade_ai.evaluation import statistics, POLICY_KEYS
        rows=json.loads((DATA/"evaluation/summary.json").read_text())["rows"]
        self.assertEqual(set(rows),set(POLICY_KEYS))
        self.assertEqual(len(rows),20)
        for key,row in rows.items():
            with self.subTest(policy=key):
                z=np.load(DATA/"evaluation"/f"{key}.npz")
                self.assertEqual(len(z["value"]),4096)
                for metric in ("value","volatility","x"):
                    actual=statistics(z[metric])
                    for field in ("mean","se","lo90","hi90"):
                        self.assertAlmostEqual(actual[field],row[metric][field],places=10)
                score=z['terminal_project'].astype(float)+z['running']-z['operating']-z['rate_cost']-z['switch_cost']-25*z['qv'].astype(float)
                self.assertLess(float(np.max(np.abs(score-z['value']))),.003)
                np.testing.assert_allclose(z['qv'],z['qv_diff']+z['qv_jump'],atol=2e-5,rtol=0)
                np.testing.assert_allclose(z['volatility'],np.sqrt(z['qv']/8),atol=1e-7,rtol=0)

    def test_observation_information(self):
        from cascade_ai.environment import features
        raw=torch.zeros(4,47);raw[:,2]=torch.tensor([0.,1.,0.,1.]);raw[:,43]=torch.tensor([-1.,-.5,1.5,2.]);raw[:,46]=9.
        obs=features(raw,filters=True)
        self.assertEqual(tuple(obs.shape),(4,46))
        self.assertTrue(torch.equal(obs[[0,2],43],torch.zeros(2)))
        self.assertTrue(torch.equal(obs[[1,3],43],raw[[1,3],43]))
        raw[:,46]=-20.
        self.assertTrue(torch.equal(features(raw,filters=True),obs))
        raw[:,3:43]=1.
        self.assertTrue(torch.equal(features(raw,filters=False)[:,3:43],torch.zeros(4,40)))

    def test_selected_path(self):
        trace=pd.read_csv(DATA/'sample_path/trace.csv')
        switches=pd.read_csv(DATA/'sample_path/switches.csv')
        np.testing.assert_allclose(switches.time,[1.46,3.88,4.94,7.25],atol=1e-10)
        self.assertEqual(len(trace),801)
        self.assertTrue((np.diff(trace.qv)>=-1e-7).all())
        ai=trace.I==1
        np.testing.assert_allclose(trace.loc[ai,'a'],np.clip(trace.loc[ai,'h'],0,1),atol=1e-7)

    def test_model_and_figures(self):
        from cascade_ai.kernel import fit_lift
        from PIL import Image
        w,_=fit_lift();self.assertEqual(list(np.flatnonzero(w)),[0,4,5,18,19])
        for name in ('comparison.png','sample_path.png'):
            with Image.open(ROOT/'figures'/name) as image:
                self.assertGreaterEqual(image.width,3900)
                self.assertEqual(image.format,'PNG')
        source=(ROOT/'cascade_ai/plotting.py').read_text()
        self.assertIn(r'\widehat a_t',source)

if __name__=='__main__':unittest.main()
