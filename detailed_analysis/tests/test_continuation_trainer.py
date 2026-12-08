"""Focused stopping-rule checks for continued Hawkes-PPO."""
import unittest
import torch
from cascade_ai.native import Config
from detailed_analysis.continuation_trainer import plateau_status, behavior_metrics


class ContinuationTests(unittest.TestCase):
    def setUp(self):
        self.cfg=Config(device='cpu',minimum_transitions=0)

    def row(self,index,objective=-10.,effort=.5,with_behavior=True):
        row={'transitions':index*131072,'validation':{'mean':objective},
             'validation_AI':{'mean':objective},'validation_Human':{'mean':objective}}
        if with_behavior:
            for label in ('AI','Human'):
                row['behavior_'+label]={'human_fraction':.5,'human_effort':effort,'switches':1.,'incidents':6.,'x':2.}
        return row

    def append(self,history,row):
        history.append(row)
        row['plateau']=plateau_status(history,self.cfg)
        return row['plateau']

    def test_two_windows_required(self):
        h=[]
        for i in range(1,6):last=self.append(h,self.row(i))
        self.assertTrue(last['window_passed'])
        self.assertFalse(last['stop'])
        self.assertEqual(last['consecutive_passes'],1)
        last=self.append(h,self.row(6))
        self.assertTrue(last['stop'])
        self.assertEqual(last['consecutive_passes'],2)

    def test_old_rows_without_behavior_do_not_certify_stability(self):
        h=[self.row(i,with_behavior=False) for i in range(1,9)]
        for i in range(9,13):last=self.append(h,self.row(i))
        self.assertFalse(last['eligible'])
        last=self.append(h,self.row(13))
        self.assertTrue(last['eligible'])
        self.assertFalse(last['stop'])

    def test_behavior_drift_prevents_objective_only_plateau(self):
        h=[]
        for i in range(1,6):last=self.append(h,self.row(i,effort=.5+.006*i))
        self.assertTrue(last['objective_passed'])
        self.assertFalse(last['window_passed'])
        self.assertFalse(last['stop'])

    def test_objective_drift_prevents_behavior_only_plateau(self):
        h=[]
        for i in range(1,6):last=self.append(h,self.row(i,objective=-10+.05*i))
        self.assertFalse(last['objective_passed'])
        self.assertFalse(last['stop'])

    def test_effort_is_exposure_weighted_and_missing_effort_not_stable(self):
        result={key:torch.tensor(value,dtype=torch.float32) for key,value in
                {'human_time':[1,3],'human_fraction':[.125,.375],'human_e':[.2,2.4],
                 'switches':[1,2],'state_events':[1,2],'action_events':[3,4],'x':[1,2]}.items()}
        self.assertAlmostEqual(behavior_metrics(result)['human_effort'],.65,places=6)
        result['human_time'].zero_()
        self.assertIsNone(behavior_metrics(result)['human_effort'])
        h=[]
        for i in range(1,7):last=self.append(h,self.row(i,effort=None))
        self.assertFalse(last['stop'])


if __name__=='__main__':unittest.main()
