"""Scientific invariants and exact compatibility with the original simulator.

Run: python -m unittest discover -s detailed_analysis/tests -p test_environment.py -v
"""
import unittest

import numpy as np
import torch

from cascade_ai import environment as baseline
from detailed_analysis import environment as study
from detailed_analysis.specs import SCENARIOS, Scenario, get_scenario


class EnvironmentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_thirteen_distinct_configs(self):
        self.assertEqual(len(SCENARIOS), 13)
        self.assertEqual(len({s.id for s in SCENARIOS}), 13)
        self.assertEqual(len({(s.excitation,s.timescale,s.human_cost,s.switch_fee) for s in SCENARIOS}), 13)
        self.assertEqual(sum(s.excitation != 1 and s.human_cost != 1 for s in SCENARIOS), 4)

    def test_full_horizon_baseline_exact_parity_both_starts(self):
        for regime in (0, 1):
            with self.subTest(initial_regime=regime):
                original = baseline.DynamicEnv(n=32,seed=891235,device="cpu",initial_regime=regime)
                replica = study.DynamicEnv(n=32,seed=891235,device="cpu",initial_regime=regime,scenario="baseline")
                actions = torch.tensor([.65,.7,2.8]).expand(32,3)
                for _ in range(160):
                    old = original.step(actions)
                    new = replica.step(actions)
                    for a,b in zip(old[:3], new[:3]):
                        self.assertTrue(torch.equal(a,b), "Baseline state/reward/done changed")
                self.assertEqual(original.check(), replica.check())
                for name, value in original.stats.items():
                    self.assertTrue(torch.equal(value,replica.stats[name]), name)

    def test_fast_grid_full_horizon_parity_traces_and_decomposition(self):
        # The explicit fast plan changes only the declared discretization. Both
        # starts must still reach T=8, and exact parity applies to the original
        # integrator run on this same dt=.02 / decision_dt=.1 grid.
        for regime in (0, 1):
            with self.subTest(initial_regime=regime):
                original = baseline.DynamicEnv(n=16,seed=54612,device="cpu",initial_regime=regime,
                                               dt=.02,decision_dt=.1)
                replica = study.DynamicEnv(n=16,seed=54612,device="cpu",initial_regime=regime,
                                           dt=.02,decision_dt=.1,scenario="baseline",record=True,
                                           trace_flush_steps=31)
                actions = torch.tensor([.65,.7,2.8]).expand(16,3)
                for _ in range(80):
                    old = original.step(actions)
                    new = replica.step(actions)
                    self.assertTrue(all(torch.equal(a,b) for a,b in zip(old[:3],new[:3])))
                self.assertTrue(bool(new[2].all()))
                torch.testing.assert_close(replica.state[:,0],torch.full((16,),8.),rtol=0,atol=0)
                for name,value in original.stats.items():
                    self.assertTrue(torch.equal(value,replica.stats[name]),name)
                tr=replica.finish_trace()
                self.assertEqual(tr["X"].shape,(400,16))
                np.testing.assert_allclose(tr["t"],np.arange(400)*.02,rtol=0,atol=2e-6)
                self.assertTrue(np.all(np.diff(tr["t"])>0))
                incident=tr["event_kind"]<2
                np.testing.assert_array_equal(tr["event_time"][incident],tr["event_proposal_time"][incident])
                delay=tr["event_time"][~incident]-tr["event_proposal_time"][~incident]
                self.assertTrue(np.all((delay>=0)&(delay<=.02001)))
                for key,kind in (("state_events",0),("action_events",1),("takeovers",2),("delegations",3)):
                    counts=np.bincount(tr["event_path"][tr["event_kind"]==kind],minlength=16)
                    np.testing.assert_array_equal(tr[key].sum(axis=0),counts)
                    np.testing.assert_array_equal(replica.stats[key].numpy(),counts)
                stats=replica.stats
                cost=sum(stats[k] for k in ("human_fixed","human_action_cost","human_effort_cost","ai_fixed","ai_action_cost"))
                torch.testing.assert_close(cost,stats["operating"],rtol=2e-5,atol=2e-5)
                objective=stats["running"]+baseline.terminal(replica.state[:,1])-stats["operating"]-stats["rate_cost"]-stats["switch_cost"]-25*stats["qv"]
                torch.testing.assert_close(stats["value"],objective,rtol=2e-5,atol=2e-4)
                replica.check()
        # The changed physical timescale is private and resets independently of
        # the public policy filter bank on the coarse grid as on the baseline.
        env=study.DynamicEnv(n=4,device="cpu",dt=.02,decision_dt=.1,scenario="timescale_050")
        env._physical_z.fill_(3)
        env.state[:,3:43]=2
        env.reset_done(torch.tensor([True,False,True,False]))
        self.assertEqual(float(env._physical_z[[0,2]].sum()),0.)
        self.assertEqual(float(env.state[[0,2],3:43].sum()),0.)
        self.assertTrue(bool((env._physical_z[[1,3]]==3).all()))

    def test_explicit_fast_proposal_capacity_all_scenarios(self):
        # Twelve candidate slots are an explicit fast-plan numerical setting;
        # the original default remains ten for exact baseline compatibility.
        for scenario in SCENARIOS:
            with self.subTest(scenario=scenario.id):
                env=study.DynamicEnv(n=4,seed=3344,device="cpu",dt=.02,decision_dt=.1,
                                     scenario=scenario,record=True,proposal_slots=12)
                self.assertEqual(env.slots,12)
                self.assertEqual(env.slot.shape,(1,12))
                for _ in range(2):
                    env.step(torch.tensor([.5,.6,3.]).expand(4,3))
                self.assertEqual(env.finish_trace()["I"].shape,(10,4))
                self.assertEqual(env.check()["slots"],12)
        before_scenario,before_slots=study._SCENARIO,study._PROPOSAL_SLOTS
        try:
            study.configure("timescale_050",proposal_slots=12)
            self.assertEqual(study.DynamicEnv(n=2,device="cpu").slots,12)
            self.assertEqual(study.DynamicEnv(n=2,device="cpu",proposal_slots=10).slots,10)
            for invalid in (0,-1,1.5,True,"12"):
                with self.assertRaises(ValueError):
                    study.configure("baseline",proposal_slots=invalid)
                with self.assertRaises(ValueError):
                    study.DynamicEnv(n=2,device="cpu",proposal_slots=invalid)
            study.configure("baseline")
            self.assertEqual(study.DynamicEnv(n=2,device="cpu").slots,10)
        finally:
            study.configure(before_scenario,proposal_slots=before_slots)

    def test_kernel_mass_and_fixed_mu(self):
        for scenario in SCENARIOS:
            env = study.DynamicEnv(n=3,device="cpu",scenario=scenario)
            np.testing.assert_allclose((env.physical_weights/env.physical_beta).numpy(),
                                       (env.weights/env.beta).numpy(),rtol=1e-7,atol=1e-9)
            torch.testing.assert_close(env.physical_beta, env.beta/scenario.timescale)
            torch.testing.assert_close(env.physical_weights, env.weights/scenario.timescale)
            torch.testing.assert_close(env.B, baseline.tensors("cpu")[3]*scenario.excitation)
            torch.testing.assert_close(env.mu, torch.tensor([.35,.25]), rtol=0,atol=0)
            z = torch.full((3,20,2), 2.)
            torch.testing.assert_close(env.physical_rates(z,torch.ones(3)),env.mu.expand(3,2),rtol=0,atol=0)

    def test_cost_changes_leave_dynamics_and_other_costs_fixed(self):
        policy = baseline.FixedPolicy(a=.65,e=.7,nu=2.8)
        base = study.evaluate(policy,n=8,seed=1212,device="cpu",scenario="baseline",initial_regime=1)
        for scenario in ("human_cost_125", "switch_fee_200"):
            result = study.evaluate(policy,n=8,seed=1212,device="cpu",scenario=scenario,initial_regime=1)
            for key in ("x","E","qv","switches","state_events","action_events","human_time","human_e","rate_cost",
                        "human_action_cost","human_effort_cost","ai_fixed","ai_action_cost"):
                self.assertTrue(torch.equal(base[key],result[key]), (scenario,key))
            factor = get_scenario(scenario).human_cost if scenario.startswith("human") else get_scenario(scenario).switch_fee
            cost = "human_fixed" if scenario.startswith("human") else "switch_cost"
            torch.testing.assert_close(result[cost],base[cost]*factor,rtol=2e-5,atol=2e-5)
            torch.testing.assert_close(result['value']-base['value'],base[cost]-result[cost],rtol=1e-4,atol=8e-5)

    def test_trace_count_and_objective_reconciliation(self):
        for scenario in ("baseline","timescale_050"):
            r = study.evaluate(baseline.FixedPolicy(.5,.6,4), n=12, seed=423, device="cpu", record=True,
                               scenario=scenario, trace_flush_steps=37)
            tr = r["trace"]
            self.assertEqual(tr["X"].shape,(800,12))
            self.assertTrue(np.all(np.diff(tr["t"])>0))
            self.assertTrue(np.all((tr['event_time']>=0)&(tr['event_time']<=8.00001)))
            incident = tr["event_kind"] < 2
            np.testing.assert_array_equal(tr["event_time"][incident],tr["event_proposal_time"][incident])
            delay = tr["event_time"][~incident]-tr["event_proposal_time"][~incident]
            self.assertTrue(np.all((delay >= 0) & (delay <= .01001)))
            for key,kind in (("state_events",0),("action_events",1),("takeovers",2),("delegations",3)):
                sparse = np.bincount(tr['event_path'][tr['event_kind']==kind],minlength=12)
                np.testing.assert_array_equal(tr[key].sum(axis=0),sparse)
                np.testing.assert_array_equal(r[key].numpy(),sparse)
            for key in ("state_events","action_events"):
                torch.testing.assert_close(r[key],r[key+"_human"]+r[key+"_ai"],rtol=0,atol=0)
            torch.testing.assert_close(r['switches'],r['takeovers']+r['delegations'],rtol=0,atol=0)
            costs=sum(r[k] for k in ("human_fixed","human_action_cost","human_effort_cost","ai_fixed","ai_action_cost"))
            torch.testing.assert_close(costs,r['operating'],rtol=2e-5,atol=2e-5)
            objective=r['running']+r['terminal_project']-r['operating']-r['rate_cost']-r['switch_cost']-25*r['qv']
            torch.testing.assert_close(r['value'],objective,rtol=2e-5,atol=2e-4)

    def test_multiple_switches_are_recorded_in_actual_time_order(self):
        env = study.DynamicEnv(n=1,device='cpu',record=True,trace_flush_steps=1)
        zeros=torch.zeros(1);ones=torch.ones(1)
        accepted=torch.zeros((1,3,10),dtype=torch.bool)
        accepted[0,2,:3]=True
        uniforms=torch.zeros((1,3,10,3))
        uniforms[0,2,:3,2]=torch.tensor([.8,.2,.5])
        env._record_step(zeros,ones,zeros,zeros,zeros,zeros,torch.zeros((1,2)),zeros,zeros,
                         torch.tensor([2.]),torch.tensor([1.]),accepted,uniforms)
        tr=env.finish_trace()
        order=np.argsort(tr['event_proposal_time'])
        np.testing.assert_allclose(tr['event_time'], .01, rtol=0, atol=1e-9)
        np.testing.assert_allclose(tr['event_proposal_time'][order], [.002,.005,.008], rtol=0, atol=1e-9)
        np.testing.assert_array_equal(tr['event_kind'][order],[2,3,2])
        np.testing.assert_array_equal(tr['event_regime'][order],[1,0,1])

    def test_hidden_filters_reset_and_do_not_change_policy_features(self):
        env=study.DynamicEnv(n=4,device='cpu',scenario='timescale_050')
        env._physical_z.fill_(2)
        env.state[:,3:43]=1
        obs=baseline.features(env.state)
        env._physical_z.fill_(50)
        self.assertTrue(torch.equal(obs,baseline.features(env.state)))
        self.assertEqual(obs.shape,(4,46))
        env.reset_done(torch.tensor([True,False,True,False]))
        self.assertEqual(float(env._physical_z[[0,2]].sum()),0)
        self.assertEqual(float(env.state[[0,2],3:43].sum()),0)
        self.assertTrue(bool((env._physical_z[[1,3]]==50).all()))
        env.reset()
        self.assertEqual(float(env._physical_z.sum()),0)


if __name__ == "__main__":
    unittest.main()
