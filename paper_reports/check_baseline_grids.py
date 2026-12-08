"""Evaluate the two frozen filtered-PPO baselines on both report time grids.

This is a deployment/discretization diagnostic, not a training comparison.
No fitted weights or original data are modified. Within each grid, policies
share random streams. Across grids, paths are not Brownian-bridge coupled.
"""
from pathlib import Path
import sys,json,hashlib,time
import numpy as np
import pandas as pd
import torch
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from cascade_ai.native import load_policy
from cascade_ai.environment import evaluate,configure_nominal
OUT=ROOT/'paper_reports/protocol_comparison'
N=4096
SEED=867300000
Z=1.6448536269514722

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def stats(a):
 a=np.asarray(a,dtype=np.float64);m=float(a.mean());se=float(a.std(ddof=1)/np.sqrt(len(a)))
 return {'mean':m,'se':se,'lo90':m-Z*se,'hi90':m+Z*se}

def main():
 OUT.mkdir(parents=True,exist_ok=True)
 torch.set_num_threads(1)
 torch.backends.cuda.matmul.allow_tf32=True
 torch.backends.cudnn.allow_tf32=True
 configure_nominal(ROOT/'checkpoints/nominal/solution.npz')
 policies={'original':ROOT/'checkpoints/rl/ppo_on_seed1_best.pt',
           'comparative':ROOT/'detailed_analysis/continuation_study/runs/baseline/stage2/ppo_on_seed1_best.pt'}
 grids={'fine':(.01,.05),'coarse':(.02,.1)}
 records=[];arrays={};receipts=[]
 for family,checkpoint in policies.items():
  policy=load_policy('ppo',filters=True,device='cuda',path=checkpoint)
  for grid,(dt,decision_dt) in grids.items():
   for start,initial in [('AI',1),('Human',0)]:
    key=f'{family}_{grid}_{start}';t=time.perf_counter()
    result=evaluate(policy,n=N,seed=SEED,dt=dt,decision_dt=decision_dt,initial_regime=initial)
    a={k:v.cpu().numpy() for k,v in result.items() if torch.is_tensor(v) and v.ndim==1}
    np.savez_compressed(OUT/f'{key}.npz',**a)
    a['incidents']=a['state_events']+a['action_events'];a['human_pct']=100*a['human_fraction'];arrays[key]=a
    row={'policy':family,'grid':grid,'initial_regime':start,'dt':dt,'decision_dt':decision_dt,'paths':N}
    for metric in ['value','human_pct','incidents','x','volatility','switches']:
     for s,v in stats(a[metric]).items():row[f'{metric}_{s}']=v
    row['conditional_human_effort']=float(a['human_e'].sum(dtype=np.float64)/a['human_time'].sum(dtype=np.float64))
    records.append(row);receipts.append({'key':key,'checkpoint':str(checkpoint.relative_to(ROOT)),'checkpoint_sha256':sha(checkpoint),'validity':result['validity'],'seconds':time.perf_counter()-t})
    print(key,'objective',round(row['value_mean'],4),'quality',round(row['x_mean'],4),'human%',round(row['human_pct_mean'],2),flush=True)
 pd.DataFrame(records).to_csv(OUT/'baseline_grids.csv',index=False)
 diffs=[]
 for grid in grids:
  for start in ['AI','Human']:
   for metric in ['value','human_pct','incidents','x','volatility','switches']:
    diff=arrays[f'original_{grid}_{start}'][metric].astype(np.float64)-arrays[f'comparative_{grid}_{start}'][metric].astype(np.float64)
    diffs.append({'grid':grid,'initial_regime':start,'contrast':'original minus comparative baseline','metric':metric,**stats(diff)})
 pd.DataFrame(diffs).to_csv(OUT/'within_grid_policy_contrasts.csv',index=False)
 (OUT/'receipt.json').write_text(json.dumps({'status':'complete','paths_per_start':N,'evaluation_seed':SEED,'training_performed':False,'method':'ppo','filters':True,'note':'Native baseline simulator; within-grid common random numbers, no paired inference across time grids. These are two different trained policies, not a controlled training-budget comparison.','runs':receipts},indent=2),encoding='utf-8')
if __name__=='__main__':main()
