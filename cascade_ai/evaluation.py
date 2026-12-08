"""Evaluate frozen or freshly trained policies under the common physical model."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import torch
from .paths import ROOT, DATA, RUNS, CHECKPOINTS

LABELS = {"oracle":"Oracle (HJB/DGM)", "ppo_on":"Hawkes-PPO", "ppo_off":"PPO",
          "sac_on":"Hawkes-SAC", "sac_off":"SAC", "ddpg_on":"Hawkes-DDPG",
          "ddpg_off":"DDPG", "ct_on":"Hawkes-CT-DDPG", "ct_off":"CT-DDPG",
          "autonomous_ai":"Pure AI", "human_dgm":"Pure Human (HJB/DGM)"}
POLICY_KEYS = [f"{name}_{reg}" for name in list(LABELS)[:9] for reg in ("A","H")] + ["autonomous_ai", "human_dgm"]

def statistics(values):
    a=np.asarray(values,dtype=np.float64)
    mean=float(a.mean());se=float(a.std(ddof=1)/np.sqrt(len(a)))
    return dict(mean=mean,se=se,lo90=mean-1.6448536269514722*se,
                hi90=mean+1.6448536269514722*se,n=len(a))

def load_policy(key, device="cuda", checkpoint_source="bundled"):
    from . import environment as env
    if checkpoint_source not in ("bundled", "runs"):
        raise ValueError("checkpoint_source must be bundled or runs")
    base=CHECKPOINTS if checkpoint_source=="bundled" else RUNS
    if checkpoint_source=="runs":
        nominal=RUNS/"nominal/solution.npz"
        if not nominal.exists():raise FileNotFoundError(nominal)
        env.configure_nominal(nominal)
    else:env.configure_nominal(CHECKPOINTS/"nominal/solution.npz")
    initial=0 if key.endswith("_H") or key=="human_dgm" else 1
    if key.startswith("oracle_"):
        from .oracle import OraclePolicy
        return OraclePolicy(path=base/"oracle/best.pt",device=device),"switching",initial
    if key=="human_dgm":
        from .human import HumanPolicy
        return HumanPolicy(path=base/"human/best.pt",device=device),"human",0
    if key=="autonomous_ai":return env.FixedPolicy(),"ai",1
    method,flag,reg=key.split("_");filters=flag=="on"
    folder="rl" if checkpoint_source=="bundled" else ("ct" if method=="ct" else "native")
    path=base/folder/f"{method}_{flag}_seed1_best.pt"
    if method=="ct":
        from .ct_ddpg import load_policy as load
        return load(filters=filters,device=device,path=path),"switching",initial
    from .native import load_policy as load
    return load(method,filters=filters,device=device,path=path),"switching",initial

def evaluate_all(keys=None,n=4096,seed=783000000,device="cuda",checkpoint_source="bundled",output_dir=None):
    """Run vectorized evaluation. Results are written below runs, not bundled data."""
    from .environment import evaluate
    if n<2:raise ValueError("At least two paths are required for a confidence interval")
    if device.startswith("cuda") and not torch.cuda.is_available():raise RuntimeError("CUDA requested but unavailable")
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=True
    torch.backends.cudnn.allow_tf32=True
    output=Path(output_dir or RUNS/"evaluation");output.mkdir(parents=True,exist_ok=True)
    rows={}
    for key in (POLICY_KEYS if keys is None else keys):
        if key not in POLICY_KEYS:raise ValueError(key)
        policy,mode,initial=load_policy(key,device,checkpoint_source)
        result=evaluate(policy,n=n,seed=seed,device=device,mode=mode,initial_regime=initial)
        arrays={k:v.detach().cpu().numpy() for k,v in result.items() if torch.is_tensor(v) and v.ndim==1}
        np.savez_compressed(output/f"{key}.npz",**arrays)
        rows[key]={k:statistics(v) for k,v in arrays.items()}|{"validity":result["validity"]}
        print(key,rows[key]["value"],flush=True)
        del policy,result
    payload=dict(status="complete",paths_per_start=n,seed=seed,checkpoint_source=checkpoint_source,rows=rows)
    (output/"summary.json").write_text(json.dumps(payload,indent=2),encoding="utf-8")
    return payload

def results_table(summary=None):
    if summary is None:summary=json.loads((DATA/"evaluation/summary.json").read_text())
    records=[]
    for key in POLICY_KEYS:
        if key not in summary["rows"]:continue
        row=summary["rows"][key]
        family=key if key in ("autonomous_ai","human_dgm") else key.rsplit("_",1)[0]
        start="Human" if key.endswith("_H") or key=="human_dgm" else "AI"
        record={"Method":LABELS[family],"Start":start}
        for metric,label in [("value","Objective"),("volatility","Path volatility"),("x","Terminal state")]:
            v=row[metric];record[label]=v["mean"];record[label+" 90% CI"]=f'[{v["lo90"]:.4f}, {v["hi90"]:.4f}]'
        records.append(record)
    return pd.DataFrame(records)
