"""Command-line workflows for training, evaluation, figures and trace replay."""
import argparse,concurrent.futures,json,os,subprocess,sys,time
from pathlib import Path
from .paths import ROOT,RUNS

def run_job(name,args,env=None):
    logs=RUNS/"logs";logs.mkdir(parents=True,exist_ok=True)
    logfile=logs/f"{name}.log"
    print(f"Starting {name}; log: {logfile.relative_to(ROOT)}",flush=True)
    start=time.perf_counter()
    with logfile.open("w",encoding="utf-8") as out:
        process=subprocess.run([sys.executable,"-m",*args],cwd=ROOT,env=env,stdout=out,stderr=subprocess.STDOUT)
    if process.returncode:raise RuntimeError(f"{name} failed with code {process.returncode}; see {logfile}")
    return {"job":name,"seconds":time.perf_counter()-start,"log":logfile.relative_to(ROOT).as_posix()}

def train_all(jobs=2):
    """Train nominal DGM, then independent DGM/RL fits concurrently on the GPU."""
    import torch
    if not torch.cuda.is_available():raise RuntimeError("Full training requires a CUDA GPU")
    if jobs<1:raise ValueError("jobs must be positive")
    env=os.environ.copy();env["OMP_NUM_THREADS"]="1";env["MKL_NUM_THREADS"]="1"
    receipts=[run_job("nominal",["cascade_ai.nominal","--train","--export"],env)]
    env["CASCADE_AI_NOMINAL"]=str(RUNS/"nominal/solution.npz")
    tasks=[("oracle",["cascade_ai.oracle","--train"]),("human",["cascade_ai.human","--train"])]
    tasks += [(f"{method}_{flag}",["cascade_ai.workflow","train-one","--method",method,"--filters",flag])
              for method in ("ppo","sac","ddpg","ct") for flag in ("off","on")]
    with concurrent.futures.ThreadPoolExecutor(max_workers=jobs) as pool:
        futures=[pool.submit(run_job,name,args,env) for name,args in tasks]
        for future in concurrent.futures.as_completed(futures):
            receipt=future.result();receipts.append(receipt);print("Completed",receipt["job"],flush=True)
    (RUNS/"training_receipts.json").write_text(json.dumps(receipts,indent=2),encoding="utf-8")
    return receipts

def train_one(method,filters=True):
    import torch
    torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=True;torch.backends.cudnn.allow_tf32=True
    if method=="ct":
        from .ct_ddpg import train
        return train(filters=filters,seed=1,device="cuda")
    from .native import Config,train
    cfg=Config(method=method,filters=filters,seed=1,device="cuda")
    return train(cfg)

def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest="command",required=True)
    q=sub.add_parser("train-all");q.add_argument("--jobs",type=int,default=2)
    q=sub.add_parser("train-one");q.add_argument("--method",choices=["ppo","sac","ddpg","ct"],required=True);q.add_argument("--filters",choices=["off","on"],default="on")
    q=sub.add_parser("evaluate");q.add_argument("--paths",type=int,default=4096);q.add_argument("--seed",type=int,default=783000000);q.add_argument("--device",default="cuda");q.add_argument("--source",choices=["bundled","runs"],default="bundled");q.add_argument("--keys",nargs="*")
    sub.add_parser("figures");sub.add_parser("replay")
    a=p.parse_args()
    if a.command=="train-all":train_all(a.jobs)
    elif a.command=="train-one":train_one(a.method,a.filters=="on")
    elif a.command=="evaluate":
        from .evaluation import evaluate_all
        evaluate_all(a.keys,a.paths,a.seed,a.device,a.source)
    elif a.command=="figures":
        from .plotting import build_figures
        for path in build_figures():print(path)
    elif a.command=="replay":
        from .replay import replay
        replay()
if __name__=="__main__":main()
