"""Fixed-Human continuous HJB/DGM; no switching or AI-recommendation state.
Only (t,X,Z) enters the value or policy. This PDE is independent of the nominal
AI model and can be trained while the separate nominal DGM is being solved.
"""
from __future__ import annotations
import os
os.environ.setdefault('OMP_NUM_THREADS','1');os.environ.setdefault('MKL_NUM_THREADS','1')
from pathlib import Path
import argparse,json,time,math,hashlib
import numpy as np
import torch
from torch import nn
from .kernel import fit_lift
from .paths import ROOT, CHECKPOINTS, RUNS
OUT=RUNS/'human'
DEFAULT_CHECKPOINT=CHECKPOINTS/'human'/'best.pt'
WEIGHTS,KERNEL=fit_lift();ACTIVE=np.flatnonzero(WEIGHTS>1e-12);COLS=np.array([3+2*k+j for k in ACTIVE for j in range(2)])
BETA=np.repeat((ACTIVE+1)/4,2);HUMAN_BASE=3.25;T=8.;SEED=730000017

def dump(path,obj):
 path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(obj,indent=2,allow_nan=False),encoding='utf-8');tmp.replace(path)
def utility(x):return x+.5*torch.tanh(x-1)
def terminal(x):return 1.2*utility(x)
class Block(nn.Module):
 def __init__(self,n,w):
  super().__init__();self.z=nn.Linear(n+w,w);self.g=nn.Linear(n+w,w);self.r=nn.Linear(n+w,w);self.h=nn.Linear(n+w,w)
 def forward(self,x,s):
  both=torch.cat((x,s),1);z=self.z(both).sigmoid();g=self.g(both).sigmoid();r=self.r(both).sigmoid();h=self.h(torch.cat((x,r*s),1)).tanh();return (1-g)*h+z*s
class HumanValue(nn.Module):
 def __init__(self,width=64):
  super().__init__();self.width=width;n=2+len(COLS);self.initial=nn.Linear(n,width);self.block=Block(n,width);self.out=nn.Linear(width,1)
  nn.init.normal_(self.out.weight,std=.01);nn.init.zeros_(self.out.bias)
  self.register_buffer('cols',torch.tensor(COLS,dtype=torch.long));self.register_buffer('beta',torch.tensor(BETA,dtype=torch.float32));self.register_buffer('w',torch.tensor(WEIGHTS[ACTIVE],dtype=torch.float32));self.register_buffer('B',torch.tensor([[.4,.1],[.1,.4]],dtype=torch.float32));self.register_buffer('mu',torch.tensor([.35,.25],dtype=torch.float32))
 def from_raw(self,raw):return torch.cat((raw[:,:2],raw.index_select(1,self.cols)),1)
 def forward(self,y):
  x=torch.cat((y[:,:1]/4-1,y[:,1:2]/4,torch.log1p(y[:,2:])/2),1);s=self.block(x,self.initial(x).tanh());return terminal(y[:,1])+(8-y[:,0])*(-12+self.out(s).squeeze(1))
 def raw_value(self,raw):return self(self.from_raw(raw))
class Equation:
 def __init__(self,model,q=3):
  self.model=model;device=model.beta.device;nodes,w=np.polynomial.legendre.leggauss(q);self.mark=torch.tensor(.275+.175*nodes,device=device,dtype=torch.float32);self.qw=torch.tensor(w/2,device=device,dtype=torch.float32);self.ms2=(.1**2+.1*.45+.45**2)/3
 def components(self,y,training=True):
  y=y.detach().requires_grad_(True);v=self.model(y);d=torch.autograd.grad(v.sum(),y,create_graph=True)[0];xx=torch.autograd.grad(d[:,1].sum(),y,create_graph=training,retain_graph=True)[0][:,1]
  n=len(y);q=len(self.qw);ys=y[:,None].expand(n,q,-1).clone();ys[:,:,1]-=self.mark[None];ys[:,:,2::2]+=1;ya=y.clone();ya[:,3::2]+=1
  js=(self.model(ys.reshape(n*q,-1)).reshape(n,q)*self.qw).sum(1)-v;ja=self.model(ya)-v
  history=(y[:,2:].reshape(n,-1,2)*self.model.w[None,:,None]).sum(1)@self.model.B.T
  return dict(y=y,v=v,d=d,xx=xx,js=js,ja=ja,history=history)
 def a_opt(self,vx,xx):
  den=1.58-.0016*xx;mid=((vx+.0064*xx-.32)/den.clamp_min(1e-7)).clamp(0,1);candidate=torch.stack((mid*0,mid*0+1,mid),1);score=candidate*vx[:,None]+(.5*xx[:,None]-25)*(.16+.04*candidate).square()-.75*candidate.square();score[:,2]=torch.where(den>0,score[:,2],torch.full_like(den,-torch.inf));return candidate.gather(1,score.argmax(1,keepdim=True)).squeeze(1)
 def e_score(self,c,e):
  lam=self.model.mu+(1-e[:,:,None])*c['history'][:,None,:];L=lam.sum(-1);gamma=.1+1.1*L/(1+L)
  return (.5*c['xx'][:,None]-25)*gamma.square()+lam[:,:,0]*(c['js'][:,None]-25*self.ms2)+lam[:,:,1]*c['ja'][:,None]-1.25*e.square()
 def controls(self,c):
  with torch.no_grad():
   a=self.a_opt(c['d'][:,1],c['xx']);es=torch.linspace(0,1,11,device=a.device)[None].expand(len(a),-1);e=es.gather(1,self.e_score(c,es).argmax(1,keepdim=True)).squeeze(1)
   for delta in (.05,.025,.0125):
    es=(e[:,None]+torch.tensor([-delta,0,delta],device=a.device)).clamp(0,1);e=es.gather(1,self.e_score(c,es).argmax(1,keepdim=True)).squeeze(1)
  return a,e
 def residual(self,y,training=True,details=False):
  c=self.components(y,training);a,e=self.controls(c);lam=self.model.mu+(1-e[:,None])*c['history'];L=lam.sum(1);vol=(.16+.04*a).square()+(.1+1.1*L/(1+L)).square();x=c['y'][:,1]
  r=c['d'][:,0]+(a-.18*x)*c['d'][:,1]+.5*vol*c['xx']-(self.model.beta*c['y'][:,2:]*c['d'][:,2:]).sum(1)+lam[:,0]*c['js']+lam[:,1]*c['ja']+.1*utility(x)-HUMAN_BASE-.75*a.square()-1.25*e.square()-25*(vol+lam[:,0]*self.ms2)
  return (r,(a,e),c) if details else r
class Collocation:
 def __init__(self,model,seed=SEED):self.model=model;self.rng=torch.Generator(device=model.beta.device).manual_seed(seed)
 @torch.no_grad()
 def sample(self,n,horizon=8):
  device=self.model.beta.device;rand=lambda *s:torch.rand(*s,device=device,generator=self.rng);t=8-horizon*rand(n);edge=rand(n)<.12;t[edge]=8-horizon
  x=2.5*(1-torch.exp(-.18*t))+.6*torch.sqrt(t.clamp_min(.02))*torch.randn(n,device=device,generator=self.rng);broad=rand(n)<.2;x[broad]=-5+11*rand(int(broad.sum()))
  counts=torch.poisson((.15+1.1*rand(n,2))*t[:,None],generator=self.rng).clamp_max(32);ages=rand(n,32,2)*t[:,None,None];mask=torch.arange(32,device=device)[None,:,None]<counts[:,None,:];cluster=rand(n)<.15;ages[cluster]=ages[cluster].square()/t[cluster,None,None].clamp_min(.01)
  z=(torch.exp(-ages[:,:,None,:]*self.model.beta[::2][None,None,:,None])*mask[:,:,None,:]).sum(1);z[rand(n)<.15]=0
  return torch.cat((t[:,None],x[:,None],z.reshape(n,-1)),1)
class HumanPolicy:
 def __init__(self,path=None,model=None,device='cuda'):
  if model is None:
   pack=torch.load(path or DEFAULT_CHECKPOINT,map_location=device,weights_only=False);model=HumanValue(pack['width']).to(device);model.load_state_dict(pack['model'])
  self.model=model.eval();self.eq=Equation(model)
 def act(self,raw):
  with torch.enable_grad():a,e=self.eq.controls(self.eq.components(self.model.from_raw(raw),False))
  return torch.stack((a,e,torch.zeros_like(a)),1).detach()

def statistics(x):
 x=x.detach().double();mean=float(x.mean());se=float(x.std()/math.sqrt(len(x)));return dict(mean=mean,se=se,n=len(x),lo90=mean-1.6448536269514722*se,hi90=mean+1.6448536269514722*se)
def validate(model,y):
 eq=Equation(model,5);r=torch.cat([eq.residual(b,False).detach() for b in y.split(256)]);return dict(rmse=float(r.square().mean().sqrt()),mean=float(r.mean()),mean_absolute=float(r.abs().mean()),absolute_p90=float(r.abs().quantile(.9)),maximum_absolute=float(r.abs().max()))
def evaluate_development(model):
 from .environment import evaluate
 result=evaluate(HumanPolicy(model=model),n=512,seed=731000000,mode='human',initial_regime=0)
 raw=torch.zeros(1,47,device='cuda')
 with torch.no_grad():pred=float(model.raw_value(raw))
 return statistics(result['value']),pred

def checks():
 torch.set_num_threads(1);torch.manual_seed(SEED);m=HumanValue().cuda();eq=Equation(m);y=Collocation(m).sample(64);yt=y.clone();yt[:,0]=8
 assert torch.equal(m(yt),terminal(yt[:,1]));r=eq.residual(y);r.square().mean().backward();assert torch.isfinite(r).all() and all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())
 raw=torch.zeros(64,47,device='cuda');raw[:,:2]=y[:,:2];raw[:,m.cols]=y[:,2:];other=raw.clone();other[:,43]=100;other[:,46]=-100;other[:,44:46]=50
 assert torch.equal(m.from_raw(raw),m.from_raw(other));p=HumanPolicy(model=m);assert torch.equal(p.act(raw),p.act(other));assert (p.act(raw)[:,2]==0).all()
 vx=torch.linspace(-2,5,1024,device='cuda');xx=torch.linspace(-100,100,1024,device='cuda');a=eq.a_opt(vx,xx);grid=torch.linspace(0,1,1001,device='cuda')[None];score=lambda q:q*vx[:,None]+(.5*xx[:,None]-25)*(.16+.04*q).square()-.75*q.square();assert (score(a[:,None]).squeeze(1)>=score(grid).max(1).values-2e-6).all()
 out=dict(status='passed',state='t,X,Z',nominal_or_h_or_E_inputs=False,no_switching=True,hard_terminal=True,finite_residual_backward=True,analytic_a_check=True,human_base=HUMAN_BASE)
 dump(OUT/'checks.json',out);print(json.dumps(out),flush=True)

def train(args):
 torch.set_num_threads(1);torch.set_float32_matmul_precision('high');torch.manual_seed(SEED);OUT.mkdir(parents=True,exist_ok=True);model=HumanValue().cuda();eq=Equation(model);sample=Collocation(model);valid=Collocation(model,SEED+991).sample(4096);opt=torch.optim.Adam(model.parameters(),lr=args.lr,fused=True)
 protocol=dict(method='Fixed-Human continuous-generator DGM',state='t,X,Z only',inputs_exclude=['h','E','nominal m','regime','counts'],human_base=HUMAN_BASE,AI_nominal_dependency=False,steps=args.steps,batch=args.batch,learning_rate=args.lr,seed=SEED,width=64,depth=1,teacher=False,warm_start=False,temporal_Bellman_targets=False,terminal='hard g(X)',kernel=KERNEL,selection='Highest Human-initial development return at predeclared 1000-step checks; held-out residual selection if --no-rollout is specified',development_seed=731000000,source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
 dump(OUT/'protocol.json',protocol);start=time.perf_counter();history=[];best=-math.inf;bestres=math.inf;beststep=0;have_dev=False
 for step in range(1,args.steps+1):
  horizon=min(8,.5+7.5*step/(args.steps*.35));y=sample.sample(args.batch,horizon);r=eq.residual(y,True);loss=(r/10).square().mean();opt.param_groups[0]['lr']=args.lr*(.1+.9*(1+math.cos(math.pi*step/args.steps))/2);opt.zero_grad(set_to_none=True);loss.backward();norm=nn.utils.clip_grad_norm_(model.parameters(),10);opt.step()
  if not torch.isfinite(loss):raise RuntimeError('Nonfinite Human DGM loss')
  if step%100==0 or step==1 or step==args.steps:
   row=dict(step=step,seconds=time.perf_counter()-start,horizon=horizon,train_rmse=float(r.square().mean().sqrt()),gradient_norm=float(norm))
   if step%1000==0 or step==args.steps:
    row['heldout_residual']=validate(model,valid);res=row['heldout_residual']['rmse'];pack=dict(model=model.state_dict(),width=64,step=step,protocol=protocol)
    torch.save(pack,OUT/'last.pt')
    if res<bestres:bestres=res;torch.save(pack,OUT/'best_residual.pt')
    if not getattr(args,'no_rollout',False):
     row['development'],row['predicted_initial_value']=evaluate_development(model);row['prediction_minus_development']=row['predicted_initial_value']-row['development']['mean'];score=row['development']['mean']
     if score>best or not have_dev:best=score;beststep=step;torch.save(pack,OUT/'best.pt')
     have_dev=True
    elif not have_dev and res<=bestres:beststep=step;torch.save(pack,OUT/'best.pt')
   history.append(row);dump(OUT/'history.json',history);print(json.dumps(row),flush=True)
 result=dict(status='complete',steps_completed=step,best_step=beststep,seconds=time.perf_counter()-start,development_selection_performed=have_dev,best_development_mean=best if math.isfinite(best) else None,best_residual_rmse=bestres,checkpoint=str(OUT/'best.pt'),certified_optimum=False)
 dump(OUT/'training_complete.json',result);print(json.dumps(result),flush=True)

def audit(path=None):
 from .environment import evaluate,summary
 torch.set_num_threads(1);p=HumanPolicy(path=path);start=time.perf_counter();result=evaluate(p,n=512,seed=731000000,mode='human',initial_regime=0,trace=True);raw=result['trace']['state'][:-1].reshape(-1,47);rng=torch.Generator(device='cuda').manual_seed(SEED+500000);indices=torch.randperm(len(raw),device='cuda',generator=rng)[:4096];states=raw[indices];y=p.model.from_raw(states);res=validate(p.model,y);q3=Equation(p.model,3);q5=Equation(p.model,5);diff=torch.cat([(q3.residual(z,False)-q5.residual(z,False)).detach() for z in y.split(256)])
 with torch.no_grad():pred=float(p.model.raw_value(raw[:1]))
 out=dict(status='complete',development_seed=731000000,final_test_accessed=False,mean=statistics(result['value'])['mean'],value=statistics(result['value']),predicted_initial_value=pred,prediction_minus_MC=pred-statistics(result['value'])['mean'],on_policy_residual=res,quadrature_3_vs_5=dict(rmse=float(diff.square().mean().sqrt()),maximum_absolute=float(diff.abs().max())),behavior=summary(result),validity=result['validity'],certified_optimum=False,checkpoint_sha256=hashlib.sha256(Path(path or DEFAULT_CHECKPOINT).read_bytes()).hexdigest(),seconds=time.perf_counter()-start)
 dump(OUT/'development_diagnostics.json',out);print(json.dumps(out),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--check',action='store_true');p.add_argument('--train',action='store_true');p.add_argument('--audit',action='store_true');p.add_argument('--steps',type=int,default=6000);p.add_argument('--batch',type=int,default=512);p.add_argument('--lr',type=float,default=.001);p.add_argument('--no-rollout',action='store_true');p.add_argument('--output-dir',type=Path,default=OUT);p.add_argument('--checkpoint',type=Path);p.add_argument('--nominal-path',type=Path);a=p.parse_args();OUT=a.output_dir
 if a.nominal_path:
  from .environment import configure_nominal
  configure_nominal(a.nominal_path)
 if a.check:checks()
 if a.train:train(a)
 if a.audit:audit(a.checkpoint)
