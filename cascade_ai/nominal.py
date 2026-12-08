"""Project-only HJB with intrinsic quadratic-variation penalty, solved by DGM.
Fast deployment interpolates an export of the DGM's own greedy action.
"""
from __future__ import annotations
import os
os.environ.setdefault('OMP_NUM_THREADS','1')
os.environ.setdefault('MKL_NUM_THREADS','1')
import argparse,hashlib,json,time,math
from pathlib import Path
import numpy as np
import torch
from torch import nn
from .paths import ROOT, CHECKPOINTS, RUNS
OUT=RUNS/'nominal'
DEFAULT_PATH=Path(os.environ.get('CASCADE_AI_NOMINAL', str(CHECKPOINTS/'nominal'/'solution.npz')))
DEFAULT_CHECKPOINT=CHECKPOINTS/'nominal'/'best.pt'
SPEC=dict(T=8.,mean_reversion=.18,sigma_intercept=.16,sigma_action=.04,utility_shift=1.,utility_tanh=.5,running_multiplier=.1,terminal_multiplier=1.2,ai_fixed=1.5,ai_action_square=1.,action_bounds=[0.,1.],rho_half=25.,intrinsic_QV='sigma(a)^2 only',solver='continuous HJB DGM')

def dump(path,obj):
 path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(obj,indent=2,allow_nan=False),encoding='utf-8');tmp.replace(path)
def hash_file(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def utility(x):return x+.5*torch.tanh(x-1)
def terminal(x):return 1.2*utility(x)
def tail(t,x):
 tau=8-t;c=.1/.18;d=1.2-c;M=c+d*torch.exp(-.18*tau)
 center=c-.32
 integral=center*center*tau+2*center*d*(-torch.expm1(-.18*tau))/.18+d*d*(-torch.expm1(-.36*tau))/.36
 return M*x-2.14*tau+integral/4.16,M
class Gate(nn.Module):
 def __init__(self,width):
  super().__init__();self.z=nn.Linear(width+2,width);self.g=nn.Linear(width+2,width);self.r=nn.Linear(width+2,width);self.h=nn.Linear(width+2,width)
 def forward(self,x,s):
  both=torch.cat((x,s),1);z=torch.sigmoid(self.z(both));g=torch.sigmoid(self.g(both));r=torch.sigmoid(self.r(both));h=torch.tanh(self.h(torch.cat((x,r*s),1)));return (1-g)*h+z*s
class Value(nn.Module):
 def __init__(self,width=64,depth=1):
  super().__init__();self.width=width;self.depth=depth;self.initial=nn.Linear(2,width);self.blocks=nn.ModuleList([Gate(width) for _ in range(depth)]);self.out=nn.Linear(width,1)
  nn.init.normal_(self.out.weight,std=.005);nn.init.zeros_(self.out.bias)
 def forward(self,y):
  t=y[:,0];x=y[:,1];inp=torch.stack((t/4-1,(x-1)/4),1);s=torch.tanh(self.initial(inp))
  for layer in self.blocks:s=layer(inp,s)
  linear,_=tail(t,x)
  return linear+.6*torch.tanh(x-1)+(8-t)*(.05*torch.tanh(x-1)+self.out(s).squeeze(1))
def greedy(vx,vxx):
 den=2.08-.0016*vxx;interior=((vx+.0064*vxx-.32)/den.clamp_min(1e-9)).clamp(0,1)
 candidates=torch.stack((torch.zeros_like(vx),torch.ones_like(vx),interior),1)
 scores=candidates*vx[:,None]-candidates.square()+(.5*vxx[:,None]-25)*(.16+.04*candidates).square()
 scores[:,2]=torch.where(den>0,scores[:,2],torch.full_like(den,-torch.inf));return candidates.gather(1,scores.argmax(1,keepdim=True)).squeeze(1)
def components(model,y,training=False):
 y=y.detach().requires_grad_(True);v=model(y);d=torch.autograd.grad(v.sum(),y,create_graph=True)[0];dxx=torch.autograd.grad(d[:,1].sum(),y,create_graph=training)[0][:,1]
 with torch.no_grad():a=greedy(d[:,1],dxx)
 r=d[:,0]+(a-.18*y[:,1])*d[:,1]+.5*(.16+.04*a).square()*dxx+.1*utility(y[:,1])-1.5-a.square()-25*(.16+.04*a).square()
 return r,v,a
def sample(n,rng,device='cuda'):
 t=8*torch.rand(n,device=device,generator=rng);x=-16+32*torch.rand(n,device=device,generator=rng);focus=torch.rand(n,device=device,generator=rng)<.65
 x=torch.where(focus,-4+10*torch.rand(n,device=device,generator=rng),x)
 return torch.stack((t,x),1)
def residual_stats(model,ys):
 residual=[]
 for y in ys.split(2048):
  with torch.enable_grad():r,_,_=components(model,y)
  residual.append(r.detach())
 r=torch.cat(residual);return dict(rmse=float(r.square().mean().sqrt()),mae=float(r.abs().mean()),max_abs=float(r.abs().max()),mean=float(r.mean()))
def train(steps=6000,batch=2048,width=64,depth=1):
 OUT.mkdir(parents=True,exist_ok=True);torch.set_num_threads(1);torch.manual_seed(701010001);torch.cuda.manual_seed_all(701010001)
 model=Value(width,depth).cuda();optimizer=torch.optim.Adam(model.parameters(),lr=.001);rng=torch.Generator(device='cuda').manual_seed(701010002)
 valid=sample(8192,torch.Generator(device='cuda').manual_seed(701010003));initial=residual_stats(model,valid);best=math.inf;started=time.perf_counter();history=[]
 for step in range(1,steps+1):
  lr=.001 if step<=steps*.5 else .0003 if step<=steps*.8 else .0001
  for group in optimizer.param_groups:group['lr']=lr
  y=sample(batch,rng);r,_,_=components(model,y,True);loss=r.square().mean();optimizer.zero_grad(set_to_none=True);loss.backward();nn.utils.clip_grad_norm_(model.parameters(),10.);optimizer.step()
  if step%250==0 or step==steps:
   stats=residual_stats(model,valid);row=dict(step=step,loss=float(loss),lr=lr,seconds=time.perf_counter()-started,validation=stats);history.append(row)
   if stats['rmse']<best:
    best=stats['rmse'];torch.save(dict(model=model.state_dict(),width=width,depth=depth,step=step,spec=SPEC,selection='independent continuous PDE residual only'),OUT/'best.pt')
   dump(OUT/'training.json',dict(initial=initial,history=history,spec=SPEC,steps_completed=step,seconds=time.perf_counter()-started));print(json.dumps(row),flush=True)
 torch.save(dict(model=model.state_dict(),width=width,depth=depth,step=steps,spec=SPEC),OUT/'last.pt')
 return dict(seconds=time.perf_counter()-started)
def load_model(device='cuda',path=None):
 p=torch.load(path or DEFAULT_CHECKPOINT,map_location=device,weights_only=False);m=Value(p['width'],p['depth']).to(device);m.load_state_dict(p['model']);return m.eval(),p
def _interpolate(table,tgrid,xgrid,t,x):
 tt,xx=np.broadcast_arrays(np.asarray(t,dtype=float),np.asarray(x,dtype=float));qi=(np.clip(tt,tgrid[0],tgrid[-1])-tgrid[0])/(tgrid[1]-tgrid[0]);qj=(np.clip(xx,xgrid[0],xgrid[-1])-xgrid[0])/(xgrid[1]-xgrid[0]);i=np.minimum(qi.astype(np.int64),len(tgrid)-2);j=np.minimum(qj.astype(np.int64),len(xgrid)-2);wi=qi-i;wj=qj-j
 return (1-wi)*((1-wj)*table[i,j]+wj*table[i,j+1])+wi*((1-wj)*table[i+1,j]+wj*table[i+1,j+1])
class NominalAI:
 def __init__(self,path=None):
  self.path=Path(path or DEFAULT_PATH)
  with np.load(self.path,allow_pickle=False) as z:
   assert json.loads(str(z['spec_json']))==SPEC
   self.t=z['t'].copy();self.x=z['x'].copy();self.action=z['action'].copy();self.value=z['value'].copy()
  self._torch_tables={}
 def batch_center(self,t,x,filters=None):
  t,x=np.broadcast_arrays(np.asarray(t,dtype=float),np.asarray(x,dtype=float));result=_interpolate(self.action,self.t,self.x,t,x);tail_action=(.1/.18+(1.2-.1/.18)*np.exp(-.18*(8-np.clip(t,0,8)))-.32)/2.08
  return np.where((x<self.x[0])|(x>self.x[-1]),tail_action,result).clip(0,1)
 def batch_value(self,t,x):return _interpolate(self.value,self.t,self.x,t,x)
 def tensor_center(self,t,x):
  t,x=torch.broadcast_tensors(t,x);key=(str(t.device),str(t.dtype))
  if key not in self._torch_tables:self._torch_tables[key]=torch.as_tensor(self.action,device=t.device,dtype=t.dtype)
  table=self._torch_tables[key];tt=t.clamp(0,8);xx=x.clamp(float(self.x[0]),float(self.x[-1]));qi=tt/float(self.t[1]-self.t[0]);qj=(xx-float(self.x[0]))/float(self.x[1]-self.x[0]);i=qi.long().clamp(max=len(self.t)-2);j=qj.long().clamp(max=len(self.x)-2);wi=qi-i;wj=qj-j
  out=(1-wi)*((1-wj)*table[i,j]+wj*table[i,j+1])+wi*((1-wj)*table[i+1,j]+wj*table[i+1,j+1]);tail_action=(.1/.18+(1.2-.1/.18)*torch.exp(-.18*(8-tt))-.32)/2.08
  return torch.where((x<float(self.x[0]))|(x>float(self.x[-1])),tail_action,out).clamp(0,1)
 def __call__(self,t,x):return self.tensor_center(t,x) if torch.is_tensor(t) else self.batch_center(t,x)
def export_and_audit(checkpoint=None,output=None):
 checkpoint=Path(checkpoint or OUT/'best.pt');output=Path(output or OUT/'solution.npz');output.parent.mkdir(parents=True,exist_ok=True)
 torch.set_num_threads(1);model,pack=load_model(path=checkpoint);t=np.linspace(0,8,801);x=np.linspace(-12,12,2401);tt,xx=np.meshgrid(t,x,indexing='ij');ys=torch.tensor(np.stack((tt.ravel(),xx.ravel()),1),device='cuda',dtype=torch.float32);vals=[];actions=[]
 for y in ys.split(8192):
  with torch.enable_grad():_,v,a=components(model,y)
  vals.append(v.detach().cpu().numpy());actions.append(a.detach().cpu().numpy())
 value=np.concatenate(vals).reshape(len(t),len(x));action=np.concatenate(actions).reshape(len(t),len(x));np.savez_compressed(output,t=t,x=x,value=value,action=action,spec_json=np.array(json.dumps(SPEC,sort_keys=True)),checkpoint_sha256=np.array(hash_file(checkpoint)))
 deployed=NominalAI(output);test=sample(16384,torch.Generator(device='cuda').manual_seed(701010004));stats=residual_stats(model,test)
 offgrid=test.clone();offgrid[:,1]=offgrid[:,1].clamp(-11.99,11.99);direct=[]
 for y in offgrid.split(2048):
  with torch.enable_grad():_,_,a=components(model,y)
  direct.append(a.detach())
 exact=torch.cat(direct);tab=deployed.tensor_center(offgrid[:,0],offgrid[:,1]);interp=tab-exact
 # Independent algebraic maximum verification, including nonconcave cases.
 rng=torch.Generator(device='cuda').manual_seed(701010006);vx=-5+10*torch.rand(4096,device='cuda',generator=rng);vxx=-2000+4000*torch.rand(4096,device='cuda',generator=rng);opt=greedy(vx,vxx)
 grid=torch.linspace(0,1,2001,device='cuda')[None];score=lambda a:a*vx[:,None]-a.square()+(.5*vxx[:,None]-25)*(.16+.04*a).square()
 deficit=(score(grid).max(1).values-score(opt[:,None]).squeeze(1)).max();assert float(deficit)<3e-5
 term=test.clone();term[:,0]=8
 with torch.no_grad():terminal_error=float((model(term)-terminal(term[:,1])).abs().max())
 assert terminal_error<3e-6
 # Check analytic tails solve the limiting linear-utility PDE, with QV included.
 tail_y=torch.stack((torch.linspace(0,8,401,device='cuda'),torch.full((401,),30.,device='cuda')),1).requires_grad_(True)
 lin,M=tail(tail_y[:,0],tail_y[:,1]);v_tail=lin+.6+.05*(8-tail_y[:,0]);der=torch.autograd.grad(v_tail.sum(),tail_y)[0];at=(M-.32)/2.08
 tail_res=der[:,0]+(at-.18*tail_y[:,1])*der[:,1]+.1*(tail_y[:,1]+.5)-1.5-at.square()-25*(.16+.04*at).square()
 assert float(tail_res.abs().max())<3e-6
 summary=dict(status='complete',spec=SPEC,method='Gated DGM with an autodifferentiated continuous HJB residual, hard terminal condition, and bounded scalar Hamiltonian maximum including intrinsic project QV.',checkpoint=str(checkpoint),checkpoint_sha256=hash_file(checkpoint),selected_step=pack['step'],table=str(output),table_sha256=hash_file(output),residual_independent=stats,greedy_dense_grid_max_deficit=float(deficit),terminal_max_abs=terminal_error,affine_tail_PDE_max_abs=float(tail_res.abs().max()),table_interpolation=dict(action_rmse=float(interp.square().mean().sqrt()),action_max_abs=float(interp.abs().max()),dt=.01,dx=.01,domain=[-12,12]),initial_action=float(deployed.batch_center(0,0)),initial_value=float(deployed.batch_value(0,0)),training_domain=[-16,16],deployment_outside_domain='Analytic QV-aware affine-tail optimum; an asymptotic approximation outside the exported grid.',independent_of=['Hawkes risk','recommendation errors','mitigation','switching'],includes='25 times intrinsic quadratic variation from sigma(a)^2; no Hawkes or added risk variance',information_set=['t','X'],trained_neural_network=True,supervisory_teacher=False)
 dump(OUT/'summary.json',summary);print('AUDIT',json.dumps(summary),flush=True);return summary
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--train',action='store_true');p.add_argument('--export',action='store_true');p.add_argument('--steps',type=int,default=6000);p.add_argument('--batch',type=int,default=2048);p.add_argument('--output-dir',type=Path,default=OUT);p.add_argument('--checkpoint',type=Path);args=p.parse_args();OUT=args.output_dir
 if args.train:train(args.steps,args.batch)
 if args.export:export_and_audit(checkpoint=args.checkpoint)
