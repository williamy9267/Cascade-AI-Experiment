"""Five fixed continuous-time exponential kernels on audited occurrence timestamps.

Raw point-process log likelihood is always reported without training penalties.
This is a finite-window, timestamp-proxy fit, not an interval-censored likelihood.
"""
from pathlib import Path
import json, hashlib
import numpy as np
from scipy.optimize import minimize

ROOT=Path(__file__).resolve().parent
SCALES=np.array([.3,.6,.9,1.2,1.5])  # user-requested timescales in minutes
N_FILTERS=len(SCALES)
BETA=1/SCALES
RHOS=[0.,.1,1.,10.]
MASS_CAP=.95
SEED=20261110

def serial(x):
    if isinstance(x,np.ndarray): return x.tolist()
    if isinstance(x,np.generic): return x.item()
    raise TypeError(type(x))

def dump(name,x):
    (ROOT/name).write_text(json.dumps(x,indent=2,default=serial)+'\n')

def features(t,model):
    t=np.asarray(t,float)
    return np.column_stack([np.ones(len(t)),np.log1p(t),np.full(len(t),float('gpt' in model or 'codex' in model)),np.full(len(t),float(not model or model=='unknown'))])

def prepare(sessions):
    out=[]
    for s in sessions:
        s=dict(s);t=np.asarray(s['events']);s['events']=t
        s['X']=features(t,s['model']);s['cov']=features([0],s['model'])[0]
        h=np.zeros((len(t),N_FILTERS));z=np.zeros(N_FILTERS);previous=0.
        for k,time in enumerate(t):
            z*=np.exp(-BETA*(time-previous))
            h[k]=BETA*z  # predictable (pre-jump) intensity
            z+=1;previous=time
        s['H']=h
        s['kernel_integral']=(-np.expm1(-np.outer(s['T']-t,BETA))).sum(axis=0)
        out.append(s)
    return out

def cache(ss,context):
    p=4 if context else 1
    return {'X':np.concatenate([s['X'][:,:p] for s in ss]),
            'H':np.concatenate([s['H'] for s in ss]),
            'K':sum((s['kernel_integral'] for s in ss),np.zeros(N_FILTERS)),
            'T':np.array([s['T'] for s in ss]),
            'C':np.array([s['cov'][:p] for s in ss]),'p':p}

def baseline_integrals(theta,T,C):
    if len(theta)==1:
        values=np.exp(theta[0])*T
        return values,values[:,None]
    q=theta[1]+1.;L=np.log1p(T)
    if abs(q)<1e-5:
        J=L+q*L**2/2+q*q*L**3/6+q**3*L**4/24
        D=L**2/2+q*L**3/3+q*q*L**4/8+q**3*L**5/30
    else:
        E=np.exp(q*L);J=np.expm1(q*L)/q;D=((q*L-1)*E+1)/(q*q)
    amp=np.exp(theta[0]+C[:,2:]@theta[2:]);I=amp*J
    return I,np.column_stack([I,amp*D,I[:,None]*C[:,2:]])

def objective(v,c,memory,rho,baseline_ridge):
    p=c['p'];theta=v[:p]
    b=np.exp(c['X']@theta)
    lam=b+c['H']@v[p:] if memory else b
    ints,derivs=baseline_integrals(theta,c['T'],c['C'])
    loss=ints.sum()-np.log(lam).sum()
    grad=derivs.sum(axis=0)-c['X'].T@(b/lam)
    if memory:
        loss+=c['K']@v[p:]
        grad=np.r_[grad,c['K']-c['H'].T@(1/lam)]
    penalty=np.r_[0.,np.full(p-1,baseline_ridge),np.full(N_FILTERS,rho) if memory else []]
    return float(loss+.5*np.dot(penalty*v,v)),grad+penalty*v

def fit(ss,context,memory,rho=0.,baseline_ridge=1.):
    c=cache(ss,context);p=c['p'];n=len(c['X']);T=c['T'].sum()
    init=np.zeros(p);init[0]=np.log(max(1e-7,(n+.5)/(T+1)))
    bounds=[(-20.,5.)]+[(-4.,4.)]*(p-1)
    base=minimize(objective,init,args=(c,False,0.,baseline_ridge),jac=True,
                  bounds=bounds,method='L-BFGS-B',options={'maxiter':2000,'ftol':1e-13,'gtol':1e-8})
    if not base.success: raise RuntimeError('Baseline optimization: '+base.message)
    candidates=[{'v':base.x,'loss':float(base.fun),'success':True,'message':str(base.message)}]
    if memory:
        candidates=[]
        starts=[np.r_[base.x,np.zeros(N_FILTERS)]]
        for mass in [.15,.6]:
            th=base.x.copy();th[0]+=np.log(1-mass)
            starts.append(np.r_[th,np.full(N_FILTERS,mass/N_FILTERS)])
        # Exact baseline candidate ensures nesting, even at the excitation boundary.
        baseline_v=starts[0]
        candidates.append({'v':baseline_v,'loss':objective(baseline_v,c,True,rho,baseline_ridge)[0],
                           'success':True,'message':'nested zero-history baseline'})
        constraint={'type':'ineq','fun':lambda v:MASS_CAP-v[p:].sum(),
                    'jac':lambda v:np.r_[np.zeros(p),-np.ones(N_FILTERS)]}
        for v in starts:
            res=minimize(objective,v,args=(c,True,rho,baseline_ridge),jac=True,
                         bounds=bounds+[(0.,MASS_CAP)]*N_FILTERS,constraints=[constraint],
                         method='SLSQP',options={'maxiter':2000,'ftol':1e-11})
            feasible=res.x[p:].min()>=-1e-9 and res.x[p:].sum()<=MASS_CAP+1e-8
            if res.success and feasible and np.isfinite(res.fun):
                candidates.append({'v':res.x,'loss':float(res.fun),'success':True,'message':str(res.message)})
        if len(candidates)==1: raise RuntimeError('All mixture starts failed')
    best=min(candidates,key=lambda z:z['loss'])
    return {'context':context,'memory':memory,'rho':rho,'baseline_ridge':baseline_ridge,
            'coef':best['v'],'penalized_objective':best['loss'],
            'optimization_candidates':[{'objective':z['loss'],'message':z['message']} for z in candidates],
            'total_kernel_mass':float(best['v'][p:].sum()) if memory else 0.,
            'mass_cap_active':bool(memory and best['v'][p:].sum()>MASS_CAP-1e-6)}

def score(s,mod):
    c=cache([s],mod['context'])
    return -objective(np.asarray(mod['coef']),c,mod['memory'],0.,0.)[0]

def total_score(ss,mod):
    return sum(score(s,mod) for s in ss)

def choose_rho(ss,ordered_groups):
    im={g:i%3 for i,g in enumerate(ordered_groups)}
    vals={};fits={}
    for rho in RHOS:
        vals[rho]=0.;fits[rho]=[]
        for j in range(3):
            tr=[s for s in ss if im[s['repo']]!=j];va=[s for s in ss if im[s['repo']]==j]
            if not tr or not va: continue
            mod=fit(tr,True,True,rho,1.)
            val=total_score(va,mod);vals[rho]+=val
            fits[rho].append({'fold':j,'train_sessions':len(tr),'validation_sessions':len(va),
                              'validation_loglik':val,'model':mod})
    rho=max(RHOS,key=lambda r:vals[r])
    return rho,vals,fits

def main():
    protocol={'status':'User-requested exploratory five-scale follow-up after inspecting the eight-filter results; original audited cohort and folds unchanged.',
              'time_unit':'minute','scales_minutes':SCALES,'rates_per_minute':BETA,
              'kernel':'K(u)=sum_q a_q beta_q exp(-beta_q u), a_q>=0; sum a_q <= 0.95',
              'intensity':'lambda(t)=exp(theta0+theta1 log(1+t)+theta2 model_gpt_codex+theta3 model_unknown)+sum_{ti<t}K(t-ti)',
              'history':'Z0=0, exponential decay over elapsed minutes, unit jump per error-bearing decision; no family deduplication.',
              'baseline_covariates':['intercept','log(1+elapsed_minutes)','model_gpt_codex','model_unknown'],
              'baseline_bounds':[[-20,5],[-4,4],[-4,4],[-4,4]],
              'full_data_estimation':'Constrained unpenalized maximum likelihood for both matched models; three mixture initializations plus exact nested baseline.',
              'heldout_estimation':'Baseline ridge 1 on non-intercept coefficients in both models; mixture ridge rho selected by 3 inner repository folds from [0,.1,1,10].',
              'outer_validation':'Five fixed repository folds using original seed and all 14 original repository groups; no session crosses folds.',
              'heldout_history':'Parameters fixed; past occurrence events in held-out sessions update filters; retrospective event availability, not online detection timing.',
              'uncertainty':'10000 paired repository-cluster bootstrap replicates conditional on fitted folds; no likelihood-ratio p-value.',
              'clock_limit':'Exact analytic likelihood conditional on second-resolution timestamp proxies, not exact inference for latent unrounded times.',
              'scope':'AgentLogs only. Original eight-filter fit, final report, and ODCV files unchanged.'}
    dump('protocol.json',protocol)
    ss=prepare(json.loads((ROOT/'eligible_sessions.json').read_text()))
    manifest=json.loads((ROOT.parent/'agentlogs_pilot/manifest.json').read_text())
    groups=sorted({m.get('repo') or 'task:'+str(m.get('task_id')) for m in manifest},key=lambda g:hashlib.sha256((str(SEED)+g).encode()).hexdigest())
    fm={g:i%5 for i,g in enumerate(groups)}
    fits=[];scores={};folds=[]
    for f in range(5):
        tr=[s for s in ss if fm[s['repo']]!=f];te=[s for s in ss if fm[s['repo']]==f]
        if not te: continue
        rho,values,innerfits=choose_rho(tr,[g for g in groups if fm[g]!=f])
        baseline=fit(tr,True,False)
        hawkes=fit(tr,True,True,rho)
        fits.append({'fold':f,'baseline':baseline,'hawkes5':hawkes,'rho_scores':values,'inner_fits':innerfits})
        row={'fold':f,'train_sessions':len(tr),'test_sessions':len(te),'train_events':sum(len(s['events']) for s in tr),
             'test_events':sum(len(s['events']) for s in te),'rho':rho,'baseline_loglik':0.,'hawkes5_loglik':0.}
        for s in te:
            b,h=score(s,baseline),score(s,hawkes)
            scores[s['sid']]={'repo':s['repo'],'fold':f,'T':s['T'],'events':len(s['events']),
                              'baseline_loglik':b,'hawkes5_loglik':h,'gain':h-b}
            row['baseline_loglik']+=b;row['hawkes5_loglik']+=h
        row['gain']=row['hawkes5_loglik']-row['baseline_loglik'];folds.append(row)
        print('Outer fold',f,json.dumps(row),flush=True)
        dump('progress.json',{'folds':folds})
    assert set(scores)=={s['sid'] for s in ss}
    ug=sorted({s['repo'] for s in ss});rng=np.random.default_rng(SEED)
    bg=np.array([sum(v['gain'] for v in scores.values() if v['repo']==g) for g in ug])
    boot=bg[rng.integers(0,len(ug),size=(10000,len(ug)))].sum(axis=1)
    full={}
    for name,context,memory in [('constant_poisson',False,False),('context_poisson',True,False),('context_hawkes5',True,True)]:
        mod=fit(ss,context,memory,0.,0.)
        full[name]={'model':mod,'loglik':total_score(ss,mod)}
        print('Full-data',name,full[name]['loglik'],flush=True)
    b=sum(v['baseline_loglik'] for v in scores.values());h=sum(v['hawkes5_loglik'] for v in scores.values())
    result={'timestamp_audit':json.loads((ROOT/'timestamp_audit.json').read_text())['summary'],
            'scales_minutes':SCALES,'full_data_constrained_mle':full,
            'heldout':{'baseline_loglik':b,'hawkes5_loglik':h,'gain':h-b,
                       'gain_per_event':(h-b)/sum(len(s['events']) for s in ss),
                       'gain_conditional_repository_bootstrap_95':np.quantile(boot,[.025,.975]),
                       'repositories':len(ug),'sessions':len(ss)},
            'folds':folds,'fits':fits,'session_scores':scores,'repository_fold_map':fm}
    dump('results.json',result)
    print('HELDOUT',json.dumps(result['heldout'],default=serial),flush=True)

if __name__=='__main__':main()
