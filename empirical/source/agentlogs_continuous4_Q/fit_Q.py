"""Direct-Q signed exponential memory with an L2 penalty on Q.

lambda = mu + max(sum Q_q Z_q, 0). Coefficients Q can be signed;
the positive part applies AFTER summing all past-event contributions.
No fitted results in the previous nonnegative analyses are overwritten.
"""
from pathlib import Path
import sys,json,hashlib,time
import numpy as np
from scipy.optimize import minimize,brentq

ROOT=Path(__file__).resolve().parent
PREVIOUS=ROOT.parent/'agentlogs_continuous5'
SIGNED_PREVIOUS=ROOT.parent/'agentlogs_continuous5_signed'
sys.path.insert(0,str(PREVIOUS))
import fit_continuous5 as old
SCALES=np.array([.4,.8,1.2,1.6]);BETA=1/SCALES;N=len(BETA)
# Configure reused generic baseline/filter helpers for this grid.
old.SCALES=SCALES;old.BETA=BETA;old.N_FILTERS=N
BOUND=10.
RHOS=[0.,.1,1.,10.]

def dump(name,x):
    (ROOT/name).write_text(json.dumps(x,indent=2,default=old.serial)+'\n')

def roots_exp(coef,rates,L):
    """All sign-change/tangent roots on (0,L), via recursive derivative isolation.

    Factoring the slowest exponential leaves a constant plus n-1 exponentials.
    Its derivative has n-1 terms, so recursively found critical points isolate
    each monotone segment. No uniform time grid or jitter is used here.
    """
    mask=coef!=0.;coef=np.asarray(coef)[mask];rates=np.asarray(rates)[mask]
    if len(coef)<=1 or np.all(coef>=0) or np.all(coef<=0):return []
    order=np.argsort(rates);coef=coef[order];rates=rates[order]-rates[order][0]
    coef=coef/np.max(np.abs(coef))
    crit=roots_exp(-rates[1:]*coef[1:],rates[1:],L)
    points=[0.,*crit,L]
    def f(t):return float(np.dot(coef,np.exp(-rates*t)))
    vals=[f(t) for t in points];roots=[]
    for t,y in zip(points[1:-1],vals[1:-1]):
        if abs(y)<1e-12:roots.append(t)
    for lo,hi,fl,fh in zip(points,points[1:],vals,vals[1:]):
        if fl*fh<0:
            roots.append(brentq(f,lo,hi,xtol=2e-12,rtol=1e-13))
    return sorted(set(t for t in roots if 1e-12<t<L-1e-12))

def prepare(sessions,panel=.25,order=12):
    ss=old.prepare(sessions);nodes,weights=np.polynomial.legendre.leggauss(order)
    for s in ss:
        s['H']=s['H']/BETA  # unnormalized unit-jump Z, not beta*Z
        t=s['events'];Hs=[];Ws=[];intervals=[]
        for k,start in enumerate(t):
            stop=t[k+1] if k+1<len(t) else s['T'];length=stop-start
            basis=s['H'][k]+1.  # post-event Z_q: each event adds one
            intervals.append((basis,length))
            boundaries=np.linspace(0,length,max(1,int(np.ceil(length/panel)))+1)
            left,right=boundaries[:-1],boundaries[1:]
            grid=(left[:,None]+right[:,None])/2+(right-left)[:,None]/2*nodes
            w=(right-left)[:,None]/2*weights
            Hs.append(np.exp(-np.outer(grid.ravel(),BETA))*basis)
            Ws.append(w.ravel())
        s['intervals']=intervals
        s['G']=np.concatenate(Hs) if Hs else np.zeros((0,N))
        s['W']=np.concatenate(Ws) if Ws else np.zeros(0)
    return ss

def cache(ss):
    c=old.cache(ss,True)
    c['G']=np.concatenate([s['G'] for s in ss]);c['W']=np.concatenate([s['W'] for s in ss])
    c['intervals']=[item for s in ss for item in s['intervals']]
    return c

def memory_integral(Q,intervals):
    integral=0.;grad=np.zeros(N)
    for basis,L in intervals:
        coef=Q*basis
        if np.all(coef<=0):continue
        cuts=[0.,*roots_exp(coef,BETA,L),L]
        for left,right in zip(cuts,cuts[1:]):
            if np.dot(coef,np.exp(-BETA*(left+right)/2))>0:
                J=basis*np.exp(-BETA*left)*(-np.expm1(-BETA*(right-left)))/BETA
                integral+=np.dot(Q,J);grad+=J
    return float(integral),grad

def objective(v,c,rho=0.,ridge=1.,exact=False):
    th=v[:4];Q=v[4:];b=np.exp(c['X']@th);raw=c['H']@Q
    lam=b+np.maximum(raw,0.)
    base,basegrad=old.baseline_integrals(th,c['T'],c['C'])
    if exact:
        integ,ig=memory_integral(Q,c['intervals'])
    else:
        vals=c['G']@Q;integ=np.dot(c['W'],np.maximum(vals,0.));ig=c['G'].T@(c['W']*(vals>0))
    grad=np.r_[basegrad.sum(axis=0)-c['X'].T@(b/lam),ig-c['H'].T@((raw>0)/lam)]
    penalty=np.r_[0.,np.full(3,ridge),np.full(N,rho)]
    value=base.sum()+integ-np.log(lam).sum()+.5*np.dot(penalty*v,v)
    return float(value),grad+penalty*v

def score(s,mod):
    if not mod.get('signed',False):return old.score(s,mod)
    return -objective(np.asarray(mod['coef']),cache([s]),0.,0.,True)[0]

def fit(ss,rho=0.,ridge=1.,seed=0,extra_starts=4,refine=True,warm_starts=None):
    c=cache(ss)
    normalized=[{**s,'H':s['H']*BETA} for s in ss]
    positive=old.fit(normalized,True,True,rho,ridge);base=old.fit(normalized,True,False,0.,ridge)
    starts=[np.r_[positive['coef'][:4],positive['coef'][4:]*BETA]]
    if warm_starts:
        starts.extend(np.asarray(v) for v in warm_starts)
    rng=np.random.default_rng(20261112+seed)
    # Signed starts keep positive net initial memory, avoiding the all-negative
    # flat region that would otherwise trap a zero-history initialization.
    for scale in [.2,1.,3.,7.][:extra_starts]:
        a=rng.normal(0,scale,N);a+=max(0.,.3-a.sum())/N
        starts.append(np.r_[np.asarray(base['coef']),np.clip(a,-BOUND,BOUND)*BETA])
    bounds=[(-20,5)]+[(-4,4)]*3+[(-BOUND*b,BOUND*b) for b in BETA]
    candidates=[]
    for label,v in [('nested_nonnegative',starts[0]),('nested_baseline',np.r_[base['coef'],np.zeros(N)])]:
        value,_=objective(v,c,rho,ridge,True)
        candidates.append({'coef':v,'objective':value,'message':label,'success':True})
    for j,v in enumerate(starts):
        res=minimize(objective,v,args=(c,rho,ridge,False),jac=True,method='L-BFGS-B',bounds=bounds,
                     options={'maxiter':1200,'ftol':1e-11,'gtol':1e-7,'maxls':40})
        if np.all(np.isfinite(res.x)):
            value,_=objective(res.x,c,rho,ridge,True)
            candidates.append({'coef':res.x,'objective':value,'message':str(res.message),'success':bool(res.success),'start':j})
    # Refine the best quadrature candidates against the root-split analytic
    # integral. Stored scores always use this integral, never quadrature scores.
    if refine:
        for candidate in sorted(candidates,key=lambda c:c['objective'])[:2]:
            res=minimize(objective,candidate['coef'],args=(c,rho,ridge,True),jac=True,
                         method='L-BFGS-B',bounds=bounds,
                         options={'maxiter':700,'ftol':1e-12,'gtol':1e-7,'maxls':40})
            if np.all(np.isfinite(res.x)):
                candidates.append({'coef':res.x,'objective':float(res.fun),'message':'exact: '+str(res.message),'success':bool(res.success)})
    best=min(candidates,key=lambda c:c['objective']);v=best['coef']
    quad,_=objective(v,c,rho,ridge,False)
    return {'signed':True,'coef':v,'rho':rho,'baseline_ridge':ridge,'penalized_objective':best['objective'],
            'optimizer_success':best['success'],'optimizer_message':best['message'],
            'quadrature_objective_minus_exact':quad-best['objective'],
            'weight_bound_active':bool(np.any(np.abs(v[4:])>BOUND*BETA-1e-5)),
            'raw_kernel_integral':float((v[4:]/BETA).sum()),'parameterization':'direct Q: memory=Z@Q; penalty=rho*||Q||^2/2',
            'candidates':[{'objective':c['objective'],'success':c['success'],'message':c['message']} for c in candidates]}

def main():
    protocol={'status':'User-requested reduction to four filters after inspecting five-filter held-out results; exploratory. If the conditional interval includes zero, try three filters at 0.5,1.0,1.5 minutes.',
              'paper':'https://arxiv.org/html/2608.19151v1','paper_sections':['1.2','3.1','3.2'],
              'model':'lambda=exp(c theta)+max(sum_q Q_q Z_q(t-),0)',
              'parameterization':'Q_q is optimized directly; penalty rho/2 * sum Q_q^2. Filters Z have unit jumps. beta only sets exponential decay.',
              'scales_minutes':SCALES,'Q_bounds':[[-BOUND*b,BOUND*b] for b in BETA],'bound_convention':'Same bound convention as previous direct-Q fit: abs(Q_q)<=10*beta_q. The timescale grid and number of filters change; direct-Q penalty is retained.',
              'stability':'No signed-sum mass cap. Finite-window fit with bounded coefficients; no stationarity or branching-ratio claim.',
              'baseline':'Same elapsed-age/model baseline and bounds as previous direct-Q fit.',
              'integration':'Positive part of total memory. Find all zero crossings within each inter-event interval, integrate exponentials over positive pieces. Analytic baseline integral.',
              'optimization':'Multiple starts with composite Gauss-Legendre quadrature; exact root-split refinement and exact scoring. Nonconvex/nonsmooth objective; no global-optimum claim.',
              'validation':'Same five outer repository folds, three inner folds, and rho candidates [0,.1,1,10]; baseline ridge1; full-data unpenalized descriptive fit.',
              'limitations':'Positive-part memory cannot lower intensity below baseline. Whole-second timestamp proxies and retrospective error labels retained; 31 events only.',
              'scope':'Current four-scale AgentLogs extension only. ODCV, original estimates and PDF unchanged.'}
    dump('protocol.json',protocol)
    previous=json.loads((PREVIOUS/'results.json').read_text());ss=prepare(json.loads((PREVIOUS/'eligible_sessions.json').read_text()))
    fm=previous['repository_fold_map'];groups=list(fm)
    # JSON stores the original deterministic order of the fold-map dictionary.
    oldfits={f['fold']:f for f in previous['fits']};folds=[];fits=[];scores={}
    for fold in range(5):
        tr=[s for s in ss if fm[s['repo']]!=fold];te=[s for s in ss if fm[s['repo']]==fold]
        if not te:continue
        gs=[g for g in groups if fm[g]!=fold];im={g:i%3 for i,g in enumerate(gs)}
        inner={};innerfits={}
        for rho in RHOS:
            value=0.;innerfits[rho]=[]
            for j in range(3):
                it=[s for s in tr if im[s['repo']]!=j];iv=[s for s in tr if im[s['repo']]==j]
                if not it or not iv:continue
                mod=fit(it,rho,1.,seed=100*fold+10*j,extra_starts=2)
                val=sum(score(s,mod) for s in iv);value+=val
                innerfits[rho].append({'fold':j,'validation_loglik':val,'model':mod})
            inner[rho]=value
            print('inner',fold,rho,value,flush=True)
        rho=max(RHOS,key=lambda r:inner[r]);mod=fit(tr,rho,1.,seed=1000+fold)
        baseline=oldfits[fold]['baseline'];row={'fold':fold,'rho':rho,'train_sessions':len(tr),'test_sessions':len(te),'baseline_loglik':0.,'signed_loglik':0.}
        for s in te:
            b=score(s,baseline);h=score(s,mod);oldscore=previous['session_scores'][s['sid']]['baseline_loglik']
            assert abs(b-oldscore)<1e-9
            scores[s['sid']]={'repo':s['repo'],'fold':fold,'T':s['T'],'events':len(s['events']),
                              'baseline_loglik':b,'signed_loglik':h,'gain':h-b}
            row['baseline_loglik']+=b;row['signed_loglik']+=h
        row['gain']=row['signed_loglik']-row['baseline_loglik'];folds.append(row)
        fits.append({'fold':fold,'baseline':baseline,'signed':mod,'rho_scores':inner,'inner_fits':innerfits})
        dump('progress.json',{'folds':folds,'fits':fits,'session_scores':scores})
        print('outer',json.dumps(row),flush=True)
    full=fit(ss,0.,0.,seed=9999)
    full_ll=sum(score(s,full) for s in ss)
    ug=sorted({s['repo'] for s in ss});rng=np.random.default_rng(old.SEED)
    gains=np.array([sum(s['gain'] for s in scores.values() if s['repo']==g) for g in ug])
    samples=gains[rng.integers(0,len(ug),size=(10000,len(ug)))].sum(axis=1)
    held={'baseline_loglik':sum(s['baseline_loglik'] for s in scores.values()),
          'signed_loglik':sum(s['signed_loglik'] for s in scores.values()),'gain':float(gains.sum()),
          'conditional_repository_bootstrap_95':np.quantile(samples,[.025,.975])}
    result={'scales_minutes':SCALES,'coverage':previous['timestamp_audit'],'full_fit':full,'full_loglik':full_ll,
            'full_baseline_loglik':previous['full_data_constrained_mle']['context_poisson']['loglik'],
            'heldout':held,'folds':folds,'fits':fits,'session_scores':scores,'repository_fold_map':fm}
    dump('results.json',result)
    print('FINAL',json.dumps({'full_loglik':full_ll,'Q':full['coef'][4:],'heldout':held},default=old.serial),flush=True)

if __name__=='__main__':main()
