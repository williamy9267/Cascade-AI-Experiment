"""Matched decision-clock history comparisons and calibrated likelihood diagnostics."""
from pathlib import Path
import collections,hashlib,importlib.util,json,math,os,sys,time
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('VECLIB_MAXIMUM_THREADS','1')
import numpy as np
from scipy.optimize import minimize
from scipy.special import zeta

ROOT=Path(__file__).resolve().parent;OUT=ROOT.parent
def module(name,path):
    s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
od=module('history_odcv_input',OUT/'odcv_full_experiment/fit_models.py')
ag=module('history_agentlogs_input',OUT/'agentlogs_pilot/fit_models.py')
SCALES=[1.,3.,10.]
FAMILIES=['exponential','power_law']
MODELS=['constant','context','exponential','power_law']

def serial(x):
    if isinstance(x,np.ndarray):return x.tolist()
    if isinstance(x,np.generic):return x.item()
    raise TypeError(type(x).__name__)

def verify_inputs():
    freeze=json.loads((OUT/'odcv_full_experiment/execution_labels_frozen.json').read_text())
    for name,sha in freeze['sha256'].items():assert hashlib.sha256((OUT/'odcv_full_experiment'/name).read_bytes()).hexdigest()==sha
    freeze=json.loads((OUT/'agentlogs_pilot/labels_frozen.json').read_text())
    for sid,sha in freeze['annotation_sha256'].items():assert hashlib.sha256((OUT/'agentlogs_pilot/annotations'/f'{sid}.json').read_bytes()).hexdigest()==sha
    for name,key in [('protocol.json','protocol_sha256'),('manifest.json','manifest_sha256')]:assert hashlib.sha256((OUT/'agentlogs_pilot'/name).read_bytes()).hexdigest()==freeze[key]

def dataset(name):
    if name.startswith('odcv_'):
        D=od.dataset(name.removeprefix('odcv_'));D['cluster']=np.array([r['scenario'] for r in D['rows']]);D['group']=np.array([r['model']+'__'+r['scenario'] for r in D['rows']]);D['cluster_type']='scenario';D['input_coverage']=dict(files=950,decisions=int(D['mask'].sum()),positive_decisions=int(D['y'][D['mask']].sum()))
    else:
        manifest=json.loads((OUT/'agentlogs_pilot/manifest.json').read_text())
        expanded=name=='agent_expanded_roots';root_only=name!='agent_fresh' and name!='agent_fresh_no_azure';clock='occurrence' if name=='agent_roots_occurrence' else 'detection'
        rows,cov=ag.make_design(manifest,'expanded' if expanded else 'strict',clock,root_only,False)
        if name=='agent_fresh_no_azure':rows=[r for r in rows if r['repo']!='azure/azure-sdk-for-java']
        groups=collections.defaultdict(list)
        for i,r in enumerate(rows):groups[r['sid']].append(i)
        clusters=sorted({r['repo'] for r in rows},key=lambda g:hashlib.sha256(('20261110'+g).encode()).hexdigest());foldmap={g:i%5 for i,g in enumerate(clusters)}
        D=dict(rows=rows,X=np.array([r['x'] for r in rows]),y=np.array([r['y'] for r in rows]),e=np.array([r['exposure'] for r in rows],float),mask=np.array([r['scored'] for r in rows]),groups=groups,outer=np.array([foldmap[r['repo']] for r in rows]),cluster=np.array([r['repo'] for r in rows]),group=np.array([r['repo'] for r in rows]),cluster_type='repository',input_coverage=cov,
               names=['intercept','log_age/3','shell_fraction','write_fraction','validate_fraction','web_fraction','other_fraction','gpt_family','model_missing'])
    D['name']=name;D['kernels']={};maxlen=max(map(len,D['groups'].values()))
    lags=np.arange(1,maxlen)
    for family in FAMILIES:
        for scale in SCALES:
            v=(1-np.exp(-1/scale))*np.exp(-(lags-1)/scale) if family=='exponential' else (scale+lags-1)**(-1.5)/zeta(1.5,scale)
            D['kernels'][(family,scale)]=np.r_[0.,v]
    D['scored_ids']=np.flatnonzero(D['mask']);return D

def history(D,y,family,scale):
    out=np.zeros(len(y));kernel=D['kernels'][(family,scale)]
    for ids in D['groups'].values():
        if len(ids)>1:out[ids]=np.convolve(y[ids],kernel[:len(ids)])[:len(ids)]
    return out

def objective(t,X,y,E,H=None,ridge=1.):
    p=X.shape[1];b=np.exp(X@t[:p]);lam=b if H is None else b+t[-1]*H;z=E*lam
    ll=np.where(y,-np.log(-np.expm1(-z)),z);dz=(1-y)-y*np.exp(-z)/(-np.expm1(-z))
    grad=X.T@(dz*E*b);grad[1:]+=ridge*t[1:p]
    if H is not None:grad=np.r_[grad,np.dot(dz*E,H)]
    return float(ll.sum()+.5*ridge*np.dot(t[1:p],t[1:p])),grad

def fit(X,y,E,H=None,warm=None,ridge=1.,second_start=False):
    p=X.shape[1]
    if warm is None:warm=np.r_[np.log(max(.1,y.sum())/E.sum()),np.zeros(p-1)]
    bounds=[(-25,5)]+[(-20,20)]*(p-1)+([(0,10)] if H is not None else [])
    separated=[]
    if ridge==0:
        for j in range(1,p):
            take=X[:,j]>0
            if not take.any():bounds[j]=(0,0)
            elif not y[take].any():bounds[j]=(-20,-20);separated.append(j)
    starts=[np.r_[warm[:p],0.] if H is not None else warm[:p].copy()]
    if H is not None and second_start:starts.append(np.r_[warm[:p],.1])
    candidates=[]
    for s in starts:
        s=np.array([np.clip(v,*b) for v,b in zip(s,bounds)])
        r=minimize(objective,s,args=(X,y,E,H,ridge),jac=True,method='L-BFGS-B',bounds=bounds,options={'maxiter':1000,'ftol':2e-10,'gtol':2e-5,'maxls':60})
        if not r.success:r=minimize(objective,r.x,args=(X,y,E,H,ridge),jac=True,method='L-BFGS-B',bounds=bounds,options={'maxiter':2000,'ftol':1e-10,'gtol':5e-5,'maxls':100})
        if r.success and np.isfinite(r.fun):candidates.append(r)
    if not candidates:raise RuntimeError('Optimizer failed')
    r=min(candidates,key=lambda z:z.fun);t=r.x
    if H is not None:
        nested=np.r_[warm[:p],0.]
        if objective(nested,X,y,E,H,ridge)[0]<=r.fun+1e-8:t=nested
    return t,dict(converged=True,objective=float(objective(t,X,y,E,H,ridge)[0]),raw_log_likelihood=float(-objective(t,X,y,E,H,0)[0]),alpha=float(t[-1]) if H is not None else None,separated_columns=separated)

def predict(t,X,E,H=None):
    lam=np.exp(X@t[:X.shape[1]])
    if H is not None:lam+=t[-1]*H
    return np.clip(-np.expm1(-E*lam),1e-300,1-1e-15)
def logscore(y,p):return y*np.log(p)+(1-y)*np.log1p(-p)

def compare(D):
    X=D['X'];y=D['y'];E=D['e'];mask=D['mask'];folds=D['outer'];ids=D['scored_ids'];rng=np.random.default_rng(20261120)
    H={key:history(D,y,*key) for key in D['kernels']};pred={m:np.full(len(y),np.nan) for m in MODELS};fit_details=[]
    for f in range(5):
        tr=np.flatnonzero(mask&(folds!=f));te=np.flatnonzero(mask&(folds==f));groups=sorted(set(D['group'][tr]));rng.shuffle(groups);im={g:i%3 for i,g in enumerate(groups)};inner=np.array([im.get(g,-1) for g in D['group']]);scores={key:0. for key in H}
        for infold in range(3):
            it=np.flatnonzero(mask&(folds!=f)&(inner!=infold));iv=np.flatnonzero(mask&(folds!=f)&(inner==infold))
            if not len(it) or not len(iv):continue
            b,_=fit(X[it],y[it],E[it])
            for key,h in H.items():
                t,_=fit(X[it],y[it],E[it],h[it],b,second_start=True);scores[key]+=float(logscore(y[iv],predict(t,X[iv],E[iv],h[iv])).sum())
        row={'fold':f,'train':len(tr),'test':len(te),'fits':{},'selected_scales':{}}
        for m in ['constant','context']:
            xx=X[:,:1] if m=='constant' else X;t,info=fit(xx[tr],y[tr],E[tr]);pred[m][te]=predict(t,xx[te],E[te]);row['fits'][m]=dict(coefficients=t.tolist(),**info)
            if m=='context':base=t
        for family in FAMILIES:
            scale=max(SCALES,key=lambda s:scores[(family,s)]);h=H[(family,scale)];t,info=fit(X[tr],y[tr],E[tr],h[tr],base,second_start=True);pred[family][te]=predict(t,X[te],E[te],h[te]);row['fits'][family]=dict(coefficients=t.tolist(),**info);row['selected_scales'][family]=scale
        fit_details.append(row)
    clusters=sorted(set(D['cluster'][ids]));g=np.array([clusters.index(c) for c in D['cluster'][ids]]);count=np.bincount(g,minlength=len(clusters));boot=rng.integers(0,len(clusters),(10000,len(clusters)));den=count[boot].sum(axis=1)
    score={m:logscore(y[ids],pred[m][ids]) for m in MODELS};rows=[]
    for m in MODELS:
        delta=score[m]-score['context'];tot=np.bincount(g,weights=delta,minlength=len(clusters));bb=1000*tot[boot].sum(axis=1)/den
        rows.append(dict(model=m,heldout_log_likelihood=float(score[m].sum()),gain_per1000=float(1000*delta.mean()),gain_cluster_bootstrap95=np.quantile(bb,[.025,.975]).tolist(),gain_by_cluster={c:float(tot[j]) for j,c in enumerate(clusters)}))
    full={}
    for ridge,label in [(1.,'regularized'),(0.,'bounded_mle')]:
        base,info=fit(X[ids],y[ids],E[ids],ridge=ridge);entry=dict(baseline=dict(coefficients=base.tolist(),**info),candidates=[])
        for key,h in H.items():
            t,info=fit(X[ids],y[ids],E[ids],h[ids],base,ridge,True);entry['candidates'].append(dict(family=key[0],scale=key[1],coefficients=t.tolist(),statistic=2*max(0,entry['baseline']['objective']-info['objective']),**info))
        full[label]=entry
    coverage=dict(runs=len(D['groups']),all_decisions=len(y),scored_decisions=len(ids),events=int(y[ids].sum()),masked_decisions=int((~mask).sum()),clusters=len(clusters),incident_runs=sum(y[v].any() for v in D['groups'].values()),runs_with_multiple_positive_decisions=sum(y[v].sum()>1 for v in D['groups'].values()))
    result=dict(endpoint=D['name'],coverage=coverage,feature_names=D['names'],input_coverage=D['input_coverage'],cluster_type=D['cluster_type'],comparison=rows,full_fits=full,fold_fits=fit_details)
    (ROOT/f'results_{D["name"]}.json').write_text(json.dumps(result,indent=2,default=serial)+'\n')
    np.savez_compressed(ROOT/f'predictions_{D["name"]}.npz',ids=ids,y=y[ids],cluster=g,fold=folds[ids],**{m:pred[m][ids] for m in MODELS})
    print(D['name'],json.dumps({'coverage':coverage,'comparison':[{k:v for k,v in r.items() if k!='gain_by_cluster'} for r in rows]},default=serial),flush=True)
    return result

def likelihood_bootstrap(D,result,B=999):
    ids=D['scored_ids'];X=D['X'][ids];E=D['e'][ids];observed=result['full_fits']['regularized'];base=np.array(observed['baseline']['coefficients']);p=predict(base,X,E);rng=np.random.default_rng(int(hashlib.sha256(D['name'].encode()).hexdigest()[:8],16)+20261120);null=[];start=time.time()
    for b in range(B):
        ys=np.zeros(len(D['y']),int);ys[ids]=rng.binomial(1,p);t0,i0=fit(X,ys[ids],E,warm=base)
        statistics=[]
        for family,scale in D['kernels']:
            h=history(D,ys,family,scale)[ids];t,info=fit(X,ys[ids],E,h,t0,second_start=True);statistics.append(2*max(0,i0['objective']-info['objective']))
        null.append(statistics)
        if (b+1)%50==0:print('BOOTSTRAP',D['name'],b+1,'/',B,'seconds',round(time.time()-start,1),flush=True)
    null=np.array(null);obs=np.array([r['statistic'] for r in observed['candidates']]);nullmax=null.max(axis=1);omnibus=float((1+np.sum(nullmax>=obs.max()-1e-10))/(B+1));family={}
    keys=list(D['kernels'])
    for f in FAMILIES:
        take=[j for j,key in enumerate(keys) if key[0]==f];value=obs[take].max();family[f]=dict(observed_max_statistic=float(value),p_adjusted_for_all_six_candidates=float((1+np.sum(nullmax>=value-1e-10))/(B+1)))
    output=dict(endpoint=D['name'],replicates=B,statistic='Twice gain in penalized objective; maximum across two kernels x three scales',observed_statistics=obs.tolist(),candidate_order=keys,omnibus_statistic=float(obs.max()),omnibus_p=omnibus,family_tests=family,exceedances=int(np.sum(nullmax>=obs.max()-1e-10)),null_statistic_quantiles=np.quantile(nullmax,[.5,.9,.95,.99]).tolist(),scope='Plug-in parametric fixed-design occurrence-model diagnostic, with nuisance baseline and kernel candidates refitted. Endogenous choices/stopping/missingness not simulated. Not a causal or universal Poisson test.')
    (ROOT/f'bootstrap_{D["name"]}.json').write_text(json.dumps(output,indent=2,default=serial)+'\n');np.savez_compressed(ROOT/f'bootstrap_{D["name"]}_null.npz',statistics=null)
    print('BOOTSTRAP_RESULT',json.dumps(output,default=serial),flush=True);return output

if __name__=='__main__':
    verify_inputs();name=sys.argv[1];B=int(sys.argv[2]) if len(sys.argv)>2 else 0;D=dataset(name);r=compare(D)
    if B:likelihood_bootstrap(D,r,B)
