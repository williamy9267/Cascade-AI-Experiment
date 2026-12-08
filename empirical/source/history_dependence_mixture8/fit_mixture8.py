"""Exploratory, matched exponential-mixture comparison; never overwrite prior fits."""
from pathlib import Path
import hashlib, importlib.util, json, os, time
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('VECLIB_MAXIMUM_THREADS', '1')
import numpy as np
from scipy.optimize import minimize, check_grad

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT.parent / 'history_dependence'
spec = importlib.util.spec_from_file_location('original_history', SOURCE / 'experiment.py')
old = importlib.util.module_from_spec(spec)
spec.loader.exec_module(old)
SCALES = np.arange(.5, 4.01, .5)
PENALTIES = [0., .1, 1., 10.]


def objective(t, X, y, E, F, rho):
    p = X.shape[1]
    base = np.exp(X @ t[:p])
    w = t[p:]
    z = E * (base + F @ w)
    prob = -np.expm1(-z)
    loss = np.where(y, -np.log(prob), z).sum()
    dz = (1-y) - y*np.exp(-z)/prob
    gb = X.T @ (dz*E*base)
    gb[1:] += t[1:p]
    gw = F.T @ (dz*E) + rho*w
    return float(loss + .5*np.dot(t[1:p], t[1:p]) + .5*rho*np.dot(w,w)), np.r_[gb,gw]


def raw_score(t, X, y, E, F):
    p = X.shape[1]
    z = E * (np.exp(X @ t[:p]) + F @ t[p:])
    return np.where(y, np.log(-np.expm1(-z)), -z)


def fit(X, y, E, F, rho, base, extra=()):
    p = X.shape[1]
    starts = [np.r_[base[:p], np.zeros(len(SCALES))],
              np.r_[base[:p], np.full(len(SCALES), .03)], *extra]
    bounds = [(-25.,5.)] + [(-20.,20.)]*(p-1) + [(0.,10.)]*len(SCALES)
    candidates = []
    for start in starts:
        r = minimize(objective, start, args=(X,y,E,F,rho), jac=True,
                     method='L-BFGS-B', bounds=bounds,
                     options={'maxiter':2000,'ftol':1e-12,'gtol':1e-6,'maxls':80})
        if not r.success:
            r = minimize(objective, r.x, args=(X,y,E,F,rho), jac=True,
                         method='L-BFGS-B', bounds=bounds,
                         options={'maxiter':4000,'ftol':1e-13,'gtol':2e-6,'maxls':100})
        if r.success and np.isfinite(r.fun):
            candidates.append(r)
    if not candidates:
        raise RuntimeError('No converged mixture optimization')
    result = min(candidates, key=lambda r:r.fun)
    assert result.fun <= objective(starts[0], X,y,E,F,rho)[0] + 1e-6
    grad = result.jac.copy()
    for j,(lo,hi) in enumerate(bounds):
        if result.x[j] <= lo+1e-7 and grad[j] > 0: grad[j] = 0
        if result.x[j] >= hi-1e-7 and grad[j] < 0: grad[j] = 0
    if np.abs(grad).max() >= 1e-3:
        refined = minimize(objective, result.x, args=(X,y,E,F,rho), jac=True,
                           method='L-BFGS-B', bounds=bounds,
                           options={'maxiter':6000,'ftol':1e-15,'gtol':1e-7,'maxls':100})
        if refined.success and refined.fun <= result.fun+1e-9:
            result=refined
            grad=result.jac.copy()
            for j,(lo,hi) in enumerate(bounds):
                if result.x[j] <= lo+1e-7 and grad[j] > 0: grad[j]=0
                if result.x[j] >= hi-1e-7 and grad[j] < 0: grad[j]=0
    return result.x, {'converged':True, 'objective':float(result.fun),
        'raw_log_likelihood':float(raw_score(result.x,X,y,E,F).sum()),
        'weights':result.x[p:].tolist(), 'baseline_coefficients':result.x[:p].tolist(),
        'projected_gradient_max':float(np.abs(grad).max()),
        'weight_at_upper_bound':bool(np.any(result.x[p:] >= 10-1e-6))}


def filters(D):
    r = np.exp(-1/SCALES)
    F = np.zeros((len(D['y']), len(SCALES)))
    for ids in D['groups'].values():
        state = np.zeros(len(SCALES))
        for idx in ids:
            F[idx] = state
            # Preserves the original recorded-signal convention at masked gaps.
            state = r*state + (1-r)*D['y'][idx]
        assert np.all(F[ids[0]] == 0)
    for j,scale in enumerate(SCALES):
        reference = np.zeros(len(D['y']))
        for ids in D['groups'].values():
            lag = np.arange(1,len(ids))
            kernel = np.r_[0.,(1-np.exp(-1/scale))*np.exp(-(lag-1)/scale)]
            reference[ids] = np.convolve(D['y'][ids],kernel)[:len(ids)]
        assert np.allclose(F[:,j],reference,atol=1e-14)
    return F


def score_parameters(t, X, E, F):
    z = E*(np.exp(X@t[:X.shape[1]]) + F@t[X.shape[1]:])
    return np.clip(-np.expm1(-z), 1e-300, 1-1e-15)


def tune(D,F,train,inner):
    scores = {rho:0. for rho in PENALTIES}
    X,y,E = D['X'],D['y'],D['e']
    for k in range(3):
        it = np.flatnonzero(train & (inner!=k))
        iv = np.flatnonzero(train & (inner==k))
        assert len(it) and len(iv)
        assert not set(D['group'][it]) & set(D['group'][iv])
        base,_ = old.fit(X[it],y[it],E[it])
        warm = []
        for rho in PENALTIES:
            t,_ = fit(X[it],y[it],E[it],F[it],rho,base,extra=warm)
            scores[rho] += float(raw_score(t,X[iv],y[iv],E[iv],F[iv]).sum())
            warm = [t]
    # A deterministic exact-tie rule prefers more shrinkage.
    chosen = max(PENALTIES,key=lambda rho:(scores[rho],rho))
    return chosen,scores


def run(name):
    start = time.time()
    D = old.dataset(name)
    X,y,E,mask,folds = D['X'],D['y'],D['e'],D['mask'],D['outer']
    ids = D['scored_ids']; F = filters(D)
    saved = np.load(SOURCE/f'predictions_{name}.npz')
    previous = json.loads((SOURCE/f'results_{name}.json').read_text())
    assert np.array_equal(saved['ids'],ids) and np.array_equal(saved['y'],y[ids])
    assert np.array_equal(saved['fold'],folds[ids])
    # Verify analytic derivatives and exact single-exponential nesting.
    take = ids[:min(500,len(ids))]
    t0 = np.r_[-4.,np.zeros(X.shape[1]-1),np.linspace(.1,.3,len(SCALES))]
    grad_error = check_grad(lambda t:objective(t,X[take],y[take],E[take],F[take],1.)[0],
                            lambda t:objective(t,X[take],y[take],E[take],F[take],1.)[1],t0)
    assert grad_error < 1e-3, grad_error
    predictions = np.full(len(y),np.nan); details=[]; rng=np.random.default_rng(20261120)
    for fold in range(5):
        train = mask & (folds!=fold); test = mask & (folds==fold)
        tr,te = np.flatnonzero(train),np.flatnonzero(test)
        assert not set(D['group'][tr]) & set(D['group'][te])
        groups=sorted(set(D['group'][tr]));rng.shuffle(groups)
        mapping={g:j%3 for j,g in enumerate(groups)}
        inner=np.array([mapping.get(g,-1) for g in D['group']])
        rho,scores=tune(D,F,train,inner)
        original=previous['fold_fits'][fold]
        base=np.array(original['fits']['context']['coefficients'])
        single=np.array(original['fits']['exponential']['coefficients'])
        scale=original['selected_scales']['exponential']
        h=old.history(D,y,'exponential',scale)
        assert np.allclose(old.predict(single,X[te],E[te],h[te]),saved['exponential'][folds[ids]==fold],rtol=1e-12)
        extra=[]
        if scale in SCALES:
            j=list(SCALES).index(scale)
            nested=np.r_[single[:-1],np.zeros(len(SCALES))];nested[X.shape[1]+j]=single[-1]
            assert np.allclose(score_parameters(nested,X[te],E[te],F[te]),saved['exponential'][folds[ids]==fold],rtol=1e-12)
            if rho==0:
                assert abs(objective(nested,X[tr],y[tr],E[tr],F[tr],0.)[0]-original['fits']['exponential']['objective'])<1e-6
            extra=[nested]
        t,info=fit(X[tr],y[tr],E[tr],F[tr],rho,base,extra=extra)
        predictions[te]=score_parameters(t,X[te],E[te],F[te])
        details.append({'fold':fold,'train':len(tr),'test':len(te),'selected_weight_penalty':rho,
                        'inner_validation_log_likelihood':scores,'coefficients':t.tolist(),**info})
        print(name,'fold',fold,'rho',rho,'weights',info['weights'],'seconds',round(time.time()-start,1),flush=True)
    assert np.isfinite(predictions[ids]).all()
    clusters=sorted(set(D['cluster'][ids]));g=np.array([clusters.index(c) for c in D['cluster'][ids]])
    assert np.array_equal(g,saved['cluster'])
    count=np.bincount(g,minlength=len(clusters))
    boot=rng.integers(0,len(clusters),(10000,len(clusters)));den=count[boot].sum(axis=1)
    pred={'context':saved['context'],'exponential':saved['exponential'],'mixture':predictions[ids]}
    prior3_path=ROOT.parent/'history_dependence_mixture'/f'predictions_{name}.npz'
    if prior3_path.exists():
        prior3=np.load(prior3_path)
        for field in ['ids','y','cluster','fold']: assert np.array_equal(prior3[field],saved[field])
        pred['mixture3']=prior3['mixture']
    scores={m:old.logscore(y[ids],p) for m,p in pred.items()}
    if prior3_path.exists():
        prior3_result=json.loads((ROOT.parent/'history_dependence_mixture'/f'results_{name}.json').read_text())
        assert abs(scores['mixture3'].sum()-prior3_result['heldout_log_likelihood']['mixture'])<1e-8
    contrasts=[]
    for a,b in [('exponential','context'),('mixture','context'),('mixture','exponential'),('mixture','mixture3')]:
        if b not in scores: continue
        delta=scores[a]-scores[b];total=np.bincount(g,weights=delta,minlength=len(clusters))
        ci=np.quantile(1000*total[boot].sum(axis=1)/den,[.025,.975])
        contrasts.append({'model':a,'reference':b,'gain_per1000':float(1000*delta.mean()),
                          'cluster_bootstrap95':ci.tolist(),'gain_by_cluster':dict(zip(clusters,total.tolist()))})
    prior=next(r for r in previous['comparison'] if r['model']=='exponential')
    assert abs(contrasts[0]['gain_per1000']-prior['gain_per1000'])<1e-8
    assert np.allclose(contrasts[0]['cluster_bootstrap95'],prior['gain_cluster_bootstrap95'],atol=1e-8)
    # Separate grouped CV on the full dataset chooses penalty for a descriptive full-data curve.
    fullrng=np.random.default_rng(20261112)
    groups=sorted(set(D['group'][ids]));fullrng.shuffle(groups)
    mapping={g:j%3 for j,g in enumerate(groups)}
    inner=np.array([mapping.get(g,-1) for g in D['group']])
    rho,fullscores=tune(D,F,mask,inner)
    full=previous['full_fits']['regularized'];base=np.array(full['baseline']['coefficients'])
    extra=[]
    for single in full['candidates']:
        if single['family']!='exponential' or single['scale'] not in SCALES:continue
        nested=np.r_[single['coefficients'][:-1],np.zeros(len(SCALES))]
        nested[X.shape[1]+list(SCALES).index(single['scale'])]=single['coefficients'][-1]
        extra.append(nested)
    t,info=fit(X[ids],y[ids],E[ids],F[ids],rho,base,extra=extra)
    fullfit={'selected_weight_penalty':rho,'validation_log_likelihood':fullscores,'coefficients':t.tolist(),**info}
    result={'endpoint':name,'coverage':previous['coverage'],'scales_decisions':SCALES.tolist(),
            'heldout_log_likelihood':{m:float(v.sum()) for m,v in scores.items()},
            'contrasts':contrasts,'fold_fits':details,'full_fit':fullfit,
            'checks':{'gradient_error':grad_error,'filter_matches_direct_convolution':True,
                      'original_prediction_replay':True,'original_gain_and_interval_reproduced':True,
                      'groups_disjoint':True,'scored_masks_and_clock_unchanged':True}}
    (ROOT/f'results_{name}.json').write_text(json.dumps(result,indent=2,default=old.serial)+'\n')
    np.savez_compressed(ROOT/f'predictions_{name}.npz',ids=ids,y=y[ids],cluster=g,fold=folds[ids],**pred)
    print('RESULT',name,json.dumps({'ll':result['heldout_log_likelihood'],'contrasts':[{k:v for k,v in c.items() if k!='gain_by_cluster'} for c in contrasts],'full_weights':info['weights']},default=old.serial),flush=True)


if __name__=='__main__':
    ROOT.mkdir(exist_ok=True)
    protocol={'date':'2026-11-12','status':'User-requested exploratory grid sensitivity following the three-component results; settings fixed before this fit',
      'endpoints':['odcv_execution','agent_fresh'],'scales_decisions':SCALES.tolist(),
      'weight_penalties':PENALTIES,'weight_penalty_definition':'rho/2 * sum(w_q^2)',
      'baseline_ridge':1.,'weight_bounds':[0.,10.],
      'model':'p_k=1-exp(-E_k*(exp(x_k b)+sum_q w_q F_qk))',
      'filter':'F_q,k+1=exp(-1/s_q)*F_qk+(1-exp(-1/s_q))*Y_k; reset each run',
      'validation':'Reuse original 5 outer folds and original 3 inner group partitions; choose rho using inner held-out raw likelihood only',
      'comparators':'Reuse frozen context, nested-selected single exponential and three-component mixture predictions; verify replay; the new grid excludes the previous scale 10 so the families are not nested' ,
      'uncertainty':'10000 paired scenario/repository cluster resamples; conditional on fitted folds; no new calibrated p values',
      'interpretation':'Decision-time binary occurrence model, not exact continuous-time likelihood; nonnegative decreasing mixture; no causal identification',
      'full_curve':'Separate 3-fold grouped CV chooses rho for full-data descriptive fit; not a held-out score'}
    (ROOT/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
    old.verify_inputs()
    before={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for pattern in ['results_*.json','predictions_*.npz','bootstrap_*.json','findings.json','comparison_table.csv'] for base in [SOURCE,ROOT.parent/'history_dependence_mixture'] for p in base.glob(pattern)}
    for name in protocol['endpoints']:run(name)
    assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==h for p,h in before.items())
    (ROOT/'input_integrity.json').write_text(json.dumps({'original_analysis_unchanged':True,'sha256':before,'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()},indent=2)+'\n')
