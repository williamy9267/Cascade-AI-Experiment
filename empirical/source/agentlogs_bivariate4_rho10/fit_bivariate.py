"""Exploratory two-type Hawkes fit on the frozen expanded task split.

Shared signed 2x2x4 Q, repository/type-specific four-coefficient baseline.
No test-data tuning. Exact exponential integration after total-memory clipping.
"""
from pathlib import Path
import hashlib
import json
import sys
import numpy as np
from scipy.optimize import minimize
from scipy.optimize._numdiff import approx_derivative
from scipy.integrate import quad

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT.parent / 'agentlogs_expanded_withinrepo'
sys.path.insert(0, str(ROOT.parent / 'agentlogs_continuous3_Q'))
import fit_Q as prior

SCALES = np.array([.8, 1.6, 2.4, 3.2])
N_FILTERS = len(SCALES)
BETA = 1 / SCALES
TYPES = ['action', 'state']
RHO = 10.
RIDGE = 1.


def dump(name, obj):
    (ROOT / name).write_text(json.dumps(obj, indent=2, default=prior.old.serial) + '\n')


def prepare(raw, repos):
    out = []
    for row in raw:
        s = dict(row)
        s['r'] = repos.index(s['repo'])
        s['events'] = np.array(s['events'], dtype=float)
        marks = []
        for e in s['event_provenance']:
            types = set(e['types'])
            assert len(types) == 1, 'Common jumps require a different observation model'
            marks.append(TYPES.index(next(iter(types))))
        s['marks'] = np.array(marks, dtype=int)
        assert len(marks) == len(s['events'])
        s['X'] = prior.old.features(s['events'], s['model'] or '')
        s['cov'] = prior.old.features([0], s['model'] or '')[0]
        z = np.zeros((2, N_FILTERS)); previous = 0.
        H = []; intervals = []
        for k, (t, mark) in enumerate(zip(s['events'], marks)):
            z = z * np.exp(-BETA * (t - previous))
            H.append(z.copy())
            z[mark] += 1.
            stop = s['events'][k + 1] if k + 1 < len(marks) else s['T']
            intervals.append((z.copy(), stop - t))
            previous = t
        s['H'] = np.array(H).reshape((-1, 2, N_FILTERS))
        s['intervals'] = intervals
        out.append(s)
    return out


def memory_integral(Q, intervals):
    total = 0.; grad = np.zeros((2, N_FILTERS))
    for basis, length in intervals:
        coeff = (Q * basis).sum(axis=0)
        if np.all(coeff <= 0):
            continue
        cuts = [0., *prior.roots_exp(coeff, BETA, length), length]
        for left, right in zip(cuts, cuts[1:]):
            if np.dot(coeff, np.exp(-BETA * (left + right) / 2)) > 0:
                J = basis * np.exp(-BETA * left) * (-np.expm1(-BETA * (right-left))) / BETA
                total += np.sum(Q * J)
                grad += J
    return float(total), grad


def cache(ss, target, nrepo):
    groups = []
    for r in range(nrepo):
        group = [s for s in ss if s['r'] == r]
        groups.append({
            'X': np.concatenate([s['X'][s['marks'] == target] for s in group]),
            'H': np.concatenate([s['H'][s['marks'] == target] for s in group]),
            'T': np.array([s['T'] for s in group]),
            'C': np.array([s['cov'] for s in group]),
        })
    return groups, [v for s in ss for v in s['intervals']]


def unpack(v, nrepo, sources):
    theta = v[:4*nrepo].reshape(nrepo, 4)
    Q = np.zeros((2, N_FILTERS))
    Q[sources] = v[4*nrepo:].reshape(len(sources), N_FILTERS)
    return theta, Q


def objective(v, c, nrepo, sources, penalized=True):
    theta, Q = unpack(v, nrepo, sources)
    gt = np.zeros_like(theta); gq = np.zeros_like(Q); value = 0.
    for r, g in enumerate(c[0]):
        base = np.exp(g['X'] @ theta[r])
        raw = np.einsum('nsq,sq->n', g['H'], Q)
        lam = base + np.maximum(raw, 0.)
        integ, deriv = prior.old.baseline_integrals(theta[r], g['T'], g['C'])
        value += integ.sum() - np.log(lam).sum()
        gt[r] += deriv.sum(axis=0) - g['X'].T @ (base / lam)
        gq -= np.einsum('nsq,n->sq', g['H'], (raw > 0) / lam)
    if sources:
        integ, deriv = memory_integral(Q, c[1])
        value += integ; gq += deriv
    if penalized:
        value += .5 * RIDGE * np.sum(theta[:, 1:]**2) + .5 * RHO * np.sum(Q**2)
        gt[:, 1:] += RIDGE * theta[:, 1:]; gq += RHO * Q
    return float(value), np.r_[gt.ravel(), gq[sources].ravel()]


def fit_target(ss, target, mode, repos, baseline=None, self_fit=None):
    nrepo = len(repos)
    sources = [] if mode == 'poisson' else ([target] if mode == 'self_only' else [0, 1])
    c = cache(ss, target, nrepo)
    bounds = [(-20., 5.), (-4., 4.), (-4., 4.), (-4., 4.)] * nrepo
    bounds += [(-10*b, 10*b) for _ in sources for b in BETA]
    if baseline is None:
        theta = np.zeros((nrepo, 4))
        for r, g in enumerate(c[0]):
            theta[r, 0] = np.log((len(g['X']) + .5) / (g['T'].sum() + 1.))
    else:
        theta = np.array(baseline['theta'])
    starts = [np.r_[theta.ravel(), np.zeros(N_FILTERS*len(sources))]]
    if sources:
        starts.append(np.r_[theta.ravel(), np.full(N_FILTERS*len(sources), .05)])
        rng = np.random.default_rng(20261113 + 31*target + len(sources))
        for scale in [.03, .1, .3, 1.]:
            q = rng.normal(0., scale, (len(sources), N_FILTERS))
            q += max(0., .1-q.sum())/q.size
            starts.append(np.r_[theta.ravel(), q.ravel()])
        if self_fit:
            starts.append(np.r_[np.array(self_fit['theta']).ravel(), np.array(self_fit['Q'])[sources].ravel()])
    candidates = []
    fun = lambda v: objective(v, c, nrepo, sources)
    for k, start in enumerate(starts):
        res = minimize(fun, start, jac=True, method='L-BFGS-B', bounds=bounds,
                       options={'maxiter':2000, 'ftol':1e-13, 'gtol':1e-8, 'maxls':60})
        candidates.append({'v':res.x, 'loss':float(res.fun), 'success':bool(res.success),
                           'message':str(res.message), 'start':k})
    # Explicit nested candidates preserve inclusion even at the clipping kink.
    for label, start in [('nested_poisson', starts[0])]+([('nested_self', starts[-1])] if self_fit else []):
        candidates.append({'v':start, 'loss':fun(start)[0], 'success':True, 'message':label})
    best = min(candidates, key=lambda x:x['loss'])
    v = best['v']; th, Q = unpack(v, nrepo, sources)
    val, grad = fun(v)
    bounds_array = np.array(bounds)
    projected = float(np.max(np.abs(v-np.clip(v-grad, bounds_array[:,0], bounds_array[:,1]))))
    numerical = approx_derivative(lambda x:fun(x)[0], v, method='3-point').ravel()
    error = float(np.max(np.abs(grad-numerical)))
    assert projected < 2e-3, (mode, target, projected)
    assert error < 3e-4, (mode, target, error)
    assert best['success'], best
    return {'theta':th, 'Q':Q, 'objective':val, 'target':TYPES[target], 'sources':sources,
            'optimizer_success':best['success'], 'projected_gradient':projected,
            'finite_difference_error':error,
            'baseline_bound_active':np.argwhere(np.isclose(th, np.array([-20.,-4.,-4.,-4.]),atol=1e-5) | np.isclose(th,np.array([5.,4.,4.,4.]),atol=1e-5)),
            'weight_bound_active':bool(np.any(np.abs(Q)>10*BETA-1e-5)),
            'candidates':[{k:v for k,v in c.items() if k!='v'} for c in candidates]}


def score(s, fits):
    intensities = []; integrated = []; typed = []
    for target, fit in enumerate(fits):
        theta = np.array(fit['theta'])[s['r']]; Q = np.array(fit['Q'])
        base = np.exp(s['X'] @ theta)
        raw = np.einsum('nsq,sq->n', s['H'], Q)
        lam = base + np.maximum(raw, 0.)
        integ = prior.old.baseline_integrals(theta, np.array([s['T']]), s['cov'][None,:])[0][0]
        integ += memory_integral(Q, s['intervals'])[0]
        intensities.append(lam); integrated.append(float(integ))
        typed.append(float(np.log(lam[s['marks']==target]).sum()-integ))
    time_score = float(np.log(np.sum(intensities, axis=0)).sum()-sum(integrated))
    return {'typed_loglik':sum(typed), 'per_type_loglik':typed,
            'time_loglik_given_typed_history':time_score,
            'mark_loglik':sum(typed)-time_score}


def independent_score(s, fits):
    # Direct summation over raw prior event times, not recursive filters.
    intensities = []; integrated = []
    for target, fit in enumerate(fits):
        th = np.array(fit['theta'])[s['r']]; Q = np.array(fit['Q'])
        base = lambda t: np.exp(th[0]+th[1]*np.log1p(t)+s['cov'][2:]@th[2:])
        def intensity(t, n):
            raw = sum(np.dot(Q[mark], np.exp(-BETA*(t-ti))) for ti,mark in zip(s['events'][:n], s['marks'][:n]))
            return base(t)+max(float(raw),0.)
        intensities.append(np.array([intensity(t,k) for k,t in enumerate(s['events'])]))
        bounds = [0., *s['events'], s['T']]
        integ = 0.
        for k,(left,right) in enumerate(zip(bounds,bounds[1:])):
            pts = np.linspace(left,right,max(2,int(np.ceil((right-left)/.05))+1))[1:-1]
            integ += quad(lambda t:intensity(t,k),left,right,points=pts,
                          epsabs=1e-9,epsrel=1e-10,limit=max(2000,len(pts)+10))[0]
        integrated.append(integ)
    typed = sum(np.log(intensities[j][s['marks']==j]).sum() for j in range(2))-sum(integrated)
    timing = np.log(np.sum(intensities,axis=0)).sum()-sum(integrated)
    return float(typed),float(timing)


def bootstrap(scores, repos, first, second, key):
    rng = np.random.default_rng(20261113); draws = np.zeros(10000)
    for repo in repos:
        group = [s for s in scores.values() if s['repo']==repo]
        tasks = sorted({s['task_id'] for s in group})
        gains = np.array([sum(s[first][key]-s[second][key] for s in group if s['task_id']==t) for t in tasks])
        draws += gains[rng.integers(0,len(gains),size=(10000,len(gains)))].sum(axis=1)
    return np.quantile(draws,[.025,.975])


def main():
    raw = json.loads((SOURCE/'eligible_sessions.json').read_text())
    repos = json.loads((SOURCE/'protocol.json').read_text())['repositories']
    hashes = {str(p.relative_to(ROOT.parent.parent)):hashlib.sha256(p.read_bytes()).hexdigest()
              for p in [SOURCE/'eligible_sessions.json',SOURCE/'splits.json',SOURCE/'results.json',SOURCE/'labels_frozen.json',ROOT.parent/'agentlogs_bivariate3'/'results.json',ROOT.parent/'agentlogs_bivariate3'/'fit_bivariate.py']}
    for path,h in json.loads((SOURCE/'input_integrity.json').read_text()).items():
        assert hashlib.sha256((ROOT.parent.parent/path).read_bytes()).hexdigest()==h
    dump('protocol.json',{
        'status':'Exploratory user-requested four-scale extension; previous held-out results already inspected',
        'rho_choice':'User requested smaller rho; rho=10 fixed before this run, a tenfold reduction from 100',
        'scale_convention':'User values interpreted as timescales in minutes, preserving the preceding experiment convention; beta=1/scale',
        'repositories':repos,'type_order':TYPES,'scales_minutes':SCALES,'beta_per_minute':BETA,
        'model':'lambda_i=exp(X theta_repo_i)+max(sum_jq Q_i_j_q Z_j_q,0)',
        'Z':'2x4 unit-jump predictable states, reset to zero at session start',
        'weights':'16 signed direct Q shared across repositories, rows target and columns source',
        'baseline':'Separate four-coefficient elapsed-age/model baseline for each repository and target type, same covariates and bounds as prior fit',
        'penalty':{'rho':RHO,'formula':'rho/2 sum Q^2','baseline_nonintercept_ridge':RIDGE},
        'bounds':{'baseline':[[-20,5],[-4,4],[-4,4],[-4,4]],'Q_per_source':[[-10*b,10*b] for b in BETA]},
        'comparators':['Matched two-type history-independent Poisson','Same model with cross-type coefficients fixed at zero'],
        'evaluation':'Unchanged 62 train/31 test sessions, chronological whole tasks within each repository. No refit or hyperparameter selection on test data.',
        'likelihood':'Typed point-process joint score; also event-time score using summed intensity conditional on observed typed past. The latter is not the marginal likelihood obtained by integrating out marks.',
        'optimization':'Multiple-start L-BFGS-B with exact root-split memory integration; no global-optimum claim',
        'stability':'Finite-window bounded-parameter fit; no stationarity claim',
        'bootstrap':'10000 paired task-cluster resamples stratified within repository, conditional on fitted models/labels',
        'known_pre_fit_limitation':'Elasticsearch has zero action training events and two action test events; unpenalized type-specific intercept may hit lower bound -20',
        'input_hashes':hashes})
    ss = prepare(raw,repos); train=[s for s in ss if s['split']=='train']; test=[s for s in ss if s['split']=='test']
    assert not ({s['task_id'] for s in train}&{s['task_id'] for s in test})
    models={}
    for mode in ['poisson','self_only','full']:
        models[mode]=[]
        for target in range(2):
            fit = fit_target(train,target,mode,repos,
                             models.get('poisson',[None,None])[target] if mode!='poisson' else None,
                             models.get('self_only',[None,None])[target] if mode=='full' else None)
            models[mode].append(fit)
            print(mode,TYPES[target],'objective',fit['objective'],'Q',fit['Q'].tolist(),flush=True)
        dump('progress.json',models)
    # Exact training objectives must nest under the fixed coefficient penalty.
    for j in range(2):
        assert models['full'][j]['objective']<=models['self_only'][j]['objective']+1e-7
        assert models['self_only'][j]['objective']<=models['poisson'][j]['objective']+1e-7
    scores={};max_error=0.
    for s in ss:
        row={k:s[k] for k in ['repo','task_id','split','cohort_index']}
        row['type_counts']=[int(np.sum(s['marks']==j)) for j in range(2)]
        for mode,fits in models.items():
            row[mode]=score(s,fits)
            direct=independent_score(s,fits)
            max_error=max(max_error,abs(direct[0]-row[mode]['typed_loglik']),abs(direct[1]-row[mode]['time_loglik_given_typed_history']))
            assert abs(row[mode]['typed_loglik']-row[mode]['time_loglik_given_typed_history']-row[mode]['mark_loglik'])<1e-9
        scores[s['sid']]=row
    assert max_error<2e-6,max_error
    heldout={sid:s for sid,s in scores.items() if s['split']=='test'}
    totals={}
    for partition in ['train','test']:
        group=[s for s in scores.values() if s['split']==partition]
        totals[partition]={'sessions':len(group),'tasks':len({s['task_id'] for s in group}),
                           'type_counts':np.sum([s['type_counts'] for s in group],axis=0),
                           'models':{mode:{key:sum(s[mode][key] for s in group) for key in ['typed_loglik','time_loglik_given_typed_history','mark_loglik']} for mode in models}}
    comparisons={}
    for first,second in [('full','poisson'),('self_only','poisson'),('full','self_only')]:
        comparisons[first+'_minus_'+second]={}
        for key in ['typed_loglik','time_loglik_given_typed_history']:
            comparisons[first+'_minus_'+second][key]={
                'gain':totals['test']['models'][first][key]-totals['test']['models'][second][key],
                'conditional_task_bootstrap_95':bootstrap(heldout,repos,first,second,key)}
    byrepo=[]
    for repo in repos:
        group=[s for s in heldout.values() if s['repo']==repo]
        byrepo.append({'repo':repo,'sessions':len(group),'type_counts':np.sum([s['type_counts'] for s in group],axis=0),
                       'models':{mode:{key:sum(s[mode][key] for s in group) for key in ['typed_loglik','time_loglik_given_typed_history']} for mode in models}})
    previous=json.loads((SOURCE/'results.json').read_text())
    # Keep the older timing score as context, not a clean dimensionality ablation.
    oldscore=previous['heldout']['hawkes_loglik']
    result={'protocol':json.loads((ROOT/'protocol.json').read_text()),'totals':totals,'comparisons':comparisons,
            'models':models,'repository_test_scores':byrepo,'session_scores':scores,
            'previous_aggregate_timing_loglik':oldscore,
            'previous_comparison_note':'Same test sessions and event times, but previous model has repository-specific kernels and no typed past; difference mixes history information and pooling changes.',
            'limitations':'Sparse type counts; zero-training-action repository; selected assistant-labeled retrospective cohort; exploratory reuse of test set; conditional bootstrap omits fitting, annotation and selection uncertainty.'}
    dump('results.json',result)
    assert all(hashlib.sha256((ROOT.parent.parent/p).read_bytes()).hexdigest()==h for p,h in hashes.items())
    dump('verification.json',{'status':'passed','max_independent_likelihood_error':max_error,
                             'finite_difference_and_projected_gradient_checks':'passed for all six target fits',
                             'nested_training_objectives':True,'same_task_split':True,'input_hashes_unchanged':True,
                             'typed_score_equals_timing_plus_mark_score':True})
    print(json.dumps({'totals':totals,'comparisons':comparisons,'old_timing':oldscore},default=prior.old.serial),flush=True)


if __name__=='__main__':
    main()
