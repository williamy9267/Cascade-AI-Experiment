"""Exploratory fixed-rho sweep, without selecting rho on held-out scores."""
from pathlib import Path
import sys,json,hashlib
import numpy as np
from scipy.optimize._numdiff import approx_derivative

ROOT=Path(__file__).resolve().parent
SOURCE=ROOT.parent/'agentlogs_continuous3_Q'
sys.path.insert(0,str(SOURCE))
import fit_Q as m
from verify_Q import independent_score

RHOS=[10.,30.,100.,300.]
def dump(name,obj):
    (ROOT/name).write_text(json.dumps(obj,indent=2,default=m.old.serial)+'\n')

def main():
    original=json.loads((SOURCE/'results.json').read_text())
    hashes=json.loads((SOURCE/'input_integrity.json').read_text())
    for folder in [SOURCE,ROOT.parent/'agentlogs_continuous4_Q',ROOT.parent/'agentlogs_reduced_Q']:
        for p in folder.iterdir():
            if p.is_file():hashes[str(p.relative_to(ROOT.parent.parent))]=hashlib.sha256(p.read_bytes()).hexdigest()
    dump('input_integrity.json',hashes)
    dump('protocol.json',{
        'status':'Exploratory user-requested stronger penalties after inspecting previous held-out results.',
        'scales_minutes':m.SCALES,'fixed_rhos':RHOS,
        'intensity':'exp(c theta)+max(sum Q_q Z_q(t-),0)',
        'penalty':'0.5*||theta_nonintercept||^2 + 0.5*rho*||Q||^2',
        'selection':'Each rho is fixed across all outer folds; no inner selection and no winner chosen using held-out scores.',
        'comparison':'Previous nested-CV model chooses rho separately within each outer training set; its row is not a fixed-rho fit.',
        'unchanged':'Same 47 sessions, 9 repositories, 31 events, minute time unit, baseline, bounds and five outer repository folds.',
        'uncertainty':'10,000 paired repository resamples conditional on fitted folds; excludes adaptive selection and refitting uncertainty.'})
    ss=m.prepare(json.loads((m.PREVIOUS/'eligible_sessions.json').read_text()))
    fm=original['repository_fold_map'];baselines={f['fold']:f['baseline'] for f in original['fits']}
    groups=sorted({s['repo'] for s in ss});rng=np.random.default_rng(m.old.SEED)
    draws=rng.integers(0,len(groups),size=(10000,len(groups)))
    results=[];checks=[]
    bounds=np.array([[-20,5]]+[[-4,4]]*3+[[-m.BOUND*b,m.BOUND*b] for b in m.BETA])
    def check(name,train,mod):
        c=m.cache(train);v=np.array(mod['coef'])
        fun=lambda x:m.objective(x,c,mod['rho'],mod['baseline_ridge'],True)
        val,g=fun(v);num=approx_derivative(lambda x:fun(x)[0],v,method='3-point').ravel()
        ge=float(np.max(np.abs(g-num)))
        pg=float(np.max(np.abs(v-np.clip(v-g,bounds[:,0],bounds[:,1]))))
        assert ge<2e-4,(name,ge)
        assert pg<1e-3,(name,pg)
        checks.append({'fit':name,'gradient_error':ge,'projected_gradient_residual':pg})
    max_replay=0.
    for rho in RHOS:
        scores={};fits=[]
        for fold in range(5):
            train=[s for s in ss if fm[s['repo']]!=fold];test=[s for s in ss if fm[s['repo']]==fold]
            if not test:continue
            mod=m.fit(train,rho,1.,seed=1000+fold)
            check(f'rho{rho}/fold{fold}',train,mod)
            for s in test:
                b=m.score(s,baselines[fold]);h=m.score(s,mod)
                assert abs(b-original['session_scores'][s['sid']]['baseline_loglik'])<1e-9
                max_replay=max(max_replay,abs(h-independent_score(s,mod)))
                scores[s['sid']]={'repo':s['repo'],'fold':fold,'baseline_loglik':b,'signed_loglik':h,'gain':h-b}
            fits.append({'fold':fold,'model':mod})
        assert set(scores)==set(original['session_scores'])
        gains=np.array([sum(s['gain'] for s in scores.values() if s['repo']==g) for g in groups])
        ci=np.quantile(gains[draws].sum(axis=1),[.025,.975])
        full=m.fit(ss,rho,1.,seed=30000)
        check(f'rho{rho}/full',ss,full)
        full_ll=sum(m.score(s,full) for s in ss)
        max_replay=max(max_replay,abs(full_ll-sum(independent_score(s,full) for s in ss)))
        row={'rho':rho,'heldout':{'baseline_loglik':sum(s['baseline_loglik'] for s in scores.values()),
             'signed_loglik':sum(s['signed_loglik'] for s in scores.values()),'gain':float(gains.sum()),
             'conditional_repository_bootstrap_95':ci},'session_scores':scores,'fits':fits,
             'full_fit':full,'full_loglik':full_ll,'full_Q_norm':float(np.linalg.norm(full['coef'][4:]))}
        results.append(row)
        dump('progress.json',results)
        print(json.dumps({'rho':rho,'heldout':row['heldout'],'full_loglik':full_ll,'Q':full['coef'][4:]},default=m.old.serial),flush=True)
    assert max_replay<2e-7,max_replay
    for p,h in hashes.items():assert hashlib.sha256((ROOT.parent.parent/p).read_bytes()).hexdigest()==h,p
    dump('results.json',{'scales_minutes':m.SCALES,'previous_nested_heldout':original['heldout'],
                         'repository_fold_map':fm,'fixed_rho_results':results})
    dump('verification.json',{'status':'passed','max_independent_likelihood_error':max_replay,
        'fits':checks,'unchanged_files':len(hashes),'same_cohort_folds_baseline':True,
        'local_stationarity_only':True})

if __name__=='__main__':main()
