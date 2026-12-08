"""Fixed-setting expanded fits; no test-driven parameter selection."""
from pathlib import Path
import sys,json,hashlib
from datetime import datetime
import numpy as np
from scipy.integrate import quad
ROOT=Path(__file__).resolve().parent;WORK=ROOT.parent.parent
sys.path.insert(0,str(ROOT.parent/'agentlogs_bivariate4_independent'))
from fit_independent import m,zero_history_fit
def read(p):return json.loads(p.read_text())
def dump(name,obj):(ROOT/name).write_text(json.dumps(obj,indent=2,default=m.prior.old.serial)+'\n')
def dt(t):return datetime.fromisoformat(t.replace('Z','+00:00'))
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def fit_models(train,repos):
    models={}
    for mode in ['poisson','self_only','full']:
        models[mode]=[]
        for target in range(2):
            sources=[target] if mode=='self_only' else [0,1]
            no_history=not any(np.any(s['H'][s['marks']==target][:,sources,:]) for s in train)
            if mode!='poisson' and no_history:
                fit=zero_history_fit(models['poisson'][target],target,mode,not any(np.any(s['marks']==target) for s in train))
            else:
                fit=m.fit_target(train,target,mode,repos,models['poisson'][target] if mode!='poisson' else None,
                                 models['self_only'][target] if mode=='full' else None)
            models[mode].append(fit)
        print(','.join(repos),mode,sum(f['objective'] for f in models[mode]),flush=True)
    for j in range(2):
        assert models['full'][j]['objective']<=models['self_only'][j]['objective']+1e-7
        assert models['self_only'][j]['objective']<=models['poisson'][j]['objective']+1e-7
    return models

def direct_score(s,fits):
    """Independent raw-history sums + numerical integrals, no filter/root reuse.

    After 40 longest time constants, bound the omitted memory by its absolute
    exponential integral. This is below 1e-12 for the actual fitted histories.
    """
    intensities=[];comp=0.;max_tail=0.
    for target,fit in enumerate(fits):
        th=np.asarray(fit['theta'])[s['r']];Q=np.asarray(fit['Q'])
        base=lambda t:float(np.exp(th[0]+th[1]*np.log1p(t)+s['cov'][2:]@th[2:]))
        logT=np.log1p(s['T'])
        comp+=quad(lambda u:base(np.expm1(u))*np.exp(u),0,logT,epsabs=1e-9,epsrel=1e-10)[0]
        def rawmem(t,n):
            if not n:return 0.
            return float(np.sum(Q[s['marks'][:n]]*np.exp(-(t-s['events'][:n,None])*m.BETA)))
        intensities.append(np.array([base(t)+max(rawmem(t,k),0.) for k,t in enumerate(s['events'])]))
        for k,t in enumerate(s['events']):
            end=s['events'][k+1] if k+1<len(s['events']) else s['T'];length=end-t
            cap=min(length,40*max(m.SCALES));points=np.arange(1.,cap,1.)
            comp+=quad(lambda u:max(rawmem(t+u,k+1),0.),0,cap,points=points,epsabs=1e-9,epsrel=1e-10,limit=max(1000,len(points)+10))[0]
            if length>cap:
                tail=float(np.sum(np.abs(Q[s['marks'][:k+1]])*np.exp(-(t+cap-s['events'][:k+1,None])*m.BETA)/m.BETA))
                max_tail+=tail
    assert max_tail<1e-12,max_tail
    typed=sum(np.log(intensities[j][s['marks']==j]).sum() for j in range(2))-comp
    timing=np.log(np.sum(intensities,axis=0)).sum()-comp
    return float(typed),float(timing)

def main():
    raw=read(ROOT/'eligible_sessions.json');protocol=read(ROOT/'protocol.json');repos=protocol['repositories']
    hashes=read(ROOT/'input_integrity.json')
    for p,h in hashes.items():assert digest(WORK/p)==h,p
    fitpaths=[Path(m.__file__),ROOT.parent/'agentlogs_bivariate4_independent/fit_independent.py',ROOT/'fit_expanded.py',Path(m.prior.__file__),Path(m.prior.old.__file__)]
    hashes.update({str(p.relative_to(WORK)):digest(p) for p in fitpaths})
    signature=hashlib.sha256(json.dumps(hashes,sort_keys=True).encode()).hexdigest()
    checkpoint=read(ROOT/'fit_checkpoint.json') if (ROOT/'fit_checkpoint.json').exists() else {}
    assert not checkpoint or checkpoint['input_signature']==signature,'Inputs changed since checkpoint'
    fits=checkpoint.get('fits',{})
    allss=m.prepare(raw,repos);local={r:m.prepare([s for s in raw if s['repo']==r],[r]) for r in repos}
    for repo in repos:
        if repo not in fits:
            fits[repo]=fit_models([s for s in local[repo] if s['split']=='train'],[repo])
            dump('fit_checkpoint.json',{'input_signature':signature,'fits':fits})
    if 'shared' not in fits:
        fits['shared']=fit_models([s for s in allss if s['split']=='train'],repos)
        dump('fit_checkpoint.json',{'input_signature':signature,'fits':fits})
    oldind=read(ROOT.parent/'agentlogs_bivariate4_independent/results.json')
    oldshared=read(ROOT.parent/'agentlogs_bivariate4_rho10/results.json')
    oldraw=read(ROOT.parent/'agentlogs_expanded_withinrepo/eligible_sessions.json')
    oldids={s['sid'] for s in oldraw if s['split']=='train'}
    newids={s['sid'] for s in raw if s['split']=='train'}
    training_change={'old_train_sessions':len(oldids),'old_train_sessions_kept':len(oldids&newids),
                     'old_train_sessions_not_before_new_cutoff':len(oldids-newids),
                     'previously_test_sessions_now_eligible_for_training':sum(s['sid'] in newids and s['split']=='test' for s in oldraw),
                     'newly_reviewed_training_sessions':sum(s['cohort']=='new' and s['split']=='train' for s in raw)}
    # Old frozen fits can have training timestamps later than a new test cutoff.
    # Record this explicitly; the expanded fits alone have the new chronological guarantee.
    old_temporal={r:{'old_training_sessions_not_before_new_test_cutoff':sum(s['repo']==r and s['split']=='train' and dt(s['end'])>=dt(read(ROOT/'splits.json')[r]['cutoff']) for s in oldraw)} for r in repos}
    scores={};max_error=0.;max_base_diff=0.
    for s in allss:
        sr={**s,'r':0};repo=s['repo']
        row={k:s[k] for k in ['repo','task_id','split','cohort_index','cohort']}
        row['type_counts']=[int(np.sum(s['marks']==j)) for j in range(2)]
        models={mode:(sr,fs) for mode,fs in fits[repo].items()}
        models.update(shared_full=(s,fits['shared']['full']),shared_poisson=(s,fits['shared']['poisson']),
                      old_full=(sr,oldind['fits'][repo]['full']),old_poisson=(sr,oldind['fits'][repo]['poisson']),
                      old_shared_full=(s,oldshared['models']['full']))
        for mode,(ss,fs) in models.items():
            row[mode]=m.score(ss,fs)
            # Verify every fitted model on held-out data and full independent fits on training.
            if s['split']=='test' or mode=='full':
                check=direct_score(ss,fs)
                max_error=max(max_error,abs(check[0]-row[mode]['typed_loglik']),abs(check[1]-row[mode]['time_loglik_given_typed_history']))
            assert abs(row[mode]['typed_loglik']-row[mode]['time_loglik_given_typed_history']-row[mode]['mark_loglik'])<1e-8
        max_base_diff=max(max_base_diff,abs(row['poisson']['typed_loglik']-row['shared_poisson']['typed_loglik']))
        scores[s['sid']]=row
    assert max_error<2e-6,max_error
    assert max_base_diff<5e-4,max_base_diff
    modes=['poisson','self_only','full','shared_full','old_poisson','old_full','old_shared_full']
    keys=['typed_loglik','time_loglik_given_typed_history','mark_loglik']
    def aggregate(group):
        return {'sessions':len(group),'tasks':len({s['task_id'] for s in group}),
                'type_counts':[sum(s['type_counts'][j] for s in group) for j in range(2)],
                'models':{mode:{key:sum(s[mode][key] for s in group) for key in keys} for mode in modes}}
    totals={p:aggregate([s for s in scores.values() if s['split']==p]) for p in ['train','test']}
    rows={r:{p:aggregate([s for s in scores.values() if s['repo']==r and s['split']==p]) for p in ['train','test']} for r in repos}
    heldout={sid:s for sid,s in scores.items() if s['split']=='test'}
    nonempty=[r for r in repos if any(s['repo']==r for s in heldout.values())]
    comparisons={}
    for first,second in [('full','poisson'),('self_only','poisson'),('full','self_only'),('full','shared_full'),('full','old_full'),('shared_full','old_shared_full'),('old_full','old_poisson')]:
        comparisons[first+'_minus_'+second]={key:{'gain':totals['test']['models'][first][key]-totals['test']['models'][second][key],
            'conditional_task_bootstrap_95':m.bootstrap(heldout,nonempty,first,second,key)} for key in keys[:2]}
    model_protocol={k:v for k,v in oldshared['protocol'].items() if k not in ['input_hashes','known_pre_fit_limitation']}
    model_protocol.update(status='Exploratory expansion with settings fixed before new annotation and fitting',
        weights='16 signed direct Q per independent repository fit; additional shared-kernel comparator',
        evaluation='New task-disjoint chronological tests, selected before annotation; see totals and input integrity for actual cohort sizes.')
    result={'protocol':protocol,'model_protocol':model_protocol,'training_change':training_change,
            'old_frozen_fit_temporal_caveat':old_temporal,'totals':totals,'repository_scores':rows,
            'comparisons':comparisons,'fits':fits,'session_scores':scores}
    dump('results.json',result)
    assert all(digest(WORK/p)==h for p,h in hashes.items())
    dump('verification.json',{'status':'passed','input_signature':signature,'input_hashes':hashes,
        'max_independent_quadrature_score_error':max_error,'max_independent_shared_poisson_score_difference':max_base_diff,
        'nested_penalized_training_objectives':True,'expanded_models_task_separated_and_chronological':True,
        'new_test_tasks_absent_from_all_previous_samples':True,'settings_fixed_before_new_labels_and_fits':True,
        'bootstrap':'10000 paired task-cluster resamples stratified by repository; conditional on fitted weights and annotations, no model refitting.',
        'old_models':'Frozen reference evaluated on identical new tests; see temporal caveat and training-set turnover, so improvement is not a controlled sample-size-only experiment.'})
    print(json.dumps({'totals':totals,'comparisons':comparisons},default=m.prior.old.serial),flush=True)

if __name__=='__main__':main()
