"""Five independent two-type Hawkes fits on the unchanged task split."""
from pathlib import Path
import sys, json, hashlib
from datetime import datetime
import numpy as np

ROOT = Path(__file__).resolve().parent
SHARED = ROOT.parent / 'agentlogs_bivariate4_rho10'
sys.path.insert(0, str(SHARED))
import fit_bivariate as m
SOURCE = m.SOURCE


def dump(name, obj):
    (ROOT/name).write_text(json.dumps(obj, indent=2, default=m.prior.old.serial)+'\n')


def zero_history_fit(baseline, target, mode, zero_target):
    # With no eligible source history at target events, there is no event-term
    # reward. Nonnegative integrated memory plus ridge is minimized at Q=0.
    fit = dict(baseline)
    fit.update(sources=[target] if mode=='self_only' else [0,1],
               Q=np.zeros((2,m.N_FILTERS)),
               zero_target_training_events=zero_target,
               no_source_history_at_target_events=True,
               memory_check='Exact minimizer Q=0: no eligible source history at target events, nonnegative memory integral, strictly positive ridge',
               finite_difference_scope='Baseline only; central differences are invalid at the memory clipping kink',
               weight_bound_active=False)
    return fit


def main():
    raw=json.loads((SOURCE/'eligible_sessions.json').read_text())
    shared=json.loads((SHARED/'results.json').read_text())
    splits=json.loads((SOURCE/'splits.json').read_text())
    repos=shared['protocol']['repositories']
    paths=[SOURCE/'eligible_sessions.json',SOURCE/'splits.json',SOURCE/'labels_frozen.json',
           SHARED/'results.json',SHARED/'fit_bivariate.py',ROOT/'fit_independent.py']
    hashes={str(p.relative_to(ROOT.parent.parent)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    for path,h in json.loads((SOURCE/'input_integrity.json').read_text()).items():
        assert hashlib.sha256((ROOT.parent.parent/path).read_bytes()).hexdigest()==h,path
    protocol={**shared['protocol'],
              'status':'Exploratory user-requested five independent fits; prior held-out results already inspected',
              'weights':'Separate 2x2x4 signed direct Q for every repository; no learned parameters shared',
              'penalty_note':'rho=10 applied separately per repository to its summed training log-likelihood; each repository has less data supporting its penalty than the shared fit',
              'comparators':['Repository-specific two-type Poisson','Repository-specific self-history-only Hawkes','Previous shared-kernel full Hawkes'],
              'zero_history_rule':'If no eligible source history precedes any target training event (including zero target events), Q=0 is the exact penalized optimum; retain the baseline estimate',
              'input_hashes':hashes}
    dump('protocol.json',protocol)
    fits={};scores={};rows=[];max_error=0.;max_base_diff=0.
    for repo in repos:
        ss=m.prepare([s for s in raw if s['repo']==repo],[repo])
        train=[s for s in ss if s['split']=='train'];test=[s for s in ss if s['split']=='test']
        assert not ({s['task_id'] for s in train}&{s['task_id'] for s in test})
        parse=lambda t:datetime.fromisoformat(t.replace('Z','+00:00'))
        assert max(parse(s['end']) for s in train)<parse(splits[repo]['cutoff'])
        assert min(parse(s['start']) for s in test)>=parse(splits[repo]['cutoff'])
        counts=[sum(np.sum(s['marks']==j) for s in train) for j in range(2)]
        models={}
        for mode in ['poisson','self_only','full']:
            models[mode]=[]
            for target in range(2):
                sources=[target] if mode=='self_only' else [0,1]
                no_history=not any(np.any(s['H'][s['marks']==target][:,sources,:]) for s in train)
                if mode!='poisson' and no_history:
                    fit=zero_history_fit(models['poisson'][target],target,mode,bool(counts[target]==0))
                else:
                    fit=m.fit_target(train,target,mode,[repo],
                        models['poisson'][target] if mode!='poisson' else None,
                        models['self_only'][target] if mode=='full' else None)
                models[mode].append(fit)
            print(repo,mode,'objective',sum(f['objective'] for f in models[mode]),flush=True)
        for j in range(2):
            assert models['full'][j]['objective']<=models['self_only'][j]['objective']+1e-7
            assert models['self_only'][j]['objective']<=models['poisson'][j]['objective']+1e-7
        fits[repo]=models
        for s in ss:
            row={k:s[k] for k in ['repo','task_id','split','cohort_index']}
            row['type_counts']=[int(np.sum(s['marks']==j)) for j in range(2)]
            for mode,mods in models.items():
                row[mode]=m.score(s,mods)
                direct=m.independent_score(s,mods)
                max_error=max(max_error,abs(direct[0]-row[mode]['typed_loglik']),
                              abs(direct[1]-row[mode]['time_loglik_given_typed_history']))
                assert abs(row[mode]['typed_loglik']-row[mode]['time_loglik_given_typed_history']-row[mode]['mark_loglik'])<1e-9
            row['shared_full']=shared['session_scores'][s['sid']]['full']
            for key in ['typed_loglik','time_loglik_given_typed_history']:
                max_base_diff=max(max_base_diff,abs(row['poisson'][key]-shared['session_scores'][s['sid']]['poisson'][key]))
            scores[s['sid']]=row
        entry={'repo':repo,'train_sessions':len(train),'test_sessions':len(test),'train_type_counts':counts,
               'test_type_counts':[sum(np.sum(s['marks']==j) for s in test) for j in range(2)]}
        for partition in ['train','test']:
            group=[s for s in scores.values() if s['repo']==repo and s['split']==partition]
            entry[partition]={mode:{key:sum(s[mode][key] for s in group) for key in
                                   ['typed_loglik','time_loglik_given_typed_history','mark_loglik']}
                              for mode in ['poisson','self_only','full','shared_full']}
        rows.append(entry)
        dump('progress.json',{'repositories':rows,'fits':fits})
    assert max_error<2e-6,max_error
    assert max_base_diff<2e-4,max_base_diff
    assert set(scores)==set(shared['session_scores'])
    totals={}
    for partition in ['train','test']:
        group=[s for s in scores.values() if s['split']==partition]
        totals[partition]={'sessions':len(group),'tasks':len({s['task_id'] for s in group}),
            'type_counts':np.sum([s['type_counts'] for s in group],axis=0),
            'models':{mode:{key:sum(s[mode][key] for s in group) for key in
                           ['typed_loglik','time_loglik_given_typed_history','mark_loglik']}
                      for mode in ['poisson','self_only','full','shared_full']}}
    heldout={sid:s for sid,s in scores.items() if s['split']=='test'}
    comparisons={}
    for first,second in [('full','poisson'),('self_only','poisson'),('full','self_only'),('full','shared_full')]:
        comparisons[first+'_minus_'+second]={}
        for key in ['typed_loglik','time_loglik_given_typed_history']:
            comparisons[first+'_minus_'+second][key]={
                'gain':totals['test']['models'][first][key]-totals['test']['models'][second][key],
                'conditional_task_bootstrap_95':m.bootstrap(heldout,repos,first,second,key)}
    result={'protocol':protocol,'totals':totals,'comparisons':comparisons,'repository_scores':rows,
            'fits':fits,'session_scores':scores,
            'interpretation':'All independent model parameters use only training tasks from the same repository. Same test sessions, known typed past, reset per session. No tuning on test. Exploratory repeat use of held-out set. Sparse type counts and zero-event baseline remain limitations.'}
    dump('results.json',result)
    assert all(hashlib.sha256((ROOT.parent.parent/p).read_bytes()).hexdigest()==h for p,h in hashes.items())
    dump('verification.json',{'status':'passed','max_independent_likelihood_error':max_error,
        'max_baseline_score_difference_from_shared_fit':max_base_diff,
        'fit_checks':'All estimated targets pass analytic/finite-difference gradient and projected-gradient checks; zero-target memory rows use exact global optimum Q=0',
        'nested_training_objectives':True,'same_cohort_split_and_types':True,'chronological_task_separation':True,
        'input_hashes_unchanged':True,'no_cross_repository_parameter_estimation':True})
    print(json.dumps({'totals':totals,'comparisons':comparisons},default=m.prior.old.serial),flush=True)


if __name__=='__main__':
    main()
