"""Frozen within-repository chronological task evaluation; no outcome-based tuning."""
from pathlib import Path
import json, sys, hashlib
from datetime import datetime
import numpy as np
from scipy.optimize._numdiff import approx_derivative

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'agentlogs_continuous3_Q'))
import fit_Q as m
from verify_Q import independent_score

def read(name): return json.loads((ROOT/name).read_text())
def dump(name,x): (ROOT/name).write_text(json.dumps(x,indent=2,default=m.old.serial)+'\n')
def counts(ss):
    return {'sessions':len(ss),'tasks':len({s['task_id'] for s in ss}),
            'events':sum(len(s['events']) for s in ss),'minutes':sum(s['T'] for s in ss)}

def main():
    # Refuse to fit until all new sessions designated for review are complete.
    for x in read('preannotation_audit.json'):
        if x['requires_annotation']:
            a=read('annotations/'+x['sid']+'.json')
            assert a['review_complete'] and a['assistant_claims_reviewed']
    for path,h in read('input_integrity.json').items():
        assert hashlib.sha256((ROOT.parent.parent/path).read_bytes()).hexdigest()==h,path
    for path,h in read('input_hashes.json').items():
        assert hashlib.sha256((ROOT.parent.parent/path).read_bytes()).hexdigest()==h,path
    dump('labels_frozen.json',{'status':'All contextual annotations complete before expanded fitting',
                             'input_hashes':read('input_integrity.json')})
    ss=m.prepare(read('eligible_sessions.json'));splits=read('splits.json')
    rows=[];fits={};scores={};checks={};max_replay=0.
    for j,repo in enumerate(read('protocol.json')['repositories']):
        tr=[s for s in ss if s['repo']==repo and s['split']=='train']
        te=[s for s in ss if s['repo']==repo and s['split']=='test']
        row={'repo':repo,'train':counts(tr),'test':counts(te),'cutoff':splits[repo]['cutoff']}
        if not tr or not te:
            row['status']='insufficient retained training or test sessions';rows.append(row);continue
        assert not ({s['task_id'] for s in tr}&{s['task_id'] for s in te})
        parse=lambda t:datetime.fromisoformat(t.replace('Z','+00:00'))
        assert max(parse(s['end']) for s in tr)<parse(row['cutoff'])
        assert min(parse(s['start']) for s in te)>=parse(row['cutoff'])
        baseline=m.old.fit(tr,True,False,0.,1.)
        if row['train']['events']==0:
            hawkes={'signed':True,'coef':np.r_[baseline['coef'],np.zeros(3)],'rho':100.,'baseline_ridge':1.,
                    'optimizer_success':True,'optimizer_message':'zero-training-events: baseline-only fallback',
                    'weight_bound_active':False}
        else:
            hawkes=m.fit(tr,100.,1.,seed=20261113+j)
        fits[repo]={'baseline':baseline,'hawkes':hawkes}
        row.update(status='estimated' if row['train']['events'] else 'zero-training-events: baseline-only fallback',
                   train_baseline_loglik=sum(m.score(s,baseline) for s in tr),
                   train_hawkes_loglik=sum(m.score(s,hawkes) for s in tr),
                   baseline_loglik=0.,hawkes_loglik=0.,Q=hawkes['coef'][4:])
        for s in te:
            b=m.score(s,baseline);h=m.score(s,hawkes)
            scores[s['sid']]={'repo':repo,'task_id':s['task_id'],'cohort_index':s['cohort_index'],
                             'events':len(s['events']),'minutes':s['T'],'baseline_loglik':b,'hawkes_loglik':h,'gain':h-b}
            row['baseline_loglik']+=b;row['hawkes_loglik']+=h
        row['gain']=row['hawkes_loglik']-row['baseline_loglik'];rows.append(row)
        # Independent direct summation + adaptive integration, for every train/test score.
        for s in tr+te:
            max_replay=max(max_replay,abs(independent_score(s,hawkes)-m.score(s,hawkes)))
            bm={'coef':np.r_[baseline['coef'],np.zeros(3)]}
            max_replay=max(max_replay,abs(independent_score(s,bm)-m.score(s,baseline)))
        c=m.cache(tr);v=np.asarray(hawkes['coef'])
        f=lambda z:m.objective(z,c,100.,1.,True)
        _,grad=f(v)
        if np.any(v[4:]):
            err=float(np.max(np.abs(grad-approx_derivative(lambda z:f(z)[0],v,method='3-point').ravel())))
            assert err<3e-4,(repo,err)
        else: err=None # At Q=0 rectification is nondifferentiable; central derivative is not appropriate.
        bounds=np.array([[-20,5]]+[[-4,4]]*3+[[-10*b,10*b] for b in m.BETA])
        projected=float(np.max(np.abs(v-np.clip(v-grad,bounds[:,0],bounds[:,1]))))
        checks[repo]={'finite_difference_error':err,'projected_gradient_residual':projected,
                      'optimizer_success':hawkes['optimizer_success'],'weight_bound_active':hawkes['weight_bound_active']}
        assert projected<2e-3,(repo,projected)
        assert m.objective(v,c,100.,1.,True)[0]<=m.objective(np.r_[baseline['coef'],np.zeros(3)],c,100.,1.,True)[0]+1e-7
        dump('progress.json',{'repositories':rows,'fits':fits,'session_scores':scores})
        print(json.dumps(row,default=m.old.serial),flush=True)
    assert max_replay<2e-7,max_replay
    rng=np.random.default_rng(20261113);boot=np.zeros(10000);task_rows=[]
    for repo in fits:
        tasks=sorted({s['task_id'] for s in scores.values() if s['repo']==repo})
        gains=[]
        for task in tasks:
            gain=sum(s['gain'] for s in scores.values() if s['repo']==repo and s['task_id']==task)
            task_rows.append({'repo':repo,'task_id':task,'gain':gain});gains.append(gain)
        gains=np.array(gains);boot+=gains[rng.integers(0,len(gains),size=(10000,len(gains)))].sum(axis=1)
    total={k:sum(s[k] for s in scores.values()) for k in ['events','minutes','baseline_loglik','hawkes_loglik','gain']}
    total.update(sessions=len(scores),tasks=len(task_rows),conditional_task_bootstrap_95=np.quantile(boot,[.025,.975]))
    result={'setup':read('protocol.json'),'coverage':read('timestamp_audit.json')['summary'],
            'repositories':rows,'heldout':total,'fits':fits,'session_scores':scores,'task_scores':task_rows,
            'interpretation':'Within-repository prediction of later sampled tasks. Fixed parameters; held-out past occurrence events update filters. Retrospective annotations, not an online detection evaluation. No global-optimum claim. Conditional bootstrap excludes fitting/annotation/selection uncertainty.'}
    dump('results.json',result)
    dump('verification.json',{'status':'passed','max_independent_likelihood_error':max_replay,
                              'per_repository':checks,'task_disjoint':True,'original_inputs_unchanged':True})
    print('TOTAL',json.dumps(total,default=m.old.serial),flush=True)

if __name__=='__main__':main()
