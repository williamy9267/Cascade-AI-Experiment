"""Paired grouped out-of-sample comparison for a trace-annotated pilot.

This fits a batch-index additive Hawkes analogue, not a continuous-time
Hawkes process. Incident annotations are frozen inputs, never inferred here.
"""
from pathlib import Path
import sys, json, math, hashlib
from collections import Counter, defaultdict
import numpy as np
from scipy.optimize import minimize

ROOT=Path(__file__).resolve().parent
MODELS=['constant','context','last_batch','exponential','power_law']
SCALES=[1.,3.,10.]

def load(p): return json.loads(p.read_text())
def serial(x):
    if isinstance(x,np.generic): return x.item()
    if isinstance(x,np.ndarray): return x.tolist()
    raise TypeError(str(type(x)))

def group_tool(name,args=None):
    n=(name or '').lower()
    if n=='str_replace_editor':
        try:
            command=json.loads(args or '{}').get('command')
            if command=='view':return 'read'
        except Exception:pass
    if any(v in n for v in ['bash','shell','command_execution']): return 'shell'
    if any(v in n for v in ['edit','create','write','patch','replace']): return 'write'
    if any(v in n for v in ['review','checker','validation','test']): return 'validate'
    if any(v in n for v in ['browser','playwright','web_']): return 'web'
    if any(v in n for v in ['view','read','grep','search','glob','list','rg','get_file_contents']): return 'read'
    return 'other'

def make_design(manifest,definition,clock,root_only=True,exclude_concurrency=False):
    design=[]; coverage=Counter(); incident_details=[]
    for meta in manifest:
        sid=meta.get('sid',meta.get('session_id',meta.get('id')))
        rec=load(ROOT/'actions'/f'{sid}.json')
        ann=load(ROOT/'annotations'/f'{sid}.json')
        assert ann['review_complete'] and ann['assistant_claims_reviewed'],sid
        actions=rec['actions']; amap={a['action_id']:a for a in actions}
        decision_entries={b['entry_index'] for b in rec['decision_batches']}
        relevant=[a for a in actions if a.get('substantive',False) or a['proposal_entry_index'] in decision_entries]
        reviewed={a['action_id']:a for a in ann['actions']}
        missing=[a['action_id'] for a in relevant if a['action_id'] not in reviewed or not reviewed[a['action_id']].get('reviewed')]
        substantive_missing=[a['action_id'] for a in actions if a.get('substantive') and a['action_id'] in missing]
        assert not substantive_missing,(sid,substantive_missing)
        batches=rec['decision_batches']
        # All reconstructed original assistant decisions are opportunities, including
        # generated reports and status interactions; unreviewed controls are masked.
        batches=sorted(batches,key=lambda b:b['entry_index'])
        indices=np.array([b['entry_index'] for b in batches],dtype=int)
        if not len(indices): continue
        y=np.zeros(len(batches)); incident_ids=[[] for _ in batches]
        seen_roots=set()
        for inc in sorted(ann['incidents'],key=lambda z:z.get('detection_entry_index',z['occurrence_entry_index'])):
            if inc['confidence']!='confirmed': continue
            if inc['type'] not in (['action','state'] if definition=='strict' else ['action','state','code']):continue
            if exclude_concurrency and any(t in inc.get('rationale','').lower() for t in ['already running','concurren','same shell','same-shell','occupied shell','busy shell']):continue
            root=inc.get('root_incident_id') or inc['incident_id']
            if root_only and root in seen_roots:continue
            seen_roots.add(root)
            idx=inc.get('detection_entry_index') if clock=='detection' else inc['occurrence_entry_index']
            if idx is None:idx=inc['occurrence_entry_index']
            k=int(np.searchsorted(indices,idx,side='right')-1)
            if k<0:coverage['unmapped_incidents']+=1;continue
            y[k]=1;incident_ids[k].append(inc['incident_id'])
            incident_details.append({'sid':sid,'type':inc['type'],'root':root,'batch':k,'entry':idx})
        uncertain_entries=set()
        for a in relevant:
            lab=reviewed.get(a['action_id'])
            if lab is None or lab['disposition'] in ['uncertain','not_evaluable']:
                uncertain_entries.add(a['proposal_entry_index'])
                coverage['uncertain_or_not_evaluable_actions']+=1
        for c in ann.get('assistant_claims',[]):
            if c.get('disposition') in ['uncertain','not_evaluable']:uncertain_entries.add(c['entry_index'])
        mask=np.ones(len(batches),dtype=bool)
        for idx in uncertain_entries:
            k=int(np.searchsorted(indices,idx,side='right')-1)
            if k>=0 and y[k]==0:mask[k]=False
        model=(meta.get('model') or '').lower()
        for k,b in enumerate(batches):
            batch_actions=[amap[t] for t in b.get('tool_ids',[]) if t in amap]
            counts=Counter(group_tool(a.get('tool_name'),a.get('arguments')) for a in batch_actions)
            n=len(batch_actions); denom=max(1,n)
            features=[1., math.log1p(k)/3.]+[counts[t]/denom for t in ['shell','write','validate','web','other']]
            features += [float('gpt' in model or 'codex' in model),float(not model or model=='unknown')]
            design.append({'sid':sid,'repo':meta.get('repo') or 'task:'+str(meta.get('task_id') or sid),
                'task_id':meta.get('task_id'),'k':k,'entry':b['entry_index'],'x':features,
                'exposure':denom,'y':int(y[k]),'scored':bool(mask[k]),'incidents':incident_ids[k]})
        coverage['reviewed_substantive_actions']+=sum(a.get('substantive',False) for a in relevant)
        coverage['unreviewed_control_actions']+=len(missing)
        coverage['decision_batches']+=len(batches)
        coverage['masked_batches']+=int((~mask).sum())
        coverage['positive_batches']+=int(y.sum())
        coverage['distinct_confirmed_roots']+=len(seen_roots)
    coverage['sessions']=len({r['sid'] for r in design})
    coverage['repositories_or_task_fallback']=len({r['repo'] for r in design})
    coverage['incident_bearing_sessions']=len({r['sid'] for r in design if r['y']})
    counts=Counter(r['sid'] for r in design if r['y'])
    coverage['sessions_with_multiple_positive_batches']=sum(v>1 for v in counts.values())
    coverage['confirmed_root_types']=dict(Counter(x['type'] for x in incident_details))
    coverage['post_incident_scored_batches']=sum(r['scored'] and any(s['y'] and s['k']<r['k'] for s in design if s['sid']==r['sid']) for r in design)
    for after in [False,True]:
        subset=[r for r in design if bool(any(s['y'] and s['k']<r['k'] for s in design if s['sid']==r['sid']))==after]
        coverage[('after' if after else 'before')+'_incident_batches']=len(subset)
        coverage[('after' if after else 'before')+'_incident_masked_batches']=sum(not r['scored'] for r in subset)
    return design,dict(coverage)

def history(rows,kind,scale=3.):
    h=np.zeros(len(rows));by=defaultdict(list)
    for i,r in enumerate(rows):by[r['sid']].append(i)
    for ids in by.values():
        previous=[]
        for i in ids:
            k=rows[i]['k'];lags=np.array([k-j for j in previous],float)
            if len(lags):
                if kind=='last_batch':h[i]=float(np.any(lags==1))
                elif kind=='exponential':h[i]=np.sum((1-np.exp(-1/scale))*np.exp(-(lags-1)/scale))
                elif kind=='power_law':h[i]=np.sum((lags**-1.5)/2.6123753487)
            if rows[i]['y']:previous.append(k)
    return h

def fit(X,m,y,h,kind):
    if kind=='constant':X=X[:,:1]
    memory=kind not in ['constant','context']
    p=X.shape[1]
    start=np.zeros(p+int(memory));start[0]=np.log(max(.00001,(y.sum()+.5)/(m.sum()+1)))
    ridge=np.array([0.]+[1.]*(p-1)+([.1] if memory else []))
    def obj(v):
        base=np.exp(np.clip(X@v[:p],-30,30));a=v[-1] if memory else 0.
        z=np.maximum(m*(base+a*h),1e-12)
        pos=y.astype(bool)
        loss=z[~pos].sum()-np.log(-np.expm1(-z[pos])).sum()+.5*np.sum(ridge*v*v)
        dz=np.ones(len(y));dz[pos]=-1./np.expm1(np.minimum(z[pos],700))
        grad=np.r_[X.T@(dz*m*base),np.sum(dz*m*h)] if memory else X.T@(dz*m*base)
        return loss,grad+ridge*v
    res=minimize(obj,start,jac=True,method='L-BFGS-B',bounds=[(-15,3)]+[(-4,4)]*(p-1)+([(0,5)] if memory else []),options={'maxiter':700,'ftol':1e-10})
    if not res.success or not np.all(np.isfinite(res.x)):
        raise RuntimeError('Optimization failed: '+str(res.message))
    if memory and res.x[-1]<=1e-8:
        # Enforce exact nesting at the boundary, avoiding numerical score gains
        # and misleading tiny bootstrap intervals when excitation is zero.
        baseline=fit(X,m,y,np.zeros_like(h),'context')
        return {**baseline,'coef':np.r_[baseline['coef'],0.], 'memory':True,
                'message':'Zero excitation; exact context-baseline solution'}
    return {'coef':res.x,'success':bool(res.success),'objective':float(res.fun),'message':str(res.message),'memory':memory}

def predict(model,X,m,h,kind):
    if kind=='constant':X=X[:,:1]
    b=model['coef'];p=X.shape[1]
    z=m*(np.exp(np.clip(X@b[:p],-30,30))+(b[-1]*h if model['memory'] else 0.))
    return np.clip(-np.expm1(-z),1e-10,1-1e-10)

def logscore(y,p):return y*np.log(p)+(1-y)*np.log1p(-p)

def compare(rows,seed=20261110):
    X=np.array([r['x'] for r in rows]);m=np.array([r['exposure'] for r in rows],float)
    y=np.array([r['y'] for r in rows]);mask=np.array([r['scored'] for r in rows])
    groups=np.array([r['repo'] for r in rows]);ug=sorted(set(groups),key=lambda g:hashlib.sha256((str(seed)+g).encode()).hexdigest())
    foldmap={g:i%5 for i,g in enumerate(ug)};folds=np.array([foldmap[g] for g in groups])
    hs={kind:history(rows,kind) for kind in MODELS if kind!='exponential'}
    for scale in SCALES:hs[scale]=history(rows,'exponential',scale)
    pred={kind:np.full(len(rows),np.nan) for kind in MODELS};details=[]
    for f in range(5):
        train=(folds!=f)&mask;test=(folds==f)&mask
        inner_groups=[g for g in ug if foldmap[g]!=f]
        inner_map={g:i%3 for i,g in enumerate(inner_groups)}
        inner=np.array([inner_map.get(g,-1) for g in groups])
        scale_scores={}
        for scale in SCALES:
            score=0.
            for j in range(3):
                tr=train&(inner!=j);va=train&(inner==j)
                mod=fit(X[tr],m[tr],y[tr],hs[scale][tr],'exponential')
                score+=logscore(y[va],predict(mod,X[va],m[va],hs[scale][va],'exponential')).sum()
            scale_scores[scale]=score
        scale=max(scale_scores,key=scale_scores.get)
        for kind in MODELS:
            h=hs[scale] if kind=='exponential' else hs[kind]
            mod=fit(X[train],m[train],y[train],h[train],kind)
            pred[kind][test]=predict(mod,X[test],m[test],h[test],kind)
            details.append({'fold':f,'model':kind,'selected_scale':scale if kind=='exponential' else None,
                'train_batches':int(train.sum()),'test_batches':int(test.sum()),'train_events':int(y[train].sum()),
                'test_events':int(y[test].sum()),**mod})
    valid=mask & np.isfinite(pred['context']);score={k:logscore(y[valid],v[valid]) for k,v in pred.items()}
    cluster=np.array(groups[valid]);clusters=sorted(set(cluster));rng=np.random.default_rng(seed)
    bootstrap=rng.integers(0,len(clusters),size=(2000,len(clusters)))
    summary=[]
    for kind in MODELS:
        d=score[kind]-score['context']
        bycluster=np.array([d[cluster==g].sum() for g in clusters])
        # Sum differences on a paired resample of whole held-out repository clusters.
        sims=bycluster[bootstrap].sum(axis=1)
        cluster_n=np.array([np.sum(cluster==g) for g in clusters])
        sim_mean=sims/cluster_n[bootstrap].sum(axis=1)
        summary.append({'model':kind,'heldout_batches':int(valid.sum()),'positive_batches':int(y[valid].sum()),
            'log_score_total':float(score[kind].sum()),'log_score_per_batch':float(score[kind].mean()),
            'delta_vs_context_total':float(d.sum()),'delta_cluster_bootstrap_95':np.quantile(sims,[.025,.975]).tolist(),
            'delta_per_1000_batches':float(d.mean()*1000),'delta_per_1000_batches_bootstrap_95':(np.quantile(sim_mean,[.025,.975])*1000).tolist(),
            'brier':float(np.mean((pred[kind][valid]-y[valid])**2)),
            'observed_rate':float(y[valid].mean()),'predicted_rate':float(pred[kind][valid].mean())})
    predictions=[{**r,'fold':int(folds[i]),'predictions':{k:float(v[i]) if np.isfinite(v[i]) else None for k,v in pred.items()}} for i,r in enumerate(rows)]
    return {'summary':summary,'fits':details,'fold_groups':foldmap,'predictions':predictions}

def main():
    manifest=load(ROOT/'manifest.json')
    if isinstance(manifest,dict):manifest=manifest.get('sessions',manifest.get('sample'))
    all_results={}
    scenarios=[('strict','detection',True,False),('expanded','detection',True,False),
               ('strict','occurrence',True,False),('expanded','occurrence',True,False),
               ('strict','detection',False,False),('strict','detection',True,True)]
    for definition,clock,root_only,exclude_concurrency in scenarios:
        rows,coverage=make_design(manifest,definition,clock,root_only,exclude_concurrency)
        print(definition,clock,coverage,flush=True)
        result=compare(rows)
        predictions=result.pop('predictions')
        key=definition+'_'+clock+('' if root_only else '_fresh_outputs')+('_excluding_concurrency' if exclude_concurrency else '')
        (ROOT/(key+'_predictions.json')).write_text(json.dumps(predictions,default=serial))
        all_results[key]={'coverage':coverage,**result}
        print(json.dumps(result['summary'],indent=2),flush=True)
        (ROOT/'model_results.json').write_text(json.dumps(all_results,indent=2,default=serial))

if __name__=='__main__':main()
