"""Exploratory fixed-grid tuning on an already inspected evaluation set."""
from pathlib import Path
import sys,json,hashlib,traceback
import numpy as np
ROOT=Path(__file__).resolve().parent
WORK=ROOT.parent.parent
SOURCE=ROOT.parent/'agentlogs_expansion_v2'
sys.path.insert(0,str(SOURCE))
import fit_expanded as e
m=e.m
GRIDS={1:[1.6],2:[.8,3.2],3:[.8,1.6,3.2],4:[.8,1.6,2.4,3.2]}
RHOS=[10.,30.,100.,300.,1000.]
def read(p):return json.loads(p.read_text())
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(p,o):p.write_text(json.dumps(o,indent=2,default=m.prior.old.serial)+'\n')

def main():
    raw=read(SOURCE/'eligible_sessions.json');old=read(SOURCE/'results.json');repos=old['protocol']['repositories']
    hashes=read(SOURCE/'verification.json')['input_hashes']
    hashes.update({str(p.relative_to(WORK)):digest(p) for p in [Path(__file__),SOURCE/'results.json']})
    for p,h in hashes.items():assert digest(WORK/p)==h,p
    protocol={'status':'Exploratory tuning on the previously inspected test set; pointwise intervals are not confirmatory after selection',
      'filter_timescales_minutes':GRIDS,'rhos':RHOS,'type_order':['action','state'],
      'fixed':'Same 163 sessions, 137 train/26 test, five independent repository models, signed direct Q, rectified total memory, covariate baseline and baseline ridge/bounds unchanged',
      'penalty':'rho/2 sum Q^2; same raw coefficient penalty, not normalized for filter count',
      'algorithm':'Existing multistart L-BFGS-B; self-only fitted as an initialization for full model; all coefficients trained using training data only',
      'comparison':'Full self+cross model versus the identical matched history-independent Poisson baseline',
      'uncertainty':'10000 paired task-cluster bootstrap resamples stratified by repository, same draws for all settings; pointwise 95%, conditional on fitted weights and labels',
      'selection':'Report entire fixed grid including failures; no new grid based on observed outcomes',
      'input_hashes':hashes}
    pp=ROOT/'protocol.json'
    if pp.exists():assert read(pp)==json.loads(json.dumps(protocol,default=m.prior.old.serial))
    else:dump(pp,protocol)
    rows=[]
    for k,scales in GRIDS.items():
      for rho in RHOS:
        name=f'k{k}_rho{int(rho)}';dest=ROOT/(name+'.json')
        if dest.exists():
          result=read(dest);rows.append(result['summary']);continue
        m.SCALES=np.array(scales);m.N_FILTERS=k;m.BETA=1/m.SCALES;m.RHO=rho
        try:
          fits={};scores={};maxerr=0.
          for repo in repos:
            ss=m.prepare([s for s in raw if s['repo']==repo],[repo])
            if k==4 and rho==10:
              models=old['fits'][repo]
            else:models=e.fit_models([s for s in ss if s['split']=='train'],[repo])
            fits[repo]=models
            for s in ss:
              row={a:s[a] for a in ['repo','task_id','split','cohort_index']}
              row['full']=m.score(s,models['full'])
              row['poisson']=old['session_scores'][s['sid']]['poisson']
              # Baseline is independent of filter count and memory penalty.
              baseline=m.score(s,models['poisson'])
              assert abs(baseline['typed_loglik']-row['poisson']['typed_loglik'])<1e-7
              check=e.direct_score(s,models['full'])
              maxerr=max(maxerr,abs(check[0]-row['full']['typed_loglik']),abs(check[1]-row['full']['time_loglik_given_typed_history']))
              scores[s['sid']]=row
          assert maxerr<2e-6,maxerr
          held={sid:s for sid,s in scores.items() if s['split']=='test'}
          summary={'setting':name,'filters_per_type':k,'scales_minutes':scales,'rho':rho,'status':'passed','max_quadrature_error':maxerr}
          for key,label in [('typed_loglik','joint'),('time_loglik_given_typed_history','timing')]:
            full=sum(s['full'][key] for s in held.values());base=sum(s['poisson'][key] for s in held.values())
            ci=m.bootstrap(held,repos,'full','poisson',key)
            summary[label]={'test_loglik':full,'gain':full-base,'pointwise_95':ci,'lower_above_zero':bool(ci[0]>0)}
          summary['training_loglik']=sum(s['full']['typed_loglik'] for s in scores.values() if s['split']=='train')
          summary['repository_gains']={repo:sum(s['full']['typed_loglik']-s['poisson']['typed_loglik'] for s in held.values() if s['repo']==repo) for repo in repos}
          result={'summary':summary,'fits':fits,'session_scores':scores}
        except Exception as exc:
          summary={'setting':name,'filters_per_type':k,'scales_minutes':scales,'rho':rho,'status':'failed','error':str(exc),'traceback':traceback.format_exc()}
          result={'summary':summary}
        dump(dest,result);rows.append(summary)
        dump(ROOT/'summary.json',rows)
        print('GRID_RESULT',json.dumps(summary,default=m.prior.old.serial),flush=True)
    assert all(digest(WORK/p)==h for p,h in hashes.items())
    dump(ROOT/'summary.json',rows)
    dump(ROOT/'verification.json',{'inputs_unchanged':True,'settings_attempted':len(rows),'settings_passed':sum(s['status']=='passed' for s in rows),'protocol_sha256':digest(pp)})

if __name__=='__main__':main()
