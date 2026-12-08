"""Inspect kernel identification and verify fitted follow-up models."""
from pathlib import Path
import hashlib,json,math,sys
import numpy as np
import fit_kernel_mle as f

ROOT=f.ROOT
D=f.prepare();ids=np.flatnonzero(D['mask']);audit={'history_reset':True,'estimators':{}}
for estimator in ['mle','ridge']:
    d=json.loads((ROOT/f'results_execution_{estimator}.json').read_text());ridge=float(estimator=='ridge');full=d['full_fits'];profile=[]
    exp_theta=np.array(full['exponential']['coefficients']);decay=full['exponential']['decay'];p=full['phase_poisson']['baseline_dimension'];warm=None
    for q in [1.01,1.1,1.3,1.5,2.,3.,5.,10.,20.,50.,100.,300.,1000.]:
        extra=[np.r_[exp_theta[:-1],np.log(q/decay),np.log(q)]]
        if warm is not None:extra.append(np.r_[warm[:-1],np.log(q)])
        theta,info=f.fit(D,ids,'power_free',ridge,np.array(full['phase_poisson']['coefficients']),extra_starts=extra,profile_q=q,profile_scale_upper=100000.)
        profile.append(dict(exponent=q,scale=info['scale'],first_lag_amplitude=info['first_lag_amplitude'],half_life=info['half_life'],training_log_likelihood=info['training_log_likelihood'],objective=info['objective'],converged=info['converged']));warm=theta
    best=min(x['objective'] for x in profile)
    for r in profile:r['objective_above_best_profile']=r['objective']-best
    (ROOT/f'power_exponent_profile_{estimator}.json').write_text(json.dumps({'description':'Fixed-exponent profile with scale/amplitude/baseline reoptimized; wider scale bound 100000 for diagnostic q up to 1000. Not a regular confidence interval.','reference_exponential_objective':full['exponential']['objective'],'profile':profile},indent=2)+'\n')
    # Match the saved score totals and assess the frailty quadrature.
    a=np.load(ROOT/f'results_execution_{estimator}_predictions.npz');y=a['y'];score_errors=[];quad=[]
    for r in d['comparison']:
        score=float(f.old.logscore(y,a[r['model']]).sum());score_errors.append(abs(score-r['heldout_log_likelihood']))
    for fold in d['fold_fits']:
        test=np.flatnonzero(D['mask']&(D['outer']==fold['fold']));info=fold['fits']['gamma_frailty']
        p64=f.predict_frailty(D,test,info,64);p128=f.predict_frailty(D,test,info,128);p256=f.predict_frailty(D,test,info,256)
        delta=float(f.old.logscore(D['y'][test],p256).sum()-f.old.logscore(D['y'][test],p64).sum())
        quad.append(dict(fold=fold['fold'],kappa=info['kappa'],score_change_64_256=delta,max_probability_change=float(np.max(np.abs(p64-p256)))))
    assert max(score_errors)<1e-8
    assert max(abs(r['score_change_64_256']) for r in quad)<.005
    assert full['power_free']['objective']<=full['power_fixed_1.5']['objective']+1e-5
    audit['estimators'][estimator]=dict(max_saved_score_error=max(score_errors),frailty_quadrature=quad,profile_objective_range=[min(x['objective'] for x in profile),max(x['objective'] for x in profile)],free_power_nested_objective_verified=True)
    print(estimator,'profile range',min(x['objective'] for x in profile),max(x['objective'] for x in profile),'max quadrature LL change',max(abs(r['score_change_64_256']) for r in quad),flush=True)
audit['code_sha256']={n:hashlib.sha256((ROOT/n).read_bytes()).hexdigest() for n in ['fit_kernel_mle.py','profile_and_audit.py']}
(ROOT/'fit_integrity_audit.json').write_text(json.dumps(audit,indent=2)+'\n')
