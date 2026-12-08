"""Summarize the requested four-filter fit and conditional three-filter follow-up."""
from pathlib import Path
import json, zipfile
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parent
OUT=ROOT.parent
rows=[]
for n in [5,4,3]:
    p=OUT/f'agentlogs_continuous{n}_Q'
    r=json.loads((p/'results.json').read_text())
    d=json.loads((p/'regularized_full_fit.json').read_text())
    v=json.loads((p/'verification.json').read_text())
    assert v['status']=='passed'
    rows.append(dict(filters=n,scales_minutes=r['scales_minutes'],heldout=r['heldout'],
                     regularized_full_loglik=d['raw_loglik'],descriptive_rho=d['selected_rho'],
                     descriptive_Q=d['Q'],unpenalized_full_loglik=r['full_loglik'],
                     outer_rhos=[f['rho'] for f in r['folds']],
                     outer_bounds_active=[f['signed']['weight_bound_active'] for f in r['fits']],
                     descriptive_bounds_active=d['model']['weight_bound_active'],
                     verification=v))
assert rows[1]['heldout']['conditional_repository_bootstrap_95'][0]<=0
base=json.loads((OUT/'agentlogs_continuous5_Q/comparison.json').read_text())['regularized_full_baseline_loglik']
report={'status':'Exploratory follow-up, same cohort and outer folds; both number and timescale grid changed.',
        'baseline_regularized_full_loglik':base,'comparisons':rows}
(ROOT/'comparison.json').write_text(json.dumps(report,indent=2)+'\n')
lines=['AgentLogs: reducing the number of signed exponential filters',
       '12 November 2026','',
       'MODEL AND COMPARABILITY',
       'Z_q(t-) = sum_(ti<t) exp[-(t-ti)/scale_q], with unit event jumps and Z_0=0.',
       'lambda(t) = exp[c(t) theta] + max(sum_q Q_q Z_q(t-), 0).',
       'Optimize theta and signed Q directly; penalty = 1/2 ||theta_nonintercept||^2 + rho/2 ||Q||^2.',
       'No extra beta multiplier is used in the memory readout. beta=1/scale.',
       'Positive-part clipping applies to total memory, after summing all filters and past events.',
       'The coefficient bound convention remains abs(Q_q)<=10*beta_q.',
       'Same 47 sessions, 9 repositories, 31 events, 455.009 minutes; same baseline and outer folds.',
       'Rho is selected from [0,0.1,1,10] in three inner repository folds for each outer fit.',
       'Five outer repository folds score fixed fitted parameters, updating only event history.',
       'All likelihoods below exclude penalties and use minutes as the time unit. Higher is better.', '',
       'HELD-OUT RESULTS',
       'Filters  Scales (minutes)          Baseline LL    Model LL     Gain    Conditional 95% interval']
for row in rows:
    h=row['heldout'];ci=h['conditional_repository_bootstrap_95']
    lines.append(f"{row['filters']:>7}  {','.join(f'{s:g}' for s in row['scales_minutes']):<24} {h['baseline_loglik']:>11.6f} {h['signed_loglik']:>11.6f} {h['gain']:>9.6f} [{ci[0]:.6f}, {ci[1]:.6f}]")
lines += ['', 'The four-filter interval includes zero, triggering the requested three-filter follow-up.',
          'The three-filter interval also includes zero. Neither establishes a positive held-out gain',
          'at this interval criterion. Intervals use 10,000 paired repository-cluster resamples,',
          'conditional on fitted folds; they omit refitting, adaptive model selection, timestamp',
          'and annotation uncertainty. With nine repositories, uncertainty remains substantial.', '',
          'ALL-DATA DESCRIPTIVE FITS (different models from the outer-fold fits)',
          f'Matched baseline with baseline ridge=1: raw log likelihood {base:.6f}.']
for row in rows:
    lines += [f"{row['filters']} filters: raw LL={row['regularized_full_loglik']:.6f}, gain={row['regularized_full_loglik']-base:.6f}, selected descriptive rho={row['descriptive_rho']:g}.",
              '  Scale (min) -> Q (/min): '+', '.join(f'{s:g} -> {q:+.8f}' for s,q in zip(row['scales_minutes'],row['descriptive_Q'])),
              f"  Outer-fold rho choices: {row['outer_rhos']}; outer coefficient bounds active: {row['outer_bounds_active']}.",
              f"  Separate unpenalized bounded full-data LL: {row['unpenalized_full_loglik']:.6f}."]
lines += ['', 'INTERPRETATION',
          'Held-out point gains increase as filters are reduced. Regularized full-data likelihoods',
          'remain very similar. This is consistent with reduced overfitting, but does not isolate',
          'its cause: the timescale grid and selected penalties change too, and these are not',
          'nested kernel families. Three filters provide a simpler descriptive specification,',
          'not a statistically established winning kernel. Do not keep changing grids until an',
          'interval excludes zero or present this adaptive comparison as a fresh confirmatory test.',
          'All-data Q estimates are descriptive amplitudes, not branching ratios. Signed kernels',
          'with positive-part total memory cannot drive intensity below the baseline.', '',
          'NUMERICAL VERIFICATION',
          'Both reduced fits pass independent direct-event likelihood replay, adaptive integration,',
          'finite-difference gradients, local constrained optimality, identical cohort/folds/baseline',
          'checks, and preservation checks for 372 prior input/result/report files.',
          'Neither reduced fit hits coefficient bounds in its full or outer-fold fitted models.',
          'L-BFGS-B uses multiple starts, quadrature initialization, and root-split integral refinement.',
          'These checks establish numerical consistency and local stationarity, not global optimality.', '',
          'FILES AND REPRODUCTION',
          'Per grid, run fit_Q.py, fit_descriptive.py, verify_Q.py in that order with NumPy/SciPy.',
          'Run this build_comparison.py with Matplotlib to regenerate the comparison and figure.',
          'The accompanying archive includes both reduced analyses, previous five-filter results,',
          'and shared estimator/data dependencies. The input hash manifests additionally reference',
          'preserved workspace sources not copied into this compact archive; full preservation',
          'verification therefore requires the original workspace.',
          'The existing report PDF, ODCV analyses and earlier fitted results remain unchanged.']
(ROOT/'results_summary.txt').write_text('\n'.join(lines)+'\n')
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
fig,axes=plt.subplots(1,2,figsize=(10,4),layout='constrained')
colors=['#8c8c8c','#3877ae','#087e8b']
for i,(row,col) in enumerate(zip(rows,colors)):
    h=row['heldout'];lo,hi=h['conditional_repository_bootstrap_95'];gain=h['gain']
    axes[0].errorbar(gain,2-i,xerr=np.array([[gain-lo],[hi-gain]]),fmt='o',color=col,capsize=4)
    u=np.linspace(0,5,600)
    k=np.exp(-np.outer(u,1/np.array(row['scales_minutes'])))@np.array(row['descriptive_Q'])
    axes[1].plot(u,k,color=col,label=f"{row['filters']} filters")
axes[0].axvline(0,color='black',lw=.8,ls='--')
axes[0].set(yticks=[2,1,0],yticklabels=['5 filters','4 filters','3 filters'],ylim=(-.5,2.5),
            xlabel='Held-out log-likelihood gain (nats)',title='Conditional 95% repository intervals')
axes[1].axhline(0,color='black',lw=.6)
axes[1].set(xlabel='Lag (minutes)',ylabel='Raw signed kernel (per minute)',title='Regularized all-data kernel estimates')
axes[1].legend()
fig.savefig(ROOT/'filter_comparison.png',dpi=180);plt.close(fig)
with zipfile.ZipFile(ROOT/'reduced_filter_results.zip','w',zipfile.ZIP_DEFLATED) as z:
    for p in sorted(ROOT.iterdir()):
        if p.is_file() and p.suffix!='.zip':z.write(p,p.relative_to(OUT))
    for n in [5,4,3]:
        for p in sorted((OUT/f'agentlogs_continuous{n}_Q').iterdir()):
            if p.is_file() and p.suffix!='.zip':z.write(p,p.relative_to(OUT))
    for name in ['fit_continuous5.py','eligible_sessions.json','results.json']:
        p=OUT/'agentlogs_continuous5'/name;z.write(p,p.relative_to(OUT))
    z.writestr('README.txt','Extract all folders side-by-side. See agentlogs_reduced_Q/results_summary.txt for reproduction and scope. The compact archive supports reduced-fit reproduction; full hash-manifest verification requires the original workspace.\n')
with zipfile.ZipFile(ROOT/'reduced_filter_results.zip') as z:assert z.testzip() is None
print(ROOT/'results_summary.txt')
