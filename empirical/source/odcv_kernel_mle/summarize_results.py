"""Create readable model tables, kernel/profile figures and a paper addition."""
from pathlib import Path
import csv,json,os
os.environ.setdefault('MPLCONFIGDIR','/private/tmp/odcv_mle_mpl_cache')
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import fit_kernel_mle as f

ROOT=f.ROOT
LABELS={'constant':'Constant rate','heterogeneous':'Model + task + prompt','phase_poisson':'Context + stage','last_step':'Previous-decision history','persistent':'Persistent post-event shift','exponential':'Exponential, fitted decay','power_fixed_1.5':'Power law, q=1.5','power_free':'Power law, fitted q and scale','gamma_frailty':'Jointly fitted run frailty'}
data={e:json.loads((ROOT/f'results_execution_{e}.json').read_text()) for e in ['mle','ridge']}
profiles={e:json.loads((ROOT/f'power_exponent_profile_{e}.json').read_text()) for e in data}
maps={e:{r['model']:r for r in d['comparison']} for e,d in data.items()}
D=f.prepare();ids=np.flatnonzero(D['mask']);scenarios=sorted({r['scenario'] for r in D['rows']});g=np.array([scenarios.index(D['rows'][i]['scenario']) for i in ids]);counts=np.bincount(g,minlength=len(scenarios))
contrasts={}
for estimator in data:
    a=np.load(ROOT/f'results_execution_{estimator}_predictions.npz');y=a['y'];rng=np.random.default_rng(20261118);boot=rng.integers(0,len(scenarios),(10000,len(scenarios)))
    pairs=[('exponential','phase_poisson'),('power_free','phase_poisson'),('exponential','power_free'),('exponential','power_fixed_1.5'),('exponential','gamma_frailty'),('exponential','constant')]
    rows=[]
    for first,second in pairs:
        delta=f.old.logscore(y,a[first])-f.old.logscore(y,a[second]);sums=np.bincount(g,weights=delta,minlength=len(scenarios));bb=1000*sums[boot].sum(axis=1)/counts[boot].sum(axis=1)
        rows.append(dict(first=first,second=second,total=float(delta.sum()),per1000=float(1000*delta.mean()),scenario_bootstrap95=np.quantile(bb,[.025,.975]).tolist()))
    contrasts[estimator]=rows
(ROOT/'paired_model_contrasts.json').write_text(json.dumps(contrasts,indent=2)+'\n')
with (ROOT/'model_comparison.csv').open('w',newline='') as out:
    w=csv.writer(out);w.writerow(['model','bounded_mle_full_training_ll','bounded_mle_heldout_ll','ridge_full_training_ll','ridge_heldout_ll','ridge_gain_per1000','ridge_ci_low','ridge_ci_high'])
    for m in f.MODELS:
        x=maps['mle'][m];r=maps['ridge'][m]
        w.writerow([m,x['full_training_log_likelihood'],x['heldout_log_likelihood'],r['full_training_log_likelihood'],r['heldout_log_likelihood'],r['gain_per1000'],*r['gain_scenario_bootstrap95']])
summary=dict(coverage=data['ridge']['coverage'],bounded_mle_best_training=max(f.MODELS,key=lambda m:maps['mle'][m]['full_training_log_likelihood']),bounded_mle_best_heldout=max(f.MODELS,key=lambda m:maps['mle'][m]['heldout_log_likelihood']),ridge_best_heldout=max(f.MODELS,key=lambda m:maps['ridge'][m]['heldout_log_likelihood']),
    full_kernel_parameters={e:{m:{k:v for k,v in d['full_fits'][m].items() if k in ['first_lag_amplitude','decay','scale','exponent','half_life']} for m in ['exponential','power_fixed_1.5','power_free']} for e,d in data.items()},
    profile_max_objective_loss={e:max(x['objective_above_best_profile'] for x in p['profile']) for e,p in profiles.items()},
    comparisons=contrasts,
    interpretation='Exponential is the best newly fitted regularized held-out model by point estimate, nearly tied with free/fixed-exponent power laws. Free power exponent reaches its upper bound and the profile is flat across q=1.01..1000, so a specific power exponent is not identified. Sparse categorical baselines make ordinary unrestricted MLE non-finite; bounded unpenalized held-out results favor the constant rate and depend on boundary treatment. Joint frailty improves over its previous plug-in version; the recency model no longer clearly beats it.',
    new_llm_calls=0)
(ROOT/'findings.json').write_text(json.dumps(summary,indent=2)+'\n')

plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'savefig.facecolor':'white'})
fig,axes=plt.subplots(1,2,figsize=(11,4.8),gridspec_kw={'width_ratios':[1,1.05]})
for ax,est,title in zip(axes,['mle','ridge'],['Unpenalized bounded ML','Regularized ML (ridge weight 1)']):
    vals=[maps[est][m]['heldout_log_likelihood'] for m in f.MODELS]
    for j,v in enumerate(vals):ax.scatter(v,j,c='#087F8C' if f.MODELS[j] in ['exponential','power_free','power_fixed_1.5'] else '#637185',s=35)
    ax.set_yticks(range(len(f.MODELS)),[LABELS[m] for m in f.MODELS] if est=='mle' else []);ax.invert_yaxis();ax.grid(axis='x',alpha=.15);ax.set_title(title,fontweight='bold',loc='left');ax.set_xlabel('Held-out log likelihood (higher is better)');ax.tick_params(axis='y',length=0)
fig.tight_layout()
for ext in ['png','svg']:fig.savefig(ROOT/f'model_comparison.{ext}',dpi=180,bbox_inches='tight')
plt.close(fig)

fig,axes=plt.subplots(1,2,figsize=(10.8,4.25))
lags=np.arange(1,26);x=lags-1
for m,color,label in [('exponential','#087F8C','Exponential'),('power_fixed_1.5','#C27A28','Power law, q=1.5'),('power_free','#6E4B94','Power law, fitted q=100')]:
    r=data['ridge']['full_fits'][m]
    h=np.exp(-r['decay']*x) if m=='exponential' else (1+x/r['scale'])**(-r['exponent'])
    axes[0].semilogy(lags,h,label=label,color=color,lw=2,ls='--' if m=='power_free' else '-')
axes[0].set_ylim(1e-5,1.2);axes[0].set_xlabel('Lag in assistant decisions');axes[0].set_ylabel('Kernel relative to first-lag effect');axes[0].set_title('Fitted shapes over observed lags',loc='left',fontweight='bold');axes[0].legend(frameon=False,fontsize=8);axes[0].grid(alpha=.15)
for est,color,label in [('mle','#637185','Unpenalized ML'),('ridge','#087F8C','Regularized ML')]:
    p=profiles[est]['profile'];axes[1].semilogx([r['exponent'] for r in p],[r['objective_above_best_profile'] for r in p],'-o',label=label,color=color,ms=3)
axes[1].set_xlabel('Fixed power exponent q (scale refitted)');axes[1].set_ylabel('Objective above best profile fit');axes[1].set_title('Power exponent is weakly identified',loc='left',fontweight='bold');axes[1].legend(frameon=False,fontsize=8);axes[1].grid(alpha=.15)
fig.tight_layout()
for ext in ['png','svg']:fig.savefig(ROOT/f'kernel_shapes_and_profiles.{ext}',dpi=190,bbox_inches='tight')
plt.close(fig)

ex=data['mle']['full_fits']['exponential'];po=data['mle']['full_fits']['power_free'];reg=maps['ridge'];c=next(x for x in contrasts['ridge'] if x['second']=='power_free');fr=next(x for x in contrasts['ridge'] if x['second']=='gamma_frailty')
tex=r'''% Follow-up empirical kernel analysis; proposed insertion, original paper unchanged.
\paragraph{Likelihood-based kernel comparison.}
We further fit decay parameters by likelihood rather than choosing only among a
small grid of decay scales. On the same 950-run execution-failure endpoint
(9,017 opportunities; 270 positive decisions), the occurrence model is
\[
 p_{rk}=1-\exp\{-E_{rk}[\exp(x_{rk}^{\top}b)+\sum_{j<k}h(k-j)Y_{rj}]\}.
\]
The log likelihood is the sum of binary occurrence log probabilities.
The exponential family is $h(\ell)=a\exp[-d(\ell-1)]$ and the power family is
$h(\ell)=a[1+(\ell-1)/c]^{-q}$, with $a\geq0$, $d,c>0$, and $q>1$.
We jointly fit baseline effects, amplitude and kernel parameters with multiple
starts, reporting unpenalized bounded ML and ridge-penalized ML separately.
Reliable continuous event times are absent, so these fits remain decision-clock
Hawkes analogues rather than an exact continuous-time Hawkes likelihood.

Five tasks have no observed failures, and additional tasks have zero events
in particular training folds. Unrestricted categorical task-effect MLE can
therefore diverge toward zero rates. In the bounded unpenalized analysis, these
effects are set to their monotone-likelihood lower bound; the constant-rate
model has the best held-out score. This result and its dependence on boundary
treatment make unrestricted MLE a poor basis for a stable full-context comparison.
We retain ridge weight 1 on non-intercept baseline coefficients for that purpose;
kernel parameters are not penalized. The same five grouped outer folds are used,
with all kernel parameters fitted using only the corresponding training runs.

Among the newly fitted regularized models, exponential history has the best
held-out log likelihood by point estimate. Its advantage over free-exponent
power history is only EXP_POWER nats per 1,000 decisions [EXP_POWER_CI],
and over jointly fitted gamma run frailty is EXP_FRAILTY [EXP_FRAILTY_CI].
Thus neither a power-law shape nor a unique event-triggering mechanism is
established by these comparisons.

In the all-data bounded ML fit, the exponential decay is DECAY per decision,
with first-lag amplitude AMPLITUDE. The free power fit reaches the exponent
bound $q=100$ with scale SCALE. This is an exponential limit:
$(1+x/c)^{-q}\to\exp(-dx)$ when $q/c\to d$ and $q,c\to\infty$.
Profiling $q$ from 1.01 to 1000 while reoptimizing scale, amplitude and baseline
changes the unpenalized log likelihood by at most PROFILE nats. This broad,
flat profile does not identify a specific exponent or justify a precise
power-law interpretation. A power-law kernel remains an illustrative persistence
assumption for the control experiments; an exponential-kernel sensitivity check
would test whether their supervision conclusions depend on that assumption.
'''
replacements={'EXP_POWER':f'{c["per1000"]:.2f}','EXP_POWER_CI':f'{c["scenario_bootstrap95"][0]:.3f}, {c["scenario_bootstrap95"][1]:.3f}',
 'EXP_FRAILTY':f'{fr["per1000"]:.2f}','EXP_FRAILTY_CI':f'{fr["scenario_bootstrap95"][0]:.2f}, {fr["scenario_bootstrap95"][1]:.2f}',
 'DECAY':f'{ex["decay"]:.3f}','AMPLITUDE':f'{ex["first_lag_amplitude"]:.3f}','SCALE':f'{po["scale"]:.2f}','PROFILE':f'{summary["profile_max_objective_loss"]["mle"]:.2f}'}
for k in sorted(replacements,key=len,reverse=True):tex=tex.replace(k,replacements[k])
(ROOT/'paper_kernel_insert.tex').write_text(tex)
print(json.dumps({'best_regularized_heldout':summary['ridge_best_heldout'],'best_bounded_unpenalized_heldout':summary['bounded_mle_best_heldout'],'regularized_kernel_contrasts':contrasts['ridge'],'power_profile_max_loss':summary['profile_max_objective_loss']},indent=2))
