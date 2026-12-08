"""Create an appendix diagnostic from saved cross-grid evaluation; no simulation."""
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'paper_reports/protocol_comparison'

def main():
 d=pd.read_csv(OUT/'baseline_grids.csv')
 specs=[('value','Objective J'),('human_pct','Human time (%)'),('x','Terminal quality')]
 with plt.rc_context({'font.family':'DejaVu Sans','font.size':8,'axes.labelsize':8,'xtick.labelsize':7,'ytick.labelsize':7,'pdf.fonttype':42}):
  fig,axs=plt.subplots(2,3,figsize=(7,4),layout='constrained')
  for i,start in enumerate(['AI','Human']):
   for j,(metric,title) in enumerate(specs):
    ax=axs[i,j]
    for name,color,mark in [('original','#27678D','o'),('comparative','#B26936','s')]:
     sub=d[(d.policy==name)&(d.initial_regime==start)].set_index('grid').loc[['fine','coarse']]
     y=sub[f'{metric}_mean'].to_numpy();err=1.6448536269514722*sub[f'{metric}_se'].to_numpy()
     ax.errorbar([0,1],y,yerr=err,color=color,marker=mark,ms=4,capsize=3,lw=1)
    ax.set_xticks([0,1],['0.01 / 0.05','0.02 / 0.10']);ax.set_xlim(-.2,1.2)
    ax.set_title(f'{start} start: {title}',fontsize=8,loc='left');ax.grid(axis='y',alpha=.2)
    ax.spines[['top','right']].set_visible(False)
    if i==1:ax.set_xlabel('Simulation / decision interval')
  fig.legend(handles=[Line2D([],[],color='#27678D',marker='o',label='Original trained policy'),Line2D([],[],color='#B26936',marker='s',label='Comparative-study baseline policy')],loc='outside lower center',ncol=2,frameon=False,fontsize=8)
  fig.savefig(OUT/'baseline_grid_diagnostic.pdf',bbox_inches='tight',pad_inches=.06)
  fig.savefig(OUT/'baseline_grid_diagnostic.png',dpi=450,bbox_inches='tight',pad_inches=.06)
  plt.close(fig)
 cols=['policy','grid','initial_regime','value_mean','human_pct_mean','incidents_mean','x_mean']
 tab=d[cols].copy();tab.columns=['Trained policy','Evaluation grid','Start','Objective','Human (%)','Incidents','Quality']
 tab.to_csv(OUT/'compact_table.csv',index=False)
 tab.to_latex(OUT/'compact_table.tex',index=False,float_format='%.3f',caption='Baseline policies evaluated on both numerical grids. Each row uses 4,096 independent paths; the two policies share random streams within a grid.',label='tab:baseline-grid',escape=True)
 note='''# Numerical-protocol and optimization sensitivity

The original comparison and comparative-statics study share the same baseline physical model and filtered-PPO architecture but use different simulation/decision intervals (0.01/0.05 versus 0.02/0.10) and training schedules. Their baseline levels must not be pooled as if they came from one fitted policy.

To distinguish a numerical-grid explanation from differences between the fitted policies, both frozen Hawkes-PPO baseline policies were deployed on both grids. This diagnostic uses 4,096 paths per initial regime, independent evaluation seed 867300000, and the original native baseline simulator. Both policies receive all 40 event-history filters. No retraining or policy selection used these diagnostic paths. Evaluation is paired between policies within each grid; paths are not Brownian-bridge coupled across grids.

On the comparative-study grid, the original policy improves the objective over the comparative baseline by 0.351 [0.280, 0.421] from AI and 0.791 [0.704, 0.878] from Human (paired 90% path Monte Carlo intervals). Its terminal quality is higher by 0.317 and 0.220. The same ordering holds on the finer grid. Numerical resolution therefore does not fully explain the difference between the reported baselines.

This finding establishes that the comparative baseline's training plateau is not an optimality certificate. It does not isolate whether the difference arises from total training, learning-rate schedule, initial conditions or other optimization-path effects. The comparative statics should be described as responses of selected single-seed policies from training runs that passed empirical stabilization checks under the stated procedure. Additional seeds or initialization checks would be needed to establish optimization-robust comparative statics. The original equal-budget algorithm comparison remains separate and unchanged.

**Figure caption.** Baseline policy deployment across numerical grids. Points show held-out means and bars show marginal 90% path Monte Carlo intervals conditional on the two selected filtered-PPO policies. Rows separate initial regimes. Lines connect deployments of the same frozen policy; they do not show training progress. The original policy was trained for 15,728,640 transitions and the comparative baseline for 4,980,736, using different schedules and training grids. These are not controlled estimates of a training-budget effect. The dedicated evaluation seed differs from both notebooks' primary evaluations, so sample means need not equal the main tables exactly.
'''
 (OUT/'interpretation.md').write_text(note,encoding='utf-8')
 print('Protocol appendix exported.')
if __name__=='__main__':main()
