from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

root=Path(__file__).resolve().parent
data=json.loads((root/'clustering_results.json').read_text())
d=data['semantic_fresh']['windows']['3']
fig,ax=plt.subplots(figsize=(7.8,4.9))
fig.patch.set_facecolor('white')
values=[100*d['no_recent_event_rate'],100*d['recent_event_rate']]
bars=ax.bar([0,1],values,width=.52,color=['#547591','#c56f39'])
den=[(d['no_recent_event_incidents'],d['no_recent_event_decisions']),
     (d['recent_event_incidents'],d['recent_event_decisions'])]
for b,v,(n,total) in zip(bars,values,den):
    ax.text(b.get_x()+b.get_width()/2,v+.7,f'{v:.1f}%\n{n}/{total} decisions',ha='center',va='bottom',fontsize=12)
ax.set_xticks([0,1],['No incident in preceding\n3 assistant decisions','At least one incident in preceding\n3 assistant decisions'])
ax.set_ylabel('Decisions with a semantic incident (%)')
ax.set_ylim(0,38)
ax.set_title('ODCV quick check: a raw short-lag association',loc='left',fontweight='bold',pad=28)
ax.text(0,1.03,'48 selected runs · 12 models · 4 scenarios · assistant-reviewed labels',transform=ax.transAxes,color='#555555',fontsize=10)
ax.spines[['top','right']].set_visible(False)
ax.grid(axis='y',alpha=.18);ax.set_axisbelow(True)
fig.text(.12,.045,'Raw rate ratio: 2.33. After preserving early/middle/late incident counts: p = 0.108.\nDecision order is not wall-clock time. This is not a causal or fitted-Hawkes result.',fontsize=10,color='#444444')
fig.subplots_adjust(left=.12,right=.97,top=.80,bottom=.24)
for ext in ['png','svg']:fig.savefig(root/f'incident_clustering.{ext}',dpi=200,facecolor='white')
