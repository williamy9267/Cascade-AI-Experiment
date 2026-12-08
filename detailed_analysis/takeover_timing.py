"""Descriptive baseline takeover timing from saved evaluation event records only.

No policy training or trajectory simulation is performed. Every actual takeover
is counted, including those without a preceding incident (infinite incident lag).
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
THRESHOLDS = (.1, .5, 1.)


def _sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def _extract(trace_path):
    with np.load(trace_path,allow_pickle=False) as z:
        times=np.asarray(z['event_time'],dtype=np.float64)
        paths=np.asarray(z['event_path'],dtype=np.int64)
        kinds=np.asarray(z['event_kind'],dtype=np.int8)
        n_paths=int(z['I'].shape[1])
    if times.ndim!=1 or paths.shape!=times.shape or kinds.shape!=times.shape:
        raise ValueError('Sparse event arrays must have matching one-dimensional shapes')
    if not np.isfinite(times).all() or np.any(paths<0) or np.any(paths>=n_paths):
        raise ValueError('Invalid recorded event timestamps or path identifiers')
    incident=kinds<2
    takeover=kinds==2
    incident_order=np.lexsort((times[incident],paths[incident]))
    takeover_order=np.lexsort((times[takeover],paths[takeover]))
    incident_times,incident_paths=times[incident][incident_order],paths[incident][incident_order]
    takeover_times,takeover_paths=times[takeover][takeover_order],paths[takeover][takeover_order]
    incident_cuts=np.searchsorted(incident_paths,np.arange(n_paths+1))
    takeover_cuts=np.searchsorted(takeover_paths,np.arange(n_paths+1))
    pieces=[]
    per_path=[]
    for path in range(n_paths):
        history=incident_times[incident_cuts[path]:incident_cuts[path+1]]
        takeovers=takeover_times[takeover_cuts[path]:takeover_cuts[path+1]]
        previous=np.searchsorted(history,takeovers,side='right')-1
        lag=np.full(len(takeovers),np.inf,dtype=np.float64)
        valid=previous>=0
        lag[valid]=takeovers[valid]-history[previous[valid]]
        if np.any(lag<0):
            raise AssertionError('Incident lag cannot be negative')
        pieces.append(lag)
        row=dict(path=path,takeovers=len(lag),no_prior_incident=int((~valid).sum()))
        for threshold,suffix in zip(THRESHOLDS,('0_1','0_5','1_0')):
            row['takeovers_within_'+suffix]=int((lag<=threshold).sum())
        per_path.append(row)
    lags=np.concatenate(pieces) if pieces else np.empty(0,dtype=np.float64)
    if len(lags)!=int(takeover.sum()):
        raise AssertionError('Every recorded takeover must enter the denominator')
    return lags,pd.DataFrame(per_path),n_paths


def _atomic_csv(frame,path):
    temporary=path.with_suffix('.tmp')
    frame.to_csv(temporary,index=False,float_format='%.17g')
    temporary.replace(path)


def build(root=ROOT/'continuation_study',pilot_root=ROOT/'fast_study'):
    """Build aggregate/per-path timing CSVs, a descriptive CDF, and metadata."""
    root,pilot_root=Path(root).resolve(),Path(pilot_root).resolve()
    destination=root/'reports'
    destination.mkdir(parents=True,exist_ok=True)
    rows=[]
    per_path_frames=[]
    curves={}
    inputs=[]
    for phase,source_root in (('pilot',pilot_root),('continued',root)):
        for start in ('AI','Human'):
            trace_path=source_root/'runs'/'baseline'/'evaluation'/f'{start}_trace.npz'
            lags,per_path,n_paths=_extract(trace_path)
            total=len(lags)
            missing=int(np.isinf(lags).sum())
            row=dict(phase=phase,initial_regime=start,paths=n_paths,takeovers=total,
                     paths_with_takeovers=int((per_path['takeovers']>0).sum()),
                     no_prior_incident=missing,
                     fraction_no_prior_incident=missing/total if total else np.nan)
            for threshold,suffix in zip(THRESHOLDS,('0_1','0_5','1_0')):
                count=int((lags<=threshold).sum())
                row['takeovers_within_'+suffix]=count
                row['fraction_within_'+suffix]=count/total if total else np.nan
            rows.append(row)
            per_path.insert(0,'initial_regime',start)
            per_path.insert(0,'phase',phase)
            per_path_frames.append(per_path)
            curves[(phase,start)]=lags
            inputs.append(dict(phase=phase,initial_regime=start,trace_file=str(trace_path),
                               sha256=_sha(trace_path),paths=n_paths,takeovers=total,
                               paths_with_multiple_takeovers=int((per_path['takeovers']>1).sum()),
                               maximum_takeovers_on_one_path=int(per_path['takeovers'].max())))
    table=pd.DataFrame(rows)
    per_path_table=pd.concat(per_path_frames,ignore_index=True)
    summary_path=destination/'takeover_incident_timing.csv'
    path_path=destination/'takeover_incident_timing_per_path.csv'
    _atomic_csv(table,summary_path)
    _atomic_csv(per_path_table,path_path)

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter
    colors={'AI':'#276baa','Human':'#c86b2b'}
    grid=np.linspace(0,2,401)
    fig,ax=plt.subplots(figsize=(8,4.9))
    for phase in ('continued','pilot'):
        for start in ('AI','Human'):
            lags=curves[(phase,start)]
            if not len(lags):
                continue
            cdf=np.searchsorted(np.sort(lags),grid,side='right')/len(lags)
            ax.plot(grid,cdf,color=colors[start],linestyle='-' if phase=='continued' else '--',
                    linewidth=2.1,label=f'{phase.title()} / {start} start')
    ax.set(xlim=(0,2),ylim=(0,1),xlabel='Time since the most recent incident',
           ylabel='Share of all takeovers within this time',title='Baseline takeover timing after incidents')
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.grid(alpha=.22)
    ax.spines[['top','right']].set_visible(False)
    ax.legend(frameon=False,ncol=2,loc='lower right',fontsize=9)
    fig.text(.10,.035,'All takeovers are included; those without an earlier incident have infinite lag.\n'
             'Descriptive curves; repeated events within a trajectory are dependent.',fontsize=8,color='#444444')
    fig.tight_layout(rect=(0,.12,1,1))
    figure_path=destination/'takeover_incident_timing.png'
    temporary=figure_path.with_suffix('.tmp')
    fig.savefig(temporary,format='png',dpi=170,bbox_inches='tight')
    plt.close(fig)
    temporary.replace(figure_path)

    metadata=dict(status='complete',scenario='baseline',inputs=inputs,
        calculation='For every event_kind=2 takeover, subtract the latest event_kind=0 or 1 incident time on the same path at or before that takeover.',
        timestamp_convention='Uses saved sparse event_time: accepted incident times and the effective microstep endpoint for regime switches. No dense-bin interpolation or new simulation.',
        denominator='All actual takeovers in the full evaluation horizon, including infinite lags when no prior incident exists. Takeovers, not paths, are equally weighted in aggregate fractions and curves.',
        thresholds=list(THRESHOLDS),threshold_comparison='Recorded float64-converted timestamps; inclusive lag <= threshold; no rounding or tolerance added.',
        cdf=dict(minimum_lag=0,maximum_lag=2,grid_points=len(grid),infinite_lags_retained_in_denominator=True),
        event_dependence='Multiple takeovers on a path are dependent; the path is the appropriate cluster unit for any future uncertainty calculation.',
        uncertainty='No independence-based confidence intervals are shown. These summaries are descriptive and do not establish a causal effect of incidents or intervention.',
        comparison='Both phases use their saved baseline evaluation trajectories. Policies affect event histories, so the sets and numbers of takeovers differ across phases.',
        artifacts=dict(summary_csv=str(summary_path),per_path_csv=str(path_path),figure=str(figure_path)),
        per_path_columns='Counts for every evaluated path, including zero-takeover paths, permit later path-clustered analysis without treating events as independent.')
    metadata_path=destination/'takeover_incident_timing_metadata.json'
    temporary=metadata_path.with_suffix('.tmp')
    temporary.write_text(json.dumps(metadata,indent=2,allow_nan=False),encoding='utf-8')
    temporary.replace(metadata_path)
    return dict(summary_csv=str(summary_path),per_path_csv=str(path_path),figure=str(figure_path),
                metadata=str(metadata_path),summary=table.to_dict(orient='records'))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=ROOT/'continuation_study')
    parser.add_argument('--pilot-root',type=Path,default=ROOT/'fast_study')
    args=parser.parse_args()
    print(json.dumps(build(args.root,args.pilot_root),indent=2))


if __name__=='__main__':
    main()
