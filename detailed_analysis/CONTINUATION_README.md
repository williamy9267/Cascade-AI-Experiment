# Extended filtered Hawkes-PPO study

Open **Extended Oversight Analysis.ipynb** to inspect the saved results. Its
default is read-only; running its cells does not retrain the policies. The
original executed notebook and `fast_study` results remain available.

The continuation uses the same Gaussian regime-specific PPO networks, 40 public
incident-history filters, balanced starts, rollout/minibatch/epoch settings,
reward, and physical Hawkes model. `filters=True` is required. The baseline
intensity remains independent of effort; effort changes excitation only.

Simulation step 0.02 and decision interval 0.1 are unchanged. The increased
optimization step is a learning-rate restart from the pilot's decayed rate.
Actor/critic rates restart at 0.0003/0.0005, with a slower decay. Networks, Adam
states and global random-generator states are restored. All configurations
start new balanced episodes on a fresh reproducible simulation stream: the old
checkpoints did not store the private physical filter bank used for changed
timescales, so this is not an exact uninterrupted simulation resume. New
checkpoints retain that private state and document the reset.

Each configuration continues from 1,048,576 cumulative transitions toward an
initial target of 3,145,728. Cases that have not stabilized extend to a cap of
5,242,880. The extension restarts actor/critic rates at 0.0001/0.0002 before
decaying them again. Five isolated workers use the measured GPU concurrency from
the pilot study. Each configuration still has only one training seed.

Development evaluations use 1,024 common-random-number paths per starting
regime every 131,072 transitions. Stopping requires two successive (overlapping)
five-check windows satisfying all these maximum-minus-minimum ranges:

| Development quantity | Required range |
|---|---:|
| Equal-weight objective | < 0.15 |
| Objective separately for each starting regime | < 0.20 |
| Human time fraction, each start | < 0.02 |
| Conditional pooled Human effort, each start | < 0.02 |
| Switches per path, each start | < 0.10 |
| Combined incident count per path, each start | < 0.15 |
| Terminal quality, each start | < 0.03 |

Stopping is eligible after 2,621,440 transitions in the first stage, and after
4,718,592 in the extension. Windows need five continuation checks with behavioral
measurements. These are empirical stabilization tolerances, not proof of
optimality or statistical equivalence; overlapping windows are not independent
confirmations. Small effects below these tolerances remain optimization-sensitive.

The selected checkpoint maximizes the equal-weight AI/Human development
objective, including the pilot's best checkpoint. Evaluation uses 4,096 paths
per starting regime and the pilot's held-out random streams, allowing paired
comparisons. These paths are not used for optimization, selection, or stopping.
Intervals represent conditional path Monte Carlo uncertainty, not seed variance.

Outputs are in `continuation_study`. Besides the original comparative-statistics
reports, its reports folder includes `convergence_summary.csv`,
`training_progress.png`, `pilot_comparison.csv`, and
`paired_objective_improvement.csv`. Metadata distinguishes each configuration's
budget ceiling, completed transitions, and selected-checkpoint transitions.

To run explicitly from the repository root:

```powershell
& 'C:\Users\William\miniconda3\envs\torch-gpu\python.exe' -m detailed_analysis.continuation run
```

To rebuild reports from completed runs without training, use the same command
with `report` in place of `run`. An interrupted run can continue from its latest
saved checkpoint, using the documented new-episode reset strategy.

## Bounded finishing stage

If residual drift remains at the initial 5,242,880 ceiling, a separate finishing stage can add at most 1,048,576 transitions (new ceiling 6,291,456). It retains the final actor/critic learning rates of 0.00001/0.00002 and all the same stopping tolerances. This adaptive extension is recorded separately in `finishing_settings.json`; the criteria are not relaxed. Only unresolved configurations receive it, after the main study completes. Cases still failing at its ceiling remain labeled as not stabilized.

## Residual confirmation and actual endpoint

The bounded third stage was used for the timescale tau = 2 and high-excitation / low-Human-cost configurations. Only the latter required a residual confirmation stage, retaining constant actor/critic rates 0.00001/0.00002 and the same objective and behavioral tolerances. Its allowed cumulative ceiling was 8,388,608, but it stopped at **6,422,528 transitions**: one further scheduled development interval of 131,072 after 6,291,456 confirmed the second passing window. The full ceiling was not used. All 13 trajectories met the empirical stabilization diagnostic; this is not a claim of global optimality or independent statistical confirmation from the overlapping windows. The notebook displays saved residual terminal-quality drift and selection-sensitivity diagnostics when available.
