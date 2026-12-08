# Comparative study using the original experiment protocol

Open **Matched Protocol Comparative Analysis.ipynb**, select **Cascade AI (torch-gpu)**,
then **Run All**. The defaults are ready to use. The delivered notebook has no
executed cells: profiling, training and final evaluation start only when you run it.

The workflow reuses the original frozen Hawkes-PPO baseline and trains the other
12 configurations from fresh weights. It never overwrites the original experiment,
its checkpoint, or previous coarse-grid study outputs. New outputs are saved in
`detailed_analysis/matched_protocol_study`; paper tables and figures are in that
directory's `paper_exports` subfolder.

## Fixed scientific protocol

| Setting | Value |
|---|---:|
| Solver | Hawkes-PPO, history filters enabled |
| Training seed | 1 |
| Simulation microstep | 0.01 |
| Decision interval | 0.05 |
| Project horizon | 8 |
| Transitions per new fit | 15,728,640 |
| Parallel environments per fit | 1,024 |
| Rollout decisions per environment | 32 |
| PPO rollout/update cycles | 480 |
| Optimization epochs per cycle | 4 |
| Training minibatch | 4,096 |
| Initial actor/critic learning rates | 0.0003 / 0.0005 |
| Learning-rate decay starts | 3,932,160 transitions |
| Learning-rate decay ends | 11,796,480 transitions |
| Development evaluation interval | 786,432 transitions |
| PRM proposal slots | 10 |
| Final evaluation | One batch of 4,096 paths per starting regime |
| Final evaluation seed | 783000000 |
| Final evaluation matrix precision | Full float32 (TF32 disabled), matching archived paths |

Remaining settings, architecture, balanced starts and checkpoint selection match
the original native PPO configuration. Each changed fit completes the full budget.
The selected checkpoint maximizes the original equally weighted AI/Human
development objective and may precede the last update. Development stabilization
is reported as a diagnostic; the fixed budget does not guarantee convergence.

A transition is one environment advancing by one decision interval. At these
settings a complete project needs 160 decision transitions and 800 simulation
microsteps. A cycle collects 1,024 × 32 = 32,768 transitions. Optimization epochs
reuse those samples without increasing the transition count.

Final evaluation explicitly disables TF32, matching the archived baseline. Training and concurrency profiling retain the original native trainer's TF32 setting. This distinction is recorded in evaluation receipts.

The baseline reuses `checkpoints/rl/ppo_on_seed1_best.pt`. It is evaluated with rich
event and cost logging under the original random-stream layout; agreement with the
original saved path results is checked. It does not use the different baseline
from the earlier coarse-grid comparative study.

## Automatic GPU concurrency

The default notebook controls are:

```python
MAX_PARALLEL = "auto"
MAX_AUTO_JOBS = 12
PROFILE_ROLLOUTS = 8
```

The profiler tests independent process counts 1, 2, 4, 6, 8, 10 and 12, within the
configured cap and available memory. Selection uses aggregate training throughput;
the largest worker count need not be fastest. It uses the original training
shapes, not larger batches or altered hyperparameters. Profiling runs are separate
from the 12 scientific fits. GPU usage should be read from the saved NVIDIA
telemetry or a compute graph rather than Task Manager's default 3D graph.

Each training process uses one CPU math thread. Process isolation keeps scenario
settings and random states separate. Final evaluation runs one configuration at
a time to bound the RAM needed for detailed fine-grid trajectories. This may leave
GPU capacity available during evaluation and report generation.

After a code update, use **Restart Kernel**, then **Run All**, so the notebook loads the updated runner.

## Restarting and inspecting progress

Progress, receipts, per-run logs, profiling results and validation checks are saved
under the new study folder. The notebook displays study status before and after
the long-running cell. Rerunning skips completed, compatible fits and evaluations.
A completed fit can be reused when only its evaluation is missing.

**An incomplete fit restarts from fresh seed-1 weights.** This runner does not
claim exact optimizer or simulator-state resume. Keep the default settings when
restarting. Source/configuration signatures prevent silently mixing incompatible
outputs. Do not launch a second copy of the same study while one is still running.

To inspect saved status without launching training:

```python
from detailed_analysis import matched_study as study
display(study.study_status())
```

After the study completes, regenerate saved-path reports without retraining:

```python
study.build_reports()
```

## Reading the reports

The notebook displays a compact main table, appendix confidence intervals with
means above intervals, parameter-response figures, crossed robustness comparisons,
event-aligned supervision, objective decomposition and training diagnostics. It
loads only this study's outputs. Save the notebook after Run All to retain all
displayed outputs.

All 90% intervals are evaluation-path Monte Carlo intervals conditional on one
selected policy per configuration, not uncertainty across training seeds. Event
alignment is descriptive. Pooled conditional effort divides total Human effort
exposure by total Human time. Burst probability is the share of paths with at least
three combined incidents in a closed one-unit sliding window. Cost coefficients
change the objective valuation, so objective levels across different costs do not
rank policy quality under a common criterion. Generated interpretations use the
new data; earlier conclusions are not carried over automatically.
