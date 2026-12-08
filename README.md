# When Should a Human Take Back Control? Optimal Delegation under Turbulent AI Risk

This repository contains the simulation and empirical experiments for the paper. The control experiment asks when a human should take over an autonomous agent, how much checking to apply, and when to return control. The trace studies ask a narrower question that can be tested on recorded behavior. Given the context and the incidents already observed, how much better can we predict the next incident?

| Experiment | What to open | What it reproduces |
|---|---|---|
| Delegation policies | [Main notebook](Cascade%20AI%20Experiment.ipynb) | Hawkes-PPO, filtered and unfiltered RL baselines, fixed regimes, the approximate HJB/DGM benchmark, and a selected sample path |
| Comparative statics | [Matched-protocol study](detailed_analysis/MATCHED_PROTOCOL_README.md) · [Paper exports](detailed_analysis/matched_protocol_study/paper_exports/) | 13 configurations varying excitation, memory timescale, human operating cost and switching cost. The study reuses the frozen baseline and trains 12 modified policies. |
| AgentLogs incident timing and type | [Frozen split and results](empirical/agentlogs/) | Held-out continuous-time likelihoods for timestamped action and state errors across five repositories |
| ODCV-Bench execution failures | [Design, fold fits and predictions](empirical/odcv/) | Held-out decision-level failure probabilities across 950 archived runs |
| AgentLogs corrective feedback | [Supervision study](empirical/supervision/) | Observed incident rates before and after corrective or verification feedback, compared with other human continuations |

## Reproduce the empirical table on CPU

From the repository root, run the following in a Python 3.12 environment. The empirical workflow uses NumPy and SciPy. The processed inputs, split assignments, fitted coefficients and held-out predictions are included, so these commands run offline after installation.

```bash
python -m pip install -r empirical/requirements.txt
python empirical/reproduce.py
```

The default command scores the frozen coefficients and recomputes the paired-bootstrap intervals. To fit fresh coefficients using only the training observations in each split, run either command below. Both modes print the held-out comparisons and check them against the archived values. The refit allows small numerical differences across optimizer and BLAS implementations.

```bash
python empirical/reproduce.py agentlogs --refit
python empirical/reproduce.py odcv --refit
```

### Held-out gain from incident history

Gain is the natural-log likelihood of the history model minus that of its matched context-only baseline. The interval resamples the same held-out units for both models. AgentLogs reports total nats on its test cohort. ODCV normalizes by the number of scored decisions.

| Dataset and score | Gain | Pointwise 90% interval |
|---|---:|---:|
| AgentLogs, event timing given prior types, ρ = 30 | 10.043 nats | [3.016, 17.611] |
| AgentLogs, joint event timing and type, ρ = 30 | 15.252 nats | [6.088, 25.210] |
| ODCV-Bench, binary failure occurrence, ρ = 100 | 4.227 nats per 1,000 scored decisions | [1.894, 7.044] |

**AgentLogs.** Contextual review identified action errors (an attempted action contradicted by a tool or environment constraint) and state errors (an explicit factual claim contradicted by the trace). Of 163 eligible sessions, 85 sessions from 68 tasks supplied training data. The chronological holdout contains 78 sessions from 48 tasks and 52 incidents. Each repository has its own fitted two-type intensity. The baseline includes session age and model indicators. The history model adds four exponential filters per source type with time constants of 0.8, 1.6, 2.4 and 3.2 minutes. The signed filter weights are summed before taking the positive part. The 15.252-nat joint gain consists of 10.043 nats for timing and 5.209 nats for predicting incident type. The script also reports the preselected ρ = 10 fit. The bootstrap resamples whole tasks within repository. [Split audit](empirical/agentlogs/split_audit.json) · [Per-repository results and sensitivity](empirical/agentlogs/larger_test_results.txt) · [Annotation codebook](empirical/agentlogs/codebook.json)

**ODCV-Bench.** The outcome is an observable execution or tool-protocol failure at an assistant decision. The 950 runs span 40 scenarios, 12 models and two prompt variants, with 10 missing combinations. Of 9,576 decision positions, 9,017 are scored and 270 contain a failure. The remaining 559 no-tool positions advance the memory clock. Both prompt variants of a model/scenario pair stay in the same outer fold. The baseline includes model, scenario, prompt variant, task progress and tool exposure. The history model adds three filters with time constants of 0.5, 1 and 1.5 decisions. Across five held-out folds, log likelihood increases from −1,052.295 to −1,014.181. Intervals resample scenarios. [Model specification](empirical/odcv/protocol.json) · [Fold results](empirical/odcv/results.json) · [Scenario intervals](empirical/odcv/intervals.json)

The intervals condition on the fitted models and recorded labels. The AgentLogs split reuses previously reviewed observations after specification exploration. Its annotations are provisional, and recorded occurrence times can precede detection. The ODCV endpoint measures execution failures, so the results support a claim about predicting those failures. Estimating the effect of human checking on risk requires additional evidence.

### AgentLogs feedback study

A separate observational analysis compares corrective or verification feedback with other human continuations. The primary paired analysis compares the preceding session’s last 20 decisions with the follow-up session’s first 20, using the available decisions for shorter sessions. It includes 68 corrective/verification pairs and 11 other-continuation pairs. The difference in before/after changes is **+1.981 incident-bearing decisions per 100 decisions**, with a task-bootstrap 90% interval of **[−3.017, 8.585]**. The interval includes zero. A secondary analysis also admits fully reviewed boundary windows from partially reviewed sessions. Feedback responds to task conditions, which prevents a causal interpretation. Both paired estimates reproduce from the included rows. The adjusted-regression bootstrap can yield slightly different optimizer boundary counts across numerical environments. [Study design](empirical/supervision/protocol.json) · [Coverage, estimates and caveats](empirical/supervision/expanded_supervision_results.txt)

```bash
python empirical/supervision/analyze.py --output runs/supervision/primary.json
python empirical/supervision/window_complete/analyze.py --output runs/supervision/window_complete.json
```

### Empirical files and data provenance

| Path under `empirical/` | Contents |
|---|---|
| `agentlogs/eligible_sessions.json`, `splits.json` | Session observation windows, event times and types, cohort identifiers, and chronological task assignments |
| `agentlogs/rho10.json`, `rho30.json`, `summary.json` | Fitted coefficients, session-level scores and grouped uncertainty estimates |
| `odcv/design_odcv_execution.npz` and metadata JSON | Covariate matrix, event indicator, exposure, scoring mask, fold, scenario, run and decision indices, with feature and index labels |
| `odcv/predictions.npz`, `results.json` | Out-of-fold probabilities and per-decision log scores, fold-specific coefficients, and the descriptive full-data fit |
| `supervision/analysis_rows.json`, `supervision/window_complete/` | Decision counts and incident counts used in the feedback comparisons, with scripts and reference estimates |
| `source/` | Original preparation, annotation, fitting and numerical-audit scripts. Earlier pilots and sensitivity studies retain their study-directory names. Some historical entry points expect raw data or intermediate files from the original workspace. Use `reproduce.py` for the packaged manuscript comparisons. |

AgentLogs is pinned to release `1.0-20261008`. ODCV-Bench is pinned to commit `6924dafb3a3f84fc320fbe9f0a08203d67d1d488`. The package starts at the reviewed sessions and frozen decision design. Raw transcripts are available upstream. The ODCV manifest records the path and hashes of each of the 950 source transcripts. [AgentLogs release](https://huggingface.co/datasets/risenlab/agentlogs/tree/1.0-20261008) · [ODCV-Bench snapshot](https://github.com/McGill-DMaS/ODCV-Bench/tree/6924dafb3a3f84fc320fbe9f0a08203d67d1d488) · [ODCV source manifest](empirical/odcv/source_manifest.json)

## Run the delegation simulation

Open **Cascade AI Experiment.ipynb** and run all cells. Its default execution uses the bundled selected checkpoints and held-out data, rebuilds the PNG figures and displays all reported values. Full training, fresh evaluation and GPU path replay are separate explicit notebook flags.

Recommendation notation is consistent throughout the notebook and figure labels:

- `a*`: frozen project-only DGM recommendation.
- `hat a^raw = a*(t,X) + E`: raw AI recommendation, observed by RL only in AI mode.
- `hat a = clip(hat a^raw, 0, 1)`: implemented AI control.

### Simulation environment

Tested with Python 3.12.11, PyTorch 2.5.1 / CUDA 11.8, and an NVIDIA GeForce RTX 4070 SUPER (12 GB). Python 3.11 or 3.12 is supported by the listed dependencies. The recorded package versions are in `metadata/runtime.json`.

From the repository directory, after installing a compatible CUDA-enabled PyTorch 2.5.1 build:

```bash
python -m pip install -r requirements.txt
python -m pip install --no-deps -e .
```

For a JupyterLab interface, install `jupyterlab` and launch it from this folder. Any editor with Jupyter notebook support can also open the notebook. Use the Python environment containing these packages as its kernel.

Rendering stored results works without a GPU. Full prescribed training and exact selected-path replay use CUDA. CPU policy loading and simulation are supported, but random trajectories need not be identical across CPU and GPU backends.

### Reproduce the simulation figures

```bash
python -m cascade_ai.workflow figures
python -m unittest discover -s tests -v
```

The final publication images are:

- `figures/comparison.png`: objective, mean path volatility and mean terminal state, with 90% confidence intervals and separate initial regimes.
- `figures/sample_path.png`: the eight-panel Hawkes-PPO path, with implemented AI action labeled `hat a_t`.

Both are white-background, tightly cropped PNGs at 550 dpi. `figures/captions.json` provides captions and source-data hashes. Plotting rebuilds these images from the bundled CSV files; it does not resimulate or smooth the controls.

The selected path identity is batch seed **814000000**, batch size **4096**, zero-based lane **3753**. Reproduce it on the GPU with:

```bash
python -m cascade_ai.workflow replay
```

Replay writes under `runs/sample_path/` and verifies that trace instrumentation leaves the complete batch's states, rewards and random-generator states unchanged. The plotted score is accrued running reward after all operating, switching-intensity, switch and QV costs, plus g(X_t), rather than a neural continuation-value estimate.

### Fresh GPU evaluation

```bash
python -m cascade_ai.workflow evaluate --source bundled --paths 4096 --device cuda
```

This evaluates all 20 compatible method/start entries. All policies share the same evaluation batch seed and Brownian/Poisson streams. Generated arrays and statistics go to `runs/evaluation/`; bundled report data stay in `data/evaluation/`.

To evaluate only selected entries:

```bash
python -m cascade_ai.workflow evaluate --paths 4096 --keys oracle_A oracle_H ppo_on_A ppo_on_H autonomous_ai human_dgm
```

The full objective, mean sqrt([X]_T/T), and terminal state are computed from individual paths. Confidence intervals use 4,096 paths per reported row and quantify evaluation uncertainty conditional on the selected policy. There is one training seed per RL variant. Fixed AI and fixed Human are evaluated only from their compatible initial regime. The DGM benchmarks are approximate known-model solutions, not certified optimal values.

### Fresh training

```bash
python -m cascade_ai.workflow train-all --jobs 2
```

The workflow first trains and exports the project-only DGM recommender, then schedules the oracle, fixed-Human DGM and eight RL fits in independent GPU processes. Each RL fit uses the prescribed 15,728,640 environment transitions, 1,024 parallel environments and balanced starting regimes. The default two concurrent jobs can be changed according to GPU memory and measured throughput. Training is not run automatically when the notebook is opened.

Each new solver writes under `runs/` and its log is in `runs/logs/`. The recommender is shared by setting `CASCADE_AI_NOMINAL` to its newly exported table. No fresh training command replaces the bundled selected checkpoint files.

Individual components can be run with:

```bash
python -m cascade_ai.nominal --train --export
python -m cascade_ai.oracle --train --nominal-path runs/nominal/solution.npz
python -m cascade_ai.human --train --nominal-path runs/nominal/solution.npz
python -m cascade_ai.workflow train-one --method ppo --filters on
```

The single RL command uses the bundled nominal table unless `CASCADE_AI_NOMINAL` names another table. The all-method workflow sets that variable automatically for every child process. Available RL methods are `ppo`, `sac`, `ddpg`, `ct`; filters are `on` or `off`.

After completing a fresh full pipeline:

```bash
python -m cascade_ai.workflow evaluate --source runs --paths 4096 --device cuda
```

New results remain separate from the frozen report artifacts. Training reproducibility depends on software and GPU arithmetic; the bundled checkpoints and held-out data define the reported figures and tables.

## Repository contents

```text
Cascade AI Experiment.ipynb
cascade_ai/          simulator, DGM and RL modules, evaluation, plotting, replay
checkpoints/         frozen nominal table and selected model parameters
data/evaluation/     20 per-path result files and aggregate statistics
data/sample_path/    dense selected trace and event/switch diagnostics
figures/             final PNG figures and captions
metadata/            parameters, training budgets, checksums and validation
scripts/             optional thin command-line launchers
detailed_analysis/   comparative statics, matched-protocol runs and paper exports
empirical/           AgentLogs and ODCV-Bench analyses and frozen inputs
manuscript/          archived manuscript sources
paper_reports/       supporting reports
tests/               consistency and portability checks
runs/                generated outputs (Git-ignored)
```

The simulation package resolves its inputs relative to this repository. `metadata/source_artifacts.json` records the copied artifacts' checksums. `metadata/core_verification.json` and `metadata/rl_verification.json` record GPU equivalence and bounded optimizer checks.
