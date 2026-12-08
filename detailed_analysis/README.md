# Detailed analysis of human oversight

Open **Detailed Oversight Analysis.ipynb**, select **Cascade AI (torch-gpu)**, **restart the kernel and reload the notebook**, then choose **Run All**. Restarting clears previously imported long-run settings. The notebook checks dependencies and the GPU, validates the numerical setup, profiles concurrency, trains required policies, evaluates them, and builds the report. The training cell is enabled by default. It does not install packages automatically.

This fast exploratory study uses **one training seed (seed 1) for each of 13 configurations**, **1,048,576 transitions per policy**, simulation microstep **0.02** and decision interval **0.1**. This supersedes the five-seed wording in the historical [STUDY_PROMPT.md](STUDY_PROMPT.md), which is preserved as the original brief. No new study findings are claimed until training and evaluation complete.

## Scientific aim

Use the original filtered PPO solver to study when Human involvement is worthwhile, how much mitigation effort is used, and how those decisions change with incident dynamics and costs. PPO is the numerical solver; algorithm development and algorithm ranking are outside this study.

## Configuration plan

All multipliers are relative to the original experiment. Each changed configuration receives a separately trained policy. The baseline is shared across response curves.

| Configuration | Excitation multiplier | Kernel timescale tau | Human fixed-cost multiplier | Per-switch fee multiplier |
|---|---:|---:|---:|---:|
| Baseline | 1 | 1 | 1 | 1 |
| Excitation low | 0.5 | 1 | 1 | 1 |
| Excitation high | 1.5 | 1 | 1 | 1 |
| Timescale short | 1 | 0.5 | 1 | 1 |
| Timescale long | 1 | 2 | 1 | 1 |
| Human fixed cost low | 1 | 1 | 0.75 | 1 |
| Human fixed cost high | 1 | 1 | 1.25 | 1 |
| Switch fee low | 1 | 1 | 1 | 0.5 |
| Switch fee high | 1 | 1 | 1 | 2 |
| Robustness: low excitation / low Human cost | 0.5 | 1 | 0.75 | 1 |
| Robustness: low excitation / high Human cost | 0.5 | 1 | 1.25 | 1 |
| Robustness: high excitation / low Human cost | 1.5 | 1 | 0.75 | 1 |
| Robustness: high excitation / high Human cost | 1.5 | 1 | 1.25 | 1 |

Experiment 1 has nine configurations including the baseline; Experiment 3 adds four crossed cases. Experiment 2 reuses their held-out evaluation paths and needs no additional policy training. All **13 configurations, including the baseline, receive fresh fits**. The bundled baseline used 15,728,640 transitions and the older 0.01 / 0.05 time grid, so it is incompatible with this study. REUSE_BASELINE defaults to False.

## Training and evaluation

The original filtered PPO architecture, 40 public incident-history features, regime-specific networks, information restrictions, balanced starts, development selection criterion and deterministic evaluation convention are retained. The nominal project-only DGM recommender remains frozen. The faster training schedule is:

| Setting | Fast-study value |
|---|---:|
| Environment transitions per policy | 1,048,576 |
| Parallel environments | 1,024 |
| Decisions per rollout / update epochs | 32 / 4 |
| Complete rollouts | 32 |
| Simulation microstep / decision interval | 0.02 / 0.1 |
| Horizon | 8 |
| Development-check interval | 131,072 transitions (4 rollouts; 8 checks) |
| Learning-rate decay start / end | 262,144 / 786,432 transitions |
| Minimum learning-rate multiplier | 0.1 |
| Minimum-transition diagnostic | 786,432 |

The simulation and decision steps are doubled relative to the original study. The shorter training budget and coarser time grid make this an exploratory approximation: policies may be less converged and discretization effects may be larger.

The notebook defaults to automatic concurrency with at most **six concurrent jobs** (MAX_AUTO_JOBS = 6). The workflow profiles short PPO jobs at concurrency 1 through 6 where GPU memory permits, then selects measured aggregate throughput. The throughput estimate measures actual environment sampling and PPO updates; it excludes development evaluation and checkpoint I/O. Automatic profiling stops if free VRAM headroom falls below **768 MiB**. Profiling uses the fast configuration and does not replace its declared transition budget. Set MAX_PARALLEL to an integer for manual control. SCENARIO_IDS = None runs all configurations; the plan cell lists IDs for optional subsets.

A notebook interrupt stops the workers launched by that run. On rerun, compatible completed fast-study fits and evaluations are skipped. Results from the older long study are not reused. An incomplete training fit restarts from the same seed; the workflow does not resume the full optimizer state. Check status and worker logs after a failure or interruption.

Final evaluation uses **4,096 paths per configuration and initial regime**, processed in batches of **1,024**. AI-start and Human-start results stay separate. Original source, checkpoints and report data remain intact. New settings, runs, logs and evaluation artifacts are under **detailed_analysis/fast_study**, with runs in its runs subfolder and reports in its reports subfolder. Existing **detailed_analysis/runs** and **detailed_analysis/reports** from the longer study remain untouched.

## Model invariants

- Baseline incident intensities mu = (0.35, 0.25) remain fixed and independent of effort. Mitigation multiplies only excitation by (1 - effective effort).
- The excitation multiplier scales the entire baseline excitation matrix.
- K_tau(u) = K_0(u/tau)/tau uses decay beta/tau and amplitudes w/tau in the hidden physical kernel. It preserves infinite-horizon kernel mass. Mass realized within horizon 8 can change.
- Public observation filters retain their original decay rates beta; the policy receives the same 40-feature architecture. Hidden physical filters are separate when timescale changes. Private recommendation error stays hidden; raw recommendation stays masked in Human mode.
- Only the Human fixed operating coefficient 3.25 changes. Action cost 0.75 a^2 and effort cost 1.25 e^2 remain fixed.
- Only the actual per-switch fee 0.20 changes. The switching-intensity penalty 0.15 nu^2 remains fixed. The analysis environment applies the configured fee in both training and evaluation rewards.
- Fast simulations allow 12 Poisson proposal slots per channel per microstep (original capacity: 10), reducing overflow risk at the larger step. Proposal rates and the physical model are unchanged; the capacity is recorded in evaluation metadata.
- Numerical validity checks remain active. Setup validation checks baseline equivalence and transformed dynamics before training.

## Predeclared measurements

Report Human and AI time fractions, mitigation conditional on Human time, total Human-effort exposure, actual switches, state/action/total incidents, burst probability, terminal project state, path volatility and objective. Interpret conditional effort together with Human exposure, especially when the policy spends little or no time in Human mode.

The default **burst** is at least **three combined state/action incidents in any sliding window of length 1.0**. Burst probability uses all evaluation paths as its denominator; paths without incidents are non-burst paths. The notebook exposes the threshold and window before computation.

Incident, cluster and AI-to-Human takeover plots reuse the held-out paths, with alignment windows, overlap and boundary handling recorded by the reporting code and metadata. Interpret these plots as descriptive associations. A rise in switching intensity is distinct from an actual takeover.

Decompose return into running and terminal benefits, fixed operating costs, action and mitigation costs, switching-intensity costs, actual switch fees, and continuous/jump quadratic-variation penalties. Components must reconcile with total return.

**Uncertainty is path-level Monte Carlo uncertainty, conditional on one selected fitted policy.** The report uses 90% intervals. This one-seed study cannot estimate variation across training seeds, and this reduced transition budget does not certify optimizer convergence. Events within a path are dependent; event-aligned uncertainty must account for this.

When cost coefficients differ, emphasize adaptation in actions and physical outcomes. Raw objectives under different cost functions do not establish a universal policy ranking. Report uncertainty and reversals alongside consistent trends across the four crossed cases.

## Entry points and deliverables

The notebook calls workflow.preflight(), workflow.plan(), workflow.validate_setup(), workflow.run_study(...) and workflow.study_status(). Its enabled long-running cell passes the one-seed settings explicitly. reporting.build_report(root=workflow.OUTPUT_ROOT) rebuilds reports only from saved fast-study artifacts without retraining. The workflow exposes the enforced transition budget and time steps; the notebook verifies them to detect stale imported modules.

The report includes parameter-response figures, complete metrics with 90% Monte Carlo intervals, event-aligned oversight figures, a reward/cost decomposition, robustness comparisons, interpretation notes and metadata. The notebook displays both parameter-response figures, the main and supplementary event-aligned figures, the decomposition and robustness figures, and links all returned artifacts. If only a subset is complete, inspect coverage before interpreting it as the full study.

build_notebook.py regenerates the notebook using the standard library and validates its schema when nbformat is installed. Generation compiles every code cell without executing training. The stored notebook has no execution outputs.
