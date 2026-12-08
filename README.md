# Cascade AI Experiment

A self-contained numerical experiment on continuous-time AI/Human delegation under controlled Hawkes risk. The notebook contains the final model, dynamics, objective, parameters, learning procedures, benchmark definitions, reported comparisons and selected path.

## Start here

Open **Cascade AI Experiment.ipynb** and run all cells. Its default execution uses the bundled selected checkpoints and held-out data, rebuilds the PNG figures and displays all reported values. Full training, fresh evaluation and GPU path replay are separate explicit notebook flags.

Recommendation notation is consistent throughout the notebook and figure labels:

- `a*`: frozen project-only DGM recommendation.
- `hat a^raw = a*(t,X) + E`: raw AI recommendation, observed by RL only in AI mode.
- `hat a = clip(hat a^raw, 0, 1)`: implemented AI control.

## Environment

Tested with Python 3.12.11, PyTorch 2.5.1 / CUDA 11.8, and an NVIDIA GeForce RTX 4070 SUPER (12 GB). Python 3.11 or 3.12 is supported by the listed dependencies. The recorded package versions are in `metadata/runtime.json`.

From the repository directory, after installing a compatible CUDA-enabled PyTorch 2.5.1 build:

```bash
python -m pip install -r requirements.txt
python -m pip install --no-deps -e .
```

For a JupyterLab interface, install `jupyterlab` and launch it from this folder. Any editor with Jupyter notebook support can also open the notebook. Use the Python environment containing these packages as its kernel.

Rendering stored results works without a GPU. Full prescribed training and exact selected-path replay use CUDA. CPU policy loading and simulation are supported, but random trajectories need not be identical across CPU and GPU backends.

## Reproduce the report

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

## Fresh GPU evaluation

```bash
python -m cascade_ai.workflow evaluate --source bundled --paths 4096 --device cuda
```

This evaluates all 20 compatible method/start entries. All policies share the same evaluation batch seed and Brownian/Poisson streams. Generated arrays and statistics go to `runs/evaluation/`; bundled report data stay in `data/evaluation/`.

To evaluate only selected entries:

```bash
python -m cascade_ai.workflow evaluate --paths 4096 --keys oracle_A oracle_H ppo_on_A ppo_on_H autonomous_ai human_dgm
```

The full objective, mean sqrt([X]_T/T), and terminal state are computed from individual paths. Confidence intervals use 4,096 paths per reported row and quantify evaluation uncertainty conditional on the selected policy. There is one training seed per RL variant. Fixed AI and fixed Human are evaluated only from their compatible initial regime. The DGM benchmarks are approximate known-model solutions, not certified optimal values.

## Fresh training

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
tests/               consistency and portability checks
runs/                generated outputs (Git-ignored)
```

All module imports and runtime file paths resolve within this repository. The portable package has no dependency on another experiment folder. `metadata/source_artifacts.json` records the copied artifacts' checksums. `metadata/core_verification.json` and `metadata/rl_verification.json` record GPU equivalence and bounded optimizer checks.

## Git

The repository includes `.gitignore` and `.gitattributes`. Source, notebook, selected checkpoint files, compact evaluation data and final figures are intended for version control. Generated runs, caches and virtual environments are excluded. Binary artifacts are each below 100 MB and do not require Git LFS for this snapshot. No remote is configured and no files are published by the experiment workflows.
