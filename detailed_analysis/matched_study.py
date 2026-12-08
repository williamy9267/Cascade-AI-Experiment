"""Original-protocol comparative study; GPU work starts only on explicit calls.

Twelve fresh filtered-PPO fits; the frozen original baseline is reused. Workers
run in separate processes, preserving the original trainer and its RNG mapping.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime
import gc
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from . import workflow as shared
from .specs import SCENARIOS, get_scenario

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent
OUTPUT_ROOT = ROOT / "matched_protocol_study"
RUNS = OUTPUT_ROOT / "runs"
TRAIN_TRANSITIONS = 15_728_640
SIMULATION_DT = .01
DECISION_DT = .05
PROPOSAL_SLOTS = 10
SEED = 1
EVALUATION_SEED = 783_000_000
EVALUATION_PATHS = EVALUATION_BATCH = 4096
# Archived final evaluation uses full float32 GEMM. Training/profiling retain
# native.train_ppo's original TF32 setting; precision is explicit per phase.
EVALUATION_PRECISION = dict(matmul_allow_tf32=False, cudnn_allow_tf32=False,
                            float32_matmul_precision="highest")
BASELINE_CHECKPOINT = REPO / "checkpoints/rl/ppo_on_seed1_best.pt"
MEMORY_HEADROOM_MIB = 1024
_json, _read, _sha, _now = shared._json, shared._read, shared._sha, shared._now


def training_config(seed=SEED, device="cuda"):
    from cascade_ai.native import Config
    if seed != 1:
        raise ValueError("This matched study uses the original training seed 1.")
    return Config(method="ppo", filters=True, seed=seed, device=device,
                  transitions=TRAIN_TRANSITIONS, minimum_transitions=11_796_480,
                  matched_transitions=3_932_160, decay_end=11_796_480,
                  validate_every=786_432, dt=SIMULATION_DT, decision_dt=DECISION_DT)


def _bind_workflow():
    # Bind generic helpers only in this notebook process or an isolated worker.
    # No old notebook, source file, checkpoint, or saved study is rewritten.
    shared.OUTPUT_ROOT, shared.RUNS = OUTPUT_ROOT, RUNS
    shared.TRAIN_TRANSITIONS = TRAIN_TRANSITIONS
    shared.SIMULATION_DT, shared.DECISION_DT = SIMULATION_DT, DECISION_DT
    shared.PROPOSAL_SLOTS = PROPOSAL_SLOTS
    shared.training_config = training_config
    return shared


def _gpu_sample():
    sample = shared._gpu_sample()
    if "free_mib" not in sample:
        import torch
        free, total = torch.cuda.mem_get_info()
        sample.update(name=torch.cuda.get_device_name(0), free_mib=free / 2**20,
                      total_mib=total / 2**20, utilization=None)
    return sample


def preflight():
    info = _bind_workflow().preflight()
    info.update(training_config=asdict(training_config()), evaluation_batch=EVALUATION_BATCH,
                evaluation_paths=EVALUATION_PATHS, evaluation_seed=EVALUATION_SEED,
                evaluation_precision=dict(EVALUATION_PRECISION),
                training_matmul_allow_tf32=True,
                fresh_configurations=12, reused_baseline=str(BASELINE_CHECKPOINT),
                gpu_status=_gpu_sample(), maximum_parallel_jobs=12)
    return info


def plan():
    import pandas as pd
    return pd.DataFrame([asdict(s) | dict(seed=SEED, transitions=TRAIN_TRANSITIONS,
        simulation_dt=SIMULATION_DT, decision_dt=DECISION_DT,
        training="Reuse original frozen checkpoint" if s.id == "baseline" else "Fresh original-protocol fit")
        for s in SCENARIOS])


def validate_setup():
    import numpy as np
    from cascade_ai.kernel import fit_lift, BETAS
    cfg = asdict(training_config())
    original = _read(REPO / "metadata/training_budgets.json")["ppo_on"]
    if cfg != original["config"]:
        changed = [k for k in set(cfg) | set(original["config"]) if cfg.get(k) != original["config"].get(k)]
        raise ValueError("Original training settings differ: " + ", ".join(changed))
    compatibility = _bind_workflow().baseline_compatibility(SEED, parity=True)
    if not compatibility["compatible"]:
        raise ValueError("Original baseline cannot be reused: " + "; ".join(compatibility["reasons"]))
    if original["completed_transitions"] != TRAIN_TRANSITIONS or original["selected_transitions"] != TRAIN_TRANSITIONS:
        raise ValueError("Original baseline training budget changed.")
    if len(SCENARIOS) != 13 or len({s.id for s in SCENARIOS}) != 13:
        raise ValueError("Expected the declared thirteen configurations.")
    w, _ = fit_lift()
    masses = {str(tau): float(np.sum((w / tau) / (BETAS / tau))) for tau in (.5, 1., 2.)}
    if max(masses.values()) - min(masses.values()) > 1e-12:
        raise AssertionError("Timescale normalization must preserve kernel mass.")
    return dict(status="passed", original_config_exact_match=True, baseline=compatibility,
                infinite_kernel_mass=masses, training_seed=SEED, fresh_fits=12,
                full_rollouts_per_fit=TRAIN_TRANSITIONS // (cfg["worlds"] * cfg["rollout"]))


def _sources():
    paths = [Path(__file__), ROOT / "workflow.py", ROOT / "environment.py", ROOT / "specs.py"]
    paths += [REPO / "cascade_ai" / n for n in ("native.py", "environment.py", "networks.py", "kernel.py", "nominal.py")]
    return {p.relative_to(REPO).as_posix(): _sha(p) for p in paths}


def _identity(scenario):
    return dict(scenario=asdict(scenario), training_config=asdict(training_config()),
                proposal_slots=PROPOSAL_SLOTS, sources=_sources(),
                nominal_sha256=_sha(shared.NOMINAL),
                baseline_sha256=_sha(BASELINE_CHECKPOINT) if scenario.id == "baseline" else None)


def _training_signature(scenario):
    return shared._signature(_identity(scenario))


def _training_complete(scenario):
    receipt = _read(RUNS / scenario.id / "training_receipt.json")
    if not receipt or receipt.get("signature") != _training_signature(scenario):
        return False
    checkpoint = Path(receipt.get("checkpoint", ""))
    return (receipt.get("status") == "complete" and receipt.get("actual_transitions") == TRAIN_TRANSITIONS
            and checkpoint.is_file() and receipt.get("checkpoint_sha256") == _sha(checkpoint))


def _evaluation_identity(scenario):
    train = _read(RUNS / scenario.id / "training_receipt.json")
    if not _training_complete(scenario):
        raise RuntimeError("A complete compatible fit is required: " + scenario.id)
    return dict(training_signature=train["signature"], checkpoint_sha256=train["checkpoint_sha256"],
                paths=EVALUATION_PATHS, batch=EVALUATION_BATCH, seed=EVALUATION_SEED,
                dt=SIMULATION_DT, decision_dt=DECISION_DT, proposal_slots=PROPOSAL_SLOTS,
                burst_window=1., burst_threshold=3,
                evaluation_precision=dict(EVALUATION_PRECISION),
                reporting_sha256=_sha(ROOT / "reporting.py"))


def _evaluation_complete(scenario):
    if not _training_complete(scenario):
        return False
    folder = RUNS / scenario.id / "evaluation"
    receipt = _read(folder / "receipt.json") or {}
    expected = shared._signature(_evaluation_identity(scenario))
    if receipt.get("matched_evaluation_signature") != expected or receipt.get("status") != "complete":
        return False
    files = [folder / f"{start}{suffix}.npz" for start in ("AI", "Human") for suffix in ("", "_trace")]
    if not all(p.exists() for p in files):
        return False
    if scenario.id == "baseline":
        parity = _read(OUTPUT_ROOT / "baseline_reproduction.json") or {}
        return (parity.get("status") == "passed"
                and parity.get("evaluation_signature") == expected
                and parity.get("checkpoint_sha256") == receipt.get("checkpoint_sha256"))
    return True


def _status(scenario, state, **extra):
    _json(RUNS / scenario.id / "status.json", dict(status=state, scenario=scenario.id, updated=_now(), **extra))


def _register_baseline():
    scenario = get_scenario("baseline")
    compatibility = _bind_workflow().baseline_compatibility(SEED, parity=False)
    if not compatibility["compatible"]:
        raise RuntimeError("Original baseline failed compatibility checks.")
    history = _read(REPO / "metadata/rl_training_history.json")["ppo_on"]
    _json(RUNS / "baseline" / "training_receipt.json", dict(status="complete", reused_baseline=True,
          signature=_training_signature(scenario), checkpoint=str(BASELINE_CHECKPOINT),
          checkpoint_sha256=_sha(BASELINE_CHECKPOINT), actual_transitions=TRAIN_TRANSITIONS,
          best_checkpoint_transitions=TRAIN_TRANSITIONS, training_seconds=history["training_seconds"],
          compatibility=compatibility))
    _status(scenario, "baseline ready")


def _train_worker(scenario):
    if scenario.id == "baseline":
        raise ValueError("The original baseline is reused, never retrained by this worker.")
    folder = RUNS / scenario.id
    signature = _training_signature(scenario)
    previous = _read(folder / "training_identity.json")
    if previous and previous.get("signature") != signature:
        raise RuntimeError("Training code/settings changed. Use a new output folder instead of mixing study versions.")
    _json(folder / "training_identity.json", dict(signature=signature, **_identity(scenario)))
    if _training_complete(scenario):
        return
    _status(scenario, "training")
    try:
        native, cfg = _bind_workflow()._configure_trainer(scenario, folder / "training", SEED)
        result = native.train_ppo(cfg)
        if result["actual_transitions"] != TRAIN_TRANSITIONS or not result["passed"]:
            raise AssertionError("Training did not complete the original fixed budget.")
        checkpoint = folder / "training" / "ppo_on_seed1_best.pt"
        _json(folder / "training_receipt.json", dict(status="complete", reused_baseline=False,
              signature=signature, checkpoint=str(checkpoint), checkpoint_sha256=_sha(checkpoint),
              actual_transitions=result["actual_transitions"],
              best_checkpoint_transitions=result["best_checkpoint_transitions"],
              training_seconds=result["training_seconds"], receipt=result))
        _status(scenario, "trained")
    except BaseException as exc:
        _status(scenario, "failed", phase="training", error=str(exc))
        raise


def _check_baseline_reproduction(evaluation_signature):
    import numpy as np
    rows = {}
    for start, original_name in (("AI", "ppo_on_A"), ("Human", "ppo_on_H")):
        old_path = REPO / "data/evaluation" / f"{original_name}.npz"
        new_path = RUNS / "baseline/evaluation" / f"{start}.npz"
        with np.load(old_path, allow_pickle=False) as old, np.load(new_path, allow_pickle=False) as new:
            missing = set(old.files) - set(new.files)
            if missing:
                raise AssertionError("Baseline metrics missing: " + str(missing))
            errors = {}
            for key in old.files:
                np.testing.assert_allclose(new[key], old[key], rtol=1e-6, atol=1e-5,
                    err_msg="Original baseline path mismatch: " + start + "/" + key)
                errors[key] = float(np.max(np.abs(new[key].astype(float) - old[key].astype(float))))
            rows[start] = dict(max_abs_error_by_field=errors, reference_sha256=_sha(old_path),
                               evaluation_sha256=_sha(new_path))
    result = dict(status="passed", evaluation_signature=evaluation_signature,
                  checkpoint_sha256=_sha(BASELINE_CHECKPOINT), paths_per_start=EVALUATION_PATHS,
                  evaluation_seed=EVALUATION_SEED, comparison="All original per-path metrics",
                  tolerance=dict(rtol=1e-6, atol=1e-5),
                  evaluation_precision=dict(EVALUATION_PRECISION), starts=rows)
    _json(OUTPUT_ROOT / "baseline_reproduction.json", result)
    return result


def _set_evaluation_precision():
    """Match the precision of the archived evaluation, without changing training."""
    import torch
    torch.set_float32_matmul_precision(EVALUATION_PRECISION["float32_matmul_precision"])
    torch.backends.cuda.matmul.allow_tf32 = EVALUATION_PRECISION["matmul_allow_tf32"]
    torch.backends.cudnn.allow_tf32 = EVALUATION_PRECISION["cudnn_allow_tf32"]
    return dict(matmul_allow_tf32=torch.backends.cuda.matmul.allow_tf32,
                cudnn_allow_tf32=torch.backends.cudnn.allow_tf32,
                float32_matmul_precision=torch.get_float32_matmul_precision())


def _evaluate_worker(scenario):
    if _evaluation_complete(scenario):
        return
    identity = _evaluation_identity(scenario)
    signature = shared._signature(identity)
    train = _read(RUNS / scenario.id / "training_receipt.json")
    folder = RUNS / scenario.id / "evaluation"
    _status(scenario, "evaluating")
    try:
        import torch
        torch.set_num_threads(1)
        actual_precision = _set_evaluation_precision()
        if actual_precision != EVALUATION_PRECISION:
            raise RuntimeError("Unable to apply the original final-evaluation precision.")
        _bind_workflow().evaluate_configuration(scenario, Path(train["checkpoint"]), folder,
            paths=EVALUATION_PATHS, batch=EVALUATION_BATCH, seed=EVALUATION_SEED)
        receipt = _read(folder / "receipt.json")
        receipt.update(actual_training_transitions=TRAIN_TRANSITIONS,
                       best_checkpoint_transitions=train["best_checkpoint_transitions"],
                       baseline_reused=train["reused_baseline"],
                       evaluation_precision=actual_precision,
                       matched_evaluation_signature=signature, matched_evaluation_identity=identity)
        if scenario.id == "baseline":
            _check_baseline_reproduction(signature)
        _json(folder / "receipt.json", receipt)
        _status(scenario, "complete")
    except BaseException as exc:
        _status(scenario, "failed", phase="evaluation", error=str(exc))
        raise


def _launch(arguments, logfile):
    logfile = Path(logfile)
    logfile.parent.mkdir(parents=True, exist_ok=True)
    stream = logfile.open("w", encoding="utf-8")
    env = os.environ.copy()
    env.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", PYTHONUNBUFFERED="1")
    try:
        process = subprocess.Popen([sys.executable, "-m", "detailed_analysis.matched_study", *arguments],
            cwd=REPO, env=env, stdout=stream, stderr=subprocess.STDOUT,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except BaseException:
        stream.close()
        raise
    return process, stream


def concurrency_candidates(max_jobs=12):
    if isinstance(max_jobs, bool) or not isinstance(max_jobs, int) or not 1 <= max_jobs <= 12:
        raise ValueError("Maximum parallel jobs must be an integer from 1 to 12.")
    return sorted({n for n in (1, 2, 4, 6, 8, 10, 12, max_jobs) if n <= max_jobs})


def select_concurrency(trials):
    valid = [t for t in trials if t.get("status") == "complete"
             and t.get("minimum_free_mib", 0) >= MEMORY_HEADROOM_MIB
             and t.get("transitions_per_second", 0) > 0]
    if not valid:
        raise RuntimeError("No profiling level passed with 1 GiB of free VRAM. Close other GPU applications and rerun.")
    fastest = max(t["transitions_per_second"] for t in valid)
    return min(t["jobs"] for t in valid if t["transitions_per_second"] >= .97 * fastest)


def profile_parallelism(max_jobs=12, rollouts=8):
    """Benchmark real PPO sampling/updates; profile weights are discarded."""
    candidates = concurrency_candidates(max_jobs)
    if isinstance(rollouts, bool) or not isinstance(rollouts, int) or rollouts < 6:
        raise ValueError("Use at least six profiling rollouts so a full project horizon is sampled.")
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    target = OUTPUT_ROOT / "profiling" / stamp
    gpu = _gpu_sample()
    identity = dict(training_config=asdict(training_config()), sources=_sources(),
                    candidates=candidates, rollouts=rollouts, gpu=gpu.get("name"),
                    total_mib=gpu.get("total_mib"), headroom_mib=MEMORY_HEADROOM_MIB)
    signature = shared._signature(identity)
    previous = _read(OUTPUT_ROOT / "profiling/latest.json")
    if previous and previous.get("signature") == signature:
        chosen = previous["selected_parallel_jobs"]
        print(f"Reusing compatible concurrency measurement: {chosen} jobs.\n"
              f"Measurements: {OUTPUT_ROOT / 'profiling/latest.json'}", flush=True)
        return previous
    trials = []
    print(f"Measuring concurrency {candidates}; {rollouts} PPO rollouts per worker. Profile fits are discarded.", flush=True)
    for jobs in candidates:
        folder = target / str(jobs)
        folder.mkdir(parents=True, exist_ok=True)
        barrier = folder / "go"
        children, samples = [], []
        try:
            for lane in range(jobs):
                children.append(_launch(["profile", "--output", str(folder / str(lane)),
                    "--barrier", str(barrier), "--rollouts", str(rollouts)], folder / f"{lane}.log"))
            deadline = time.monotonic() + 300
            while not all((folder / str(lane) / "ready").exists() for lane in range(jobs)):
                if any(p.poll() is not None for p, _ in children):
                    raise RuntimeError("A profiling worker failed during initialization.")
                if time.monotonic() > deadline:
                    raise TimeoutError("Profiling worker initialization exceeded five minutes.")
                time.sleep(.2)
            started = time.perf_counter()
            barrier.write_text("start", encoding="utf-8")
            next_sample, next_update = 0., 0.
            while any(p.poll() is None for p, _ in children):
                now = time.monotonic()
                if now >= next_sample:
                    samples.append(_gpu_sample())
                    next_sample = now + 1.
                if now >= next_update:
                    print(f"Profiling {jobs} jobs: {time.perf_counter()-started:.0f}s; "
                          f"GPU {samples[-1].get('utilization')}%; free {samples[-1]['free_mib']:.0f} MiB", flush=True)
                    next_update = now + 15.
                time.sleep(.1)
            if any(p.returncode != 0 for p, _ in children):
                raise RuntimeError("A profiling worker failed.")
            results = [_read(folder / str(i) / "profile.json") for i in range(jobs)]
            if any(not r or r.get("status") != "complete" for r in results):
                raise RuntimeError("Profiling receipt is missing or incomplete.")
            duration = max(r["seconds"] for r in results)
            utilization = [s["utilization"] for s in samples if s.get("utilization") is not None]
            record = dict(jobs=jobs, status="complete", seconds=duration,
                transitions_per_second=sum(r["transitions"] for r in results) / duration,
                minimum_free_mib=min(s["free_mib"] for s in samples),
                mean_utilization=sum(utilization)/len(utilization) if utilization else None, workers=results)
            trials.append(record)
            print(f"{jobs} jobs: {record['transitions_per_second']:,.0f} aggregate transitions/s; "
                  f"minimum free VRAM {record['minimum_free_mib']:,.0f} MiB", flush=True)
            if record["minimum_free_mib"] < MEMORY_HEADROOM_MIB:
                print("Stopping concurrency sweep at the VRAM headroom limit.", flush=True)
                break
        except (RuntimeError, TimeoutError) as exc:
            logs = "\n".join(p.read_text(encoding="utf-8", errors="replace")[-6000:] for p in folder.glob("*.log"))
            if "out of memory" in (str(exc) + logs).lower():
                trials.append(dict(jobs=jobs, status="out_of_memory", error=str(exc)))
                print(f"{jobs} jobs exceeded memory; selecting from the smaller successful levels.", flush=True)
                break
            raise RuntimeError(f"Concurrency profiling failed; see {folder}.\n{logs[-2000:]}") from exc
        finally:
            shared._stop(children)
    chosen = select_concurrency(trials)
    receipt = dict(signature=signature, identity=identity, selected_parallel_jobs=chosen,
        trials=trials, timestamp=_now(), gpu=gpu,
        rule="Maximum measured aggregate throughput; fewer workers within 3%; at least 1 GiB free VRAM.",
        timing_scope="Sampling and PPO optimization; excludes initialization, final evaluation and disk output.")
    _json(target / "summary.json", receipt)
    _json(OUTPUT_ROOT / "profiling/latest.json", receipt)
    print(f"Selected {chosen} parallel training jobs.", flush=True)
    return receipt


def study_status():
    import pandas as pd
    rows = []
    for scenario in SCENARIOS:
        folder = RUNS / scenario.id
        state = _read(folder / "status.json") or {}
        train = _read(folder / "training_receipt.json") or {}
        log = _read(folder / "training/ppo_on_seed1_training.json") or {}
        rows.append(dict(configuration=scenario.id, status=state.get("status", "not started"),
            transitions=train.get("actual_transitions", log.get("actual_transitions", 0)),
            selected_transitions=train.get("best_checkpoint_transitions", log.get("best_checkpoint_transitions")),
            baseline_reused=train.get("reused_baseline", False), log=str(folder / "training.log")))
    return pd.DataFrame(rows)


def _train_pending(pending, workers):
    pending = list(pending)
    active, retries, gpu_log = {}, {}, []
    last_update = 0.
    try:
        while pending or active:
            while pending and len(active) < workers:
                scenario = pending.pop(0)
                logfile = RUNS / scenario.id / "training.log"
                process, stream = _launch(["train", "--scenario", scenario.id], logfile)
                active[scenario.id] = (process, stream, scenario, logfile)
                print("Started training: " + scenario.id, flush=True)
            for sid, (process, stream, scenario, logfile) in list(active.items()):
                if process.poll() is None:
                    continue
                stream.close()
                del active[sid]
                if process.returncode:
                    tail = logfile.read_text(encoding="utf-8", errors="replace")[-6000:]
                    if "out of memory" in tail.lower() and workers > 1 and retries.get(sid, 0) < 2:
                        workers -= 1
                        retries[sid] = retries.get(sid, 0) + 1
                        pending.append(scenario)
                        print(f"Memory pressure: reducing concurrency to {workers}; restarting incomplete {sid}.", flush=True)
                    else:
                        raise RuntimeError(f"Training failed: {sid}. See {logfile}\n{tail[-2500:]}")
                elif not _training_complete(scenario):
                    raise RuntimeError("Worker exited without a valid fixed-budget receipt: " + sid)
                else:
                    print("Completed training: " + sid, flush=True)
            if time.monotonic() - last_update >= 20:
                sample = _gpu_sample()
                gpu_log.append(dict(timestamp=_now(), active=list(active), concurrency_limit=workers, **sample))
                progress = []
                for sid in active:
                    row = _read(RUNS / sid / "training/ppo_on_seed1_training.json") or {}
                    progress.append(f"{sid}: {row.get('actual_transitions', 0):,}/{TRAIN_TRANSITIONS:,}")
                print(f"GPU {sample.get('utilization')}%, free {sample['free_mib']:,.0f} MiB | " + " | ".join(progress), flush=True)
                _json(OUTPUT_ROOT / "gpu_monitor.json", gpu_log)
                last_update = time.monotonic()
            if active:
                time.sleep(1)
    except BaseException:
        shared._stop([(p, stream) for p, stream, _, _ in active.values()])
        for sid, (_, _, scenario, _) in active.items():
            _status(scenario, "interrupted", note="Completed fits are retained; incomplete training restarts from seed 1.")
        raise


def _evaluate_one(scenario):
    logfile = RUNS / scenario.id / "evaluation.log"
    process, stream = _launch(["evaluate", "--scenario", scenario.id], logfile)
    started = time.monotonic()
    last_update = 0.
    try:
        while process.poll() is None:
            if time.monotonic() - last_update >= 20:
                print(f"Evaluating {scenario.id}: {time.monotonic()-started:.0f}s; "
                      "4,096 paths per start, original common random-number schedule.", flush=True)
                last_update = time.monotonic()
            time.sleep(.5)
        if process.returncode or not _evaluation_complete(scenario):
            tail = logfile.read_text(encoding="utf-8", errors="replace")[-5000:]
            raise RuntimeError(f"Evaluation failed: {scenario.id}. See {logfile}\n{tail}")
    finally:
        shared._stop([(process, stream)])
    print("Completed evaluation: " + scenario.id, flush=True)


def _write_training_summary():
    import pandas as pd
    rows = []
    for scenario in SCENARIOS:
        receipt = _read(RUNS / scenario.id / "training_receipt.json") or {}
        if not _training_complete(scenario):
            raise RuntimeError("Training is incomplete: " + scenario.id)
        if scenario.id == "baseline":
            history = _read(REPO / "metadata/rl_training_history.json")["ppo_on"]
            last = history["history"][-1]
            best = max(r["validation"]["mean"] for r in history["history"])
            diagnostic = last.get("plateau", {})
            reason = "reused_original_fixed_budget"
        else:
            result = receipt["receipt"]
            diagnostic = result.get("stop_diagnostic", {})
            best = result.get("best_validation_mean")
            reason = result.get("stop_reason")
        rows.append(dict(scenario=scenario.id, actual_transitions=receipt["actual_transitions"],
            best_checkpoint_transitions=receipt["best_checkpoint_transitions"],
            reused_baseline=receipt["reused_baseline"], training_seconds=receipt["training_seconds"],
            stop_reason=reason, stabilized=bool(diagnostic.get("stop", False)),
            best_development_objective=best))
    frame = pd.DataFrame(rows)
    frame.to_csv(OUTPUT_ROOT / "training_summary.csv", index=False)
    return frame


def run_study(max_parallel="auto", max_auto_jobs=12, profile_rollouts=8):
    """Run twelve fresh fits, retain original baseline, then evaluate all thirteen.

    A compatible completed fit is skipped. Incomplete fits restart from seed 1;
    coarse-grid checkpoints are never resumed. Evaluation uses one worker at a
    time to bound trace RAM use and preserve original 4,096-path batching.
    """
    concurrency_candidates(max_auto_jobs)
    if max_parallel != "auto":
        concurrency_candidates(max_parallel)
    if isinstance(profile_rollouts, bool) or not isinstance(profile_rollouts, int) or profile_rollouts < 6:
        raise ValueError("PROFILE_ROLLOUTS must be an integer >= 6.")
    info = preflight()
    validation = validate_setup()
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    lock = OUTPUT_ROOT / "RUNNING.lock"
    try:
        descriptor = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError as exc:
        raise RuntimeError(f"A study run is already active, or a previous Python process closed unexpectedly. "
            f"Do not start a second run. After confirming its workers have stopped, remove {lock} and rerun.") from exc
    with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
        json.dump(dict(pid=os.getpid(), started=_now()), handle)
    try:
        # Refuse mixed code/configuration versions before any costly computation.
        for scenario in SCENARIOS:
            prior = _read(RUNS / scenario.id / "training_identity.json")
            if prior and prior.get("signature") != _training_signature(scenario):
                raise RuntimeError("Existing matched-study training uses different code/settings: " + scenario.id)
        _json(OUTPUT_ROOT / "preflight.json", info)
        _json(OUTPUT_ROOT / "validation/setup.json", validation)
        _json(OUTPUT_ROOT / "configurations.json", [asdict(s) for s in SCENARIOS])
        _json(OUTPUT_ROOT / "study_settings.json", dict(seed=SEED, training_seeds=1,
            method="Hawkes-PPO", filters=True, public_history_features=40,
            training_config=asdict(training_config()), training_transitions=TRAIN_TRANSITIONS,
            simulation_dt=SIMULATION_DT, decision_dt=DECISION_DT, proposal_slots=PROPOSAL_SLOTS,
            evaluation_paths=EVALUATION_PATHS, evaluation_batch=EVALUATION_BATCH,
            evaluation_seed=EVALUATION_SEED, evaluation_precision=dict(EVALUATION_PRECISION),
            training_matmul_allow_tf32=True, max_parallel=max_parallel, max_auto_jobs=max_auto_jobs,
            profile_rollouts=profile_rollouts, fresh_fits=12, baseline_reused=True,
            checkpoint_selection="Maximum equal-weight AI/Human development objective; fixed full training budget.",
            uncertainty="Conditional evaluation-path Monte Carlo; one training seed, not seed uncertainty."))
        _register_baseline()
        # Verify baseline identity first, before the twelve training jobs.
        baseline = get_scenario("baseline")
        if not _evaluation_complete(baseline):
            _evaluate_one(baseline)
        else:
            _status(baseline, "complete")
        pending = [s for s in SCENARIOS if s.id != "baseline" and not _training_complete(s)]
        if pending:
            workers = (profile_parallelism(min(max_auto_jobs, len(pending)), profile_rollouts)["selected_parallel_jobs"]
                       if max_parallel == "auto" else min(max_parallel, len(pending)))
            print(f"Training {len(pending)} remaining configurations with up to {workers} workers; "
                  f"{TRAIN_TRANSITIONS:,} transitions each.", flush=True)
            _train_pending(pending, workers)
        else:
            print("All twelve fresh fits are already complete and compatible.", flush=True)
        _write_training_summary()
        # Separate full-trajectory tracing from training to avoid CPU/RAM contention.
        for scenario in SCENARIOS:
            if not _evaluation_complete(scenario):
                _evaluate_one(scenario)
            else:
                _status(scenario, "complete")
        _json(OUTPUT_ROOT / "completion.json", dict(status="complete", finished=_now(),
            fresh_fits=12, reused_baseline=1, configurations=13, total_new_training_transitions=12*TRAIN_TRANSITIONS,
            baseline_reproduction="passed", reports_built=False))
        return study_status()
    finally:
        lock.unlink(missing_ok=True)


def build_reports():
    """Regenerate reports only from completed matched-protocol evaluations."""
    for scenario in SCENARIOS:
        if not _evaluation_complete(scenario):
            raise RuntimeError("Run the training/evaluation cell first; results incomplete: " + scenario.id)
    from .reporting import build_report
    from .risk_selection import build as build_risk
    from .matched_reporting import build as build_paper
    _write_training_summary()
    print("Summarizing the same saved evaluation trajectories and incident-aligned windows...", flush=True)
    build_report(OUTPUT_ROOT, allow_variable_training_budgets=False)
    build_risk(OUTPUT_ROOT)
    print("Exporting matched-protocol paper tables and figures...", flush=True)
    result = build_paper(OUTPUT_ROOT)
    complete = _read(OUTPUT_ROOT / "completion.json") or {}
    complete.update(reports_built=True, reports_updated=_now(), paper_exports=str(OUTPUT_ROOT / "paper_exports"))
    _json(OUTPUT_ROOT / "completion.json", complete)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for command in ("train", "evaluate"):
        child = sub.add_parser(command)
        child.add_argument("--scenario", required=True)
    profile = sub.add_parser("profile")
    profile.add_argument("--output", required=True)
    profile.add_argument("--barrier")
    profile.add_argument("--rollouts", type=int, default=8)
    sub.add_parser("validate")
    run = sub.add_parser("run")
    run.add_argument("--max-auto-jobs", type=int, default=12)
    sub.add_parser("report")
    args = parser.parse_args()
    if args.command == "train":
        _train_worker(get_scenario(args.scenario))
    elif args.command == "evaluate":
        _evaluate_worker(get_scenario(args.scenario))
    elif args.command == "profile":
        _bind_workflow()._profile_worker(args)
    elif args.command == "validate":
        print(json.dumps(validate_setup(), indent=2))
    elif args.command == "report":
        print(json.dumps(build_reports(), indent=2))
    else:
        print(run_study(max_auto_jobs=args.max_auto_jobs).to_string(index=False))


if __name__ == "__main__":
    main()
