"""One-seed comparative statics, isolated workers, and measured GPU concurrency.

Full training is launched only by run_study or the explicit CLI worker command.
The published simulator, trainer, checkpoints and data are never overwritten.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent
OUTPUT_ROOT = ROOT / "fast_study"
RUNS = OUTPUT_ROOT / "runs"
PYTHON = sys.executable
TRAIN_TRANSITIONS = 1_048_576
SIMULATION_DT = .02
DECISION_DT = .10
PROPOSAL_SLOTS = 12
VALIDATE_EVERY = 131_072
LR_DECAY_START = 262_144
LR_DECAY_END = 786_432
BASELINE_CHECKPOINT = REPO / "checkpoints/rl/ppo_on_seed1_best.pt"
NOMINAL = REPO / "checkpoints/nominal/solution.npz"



def training_config(seed=1, device="cuda"):
    """Fast study: 32 complete PPO rollouts with schedules scaled to the budget."""
    from cascade_ai.native import Config
    return Config(method="ppo", filters=True, seed=seed, device=device,
                  transitions=TRAIN_TRANSITIONS, minimum_transitions=LR_DECAY_END,
                  matched_transitions=LR_DECAY_START, decay_end=LR_DECAY_END,
                  validate_every=VALIDATE_EVERY, dt=SIMULATION_DT, decision_dt=DECISION_DT)


def _now():
    return datetime.now(timezone.utc).isoformat()


def _sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def _read(path):
    path = Path(path)
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def _gpu_sample():
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total,memory.free,utilization.gpu", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        fields = result.stdout.strip().splitlines()[0].split(",")
        return dict(name=fields[0].strip(), total_mib=float(fields[1]), free_mib=float(fields[2]), utilization=float(fields[3]))
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return {}


def preflight():
    """Inspect dependencies and the GPU using the notebook's current Python."""
    versions = {}
    missing = []
    for name in ("torch", "numpy", "scipy", "pandas", "matplotlib", "nbformat", "ipykernel"):
        try:
            mod = importlib.import_module(name)
            versions[name] = getattr(mod, "__version__", "available")
        except ImportError:
            missing.append(name)
    if missing:
        raise RuntimeError("Missing packages: " + ", ".join(missing) + ". Select the Cascade AI (torch-gpu) notebook kernel, or install the repository requirements in this Python environment.")
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable in " + PYTHON + ". Select the Cascade AI (torch-gpu) kernel with CUDA-enabled PyTorch.")
    if not NOMINAL.exists():
        raise FileNotFoundError(NOMINAL)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    return dict(python=PYTHON, versions=versions, gpu=torch.cuda.get_device_name(0),
                cuda=torch.version.cuda, gpu_status=_gpu_sample(), output_directory=str(OUTPUT_ROOT), simulation_dt=SIMULATION_DT, decision_dt=DECISION_DT, proposal_slots=PROPOSAL_SLOTS,
                training_seed_count=1, transitions_per_fit=TRAIN_TRANSITIONS)


def plan():
    import pandas as pd
    from .specs import SCENARIOS
    return pd.DataFrame([asdict(s) | {"seed": 1, "transitions": TRAIN_TRANSITIONS,
        "simulation_dt": SIMULATION_DT, "decision_dt": DECISION_DT,
        "training": "Fresh fast-protocol fit (old baseline incompatible)" if s.id == "baseline" else "Fresh fast-protocol fit"}
        for s in SCENARIOS])


def baseline_parity(device="cpu", paths=16, steps=12):
    """Same seeds/actions must reproduce the baseline simulator exactly."""
    import torch
    from cascade_ai import environment as original
    from . import environment as analysis
    torch.set_num_threads(1)
    checks = []
    for initial in (0, 1):
        a = original.DynamicEnv(paths, seed=90301, device=device, initial_regime=initial)
        b = analysis.DynamicEnv(paths, seed=90301, device=device, initial_regime=initial, scenario="baseline", proposal_slots=10)
        for j in range(steps):
            u = torch.tensor([.25 + .05 * (j % 6), .15 + .1 * (j % 7), 2.2], device=device).expand(paths, 3)
            ra = a.step(u)
            rb = b.step(u)
            if not torch.equal(ra[0], rb[0]) or not torch.equal(ra[1], rb[1]):
                raise AssertionError("Analysis baseline differs from published simulator.")
        for key in a.stats:
            if not torch.equal(a.stats[key], b.stats[key]):
                raise AssertionError("Baseline statistic differs: " + key)
        checks.append(dict(initial_regime=initial, exact_state_reward_and_stats=True))
    return checks


def baseline_compatibility(seed=1, parity=True):
    import torch
    from cascade_ai.native import Config
    reasons = []
    if seed != 1 or not BASELINE_CHECKPOINT.exists():
        return dict(compatible=False, reasons=["Only the bundled seed-1 baseline can be reused."])
    pack = torch.load(BASELINE_CHECKPOINT, map_location="cpu", weights_only=False)
    expected = asdict(training_config(seed=seed))
    fields = ("method", "filters", "mode", "seed", "initial_nu", "worlds", "transitions", "matched_transitions",
              "decay_end", "validate_every", "validation_worlds", "hidden", "batch", "rollout", "epochs", "gae_lambda",
              "gamma", "reward_scale", "actor_lr", "critic_lr", "entropy", "dt", "decision_dt")
    for name in fields:
        if pack.get("config", {}).get(name) != expected[name]:
            reasons.append("Training configuration mismatch: " + name)
    if pack.get("frozen_hashes", {}).get("nominal") != _sha(NOMINAL):
        reasons.append("Nominal recommender checksum differs.")
    artifacts = _read(REPO / "metadata/source_artifacts.json") or []
    entries = [a for a in artifacts if a["artifact"].replace("\\", "/") == "checkpoints/rl/ppo_on_seed1_best.pt"]
    if not entries or entries[0]["sha256"] != _sha(BASELINE_CHECKPOINT):
        reasons.append("Bundled checkpoint provenance checksum failed.")
    result = dict(compatible=not reasons, reasons=reasons, path=str(BASELINE_CHECKPOINT),
                  checkpoint_sha256=_sha(BASELINE_CHECKPOINT), nominal_sha256=_sha(NOMINAL))
    if parity and not reasons:
        result["baseline_parity"] = baseline_parity()
    return result


def validate_setup():
    """Fast setup checks; no optimizer or long training runs."""
    import numpy as np
    from cascade_ai.kernel import fit_lift, BETAS
    from .specs import SCENARIOS
    w, _ = fit_lift()
    masses = {str(tau): float(np.sum((w / tau) / (BETAS / tau))) for tau in (.5, 1., 2.)}
    if max(masses.values()) - min(masses.values()) > 1e-12:
        raise AssertionError("Timescale transformation changed integrated excitation.")
    if len(SCENARIOS) != 13 or len({s.id for s in SCENARIOS}) != 13:
        raise AssertionError("Expected 13 distinct configurations.")
    cfg = training_config()
    rollout_transitions = cfg.worlds * cfg.rollout
    assert cfg.transitions == 32 * rollout_transitions
    assert cfg.validate_every == 4 * rollout_transitions
    assert cfg.matched_transitions == 8 * rollout_transitions
    assert cfg.decay_end == 24 * rollout_transitions
    assert abs(round(cfg.decision_dt / cfg.dt) * cfg.dt - cfg.decision_dt) < 1e-10
    result = dict(status="passed", baseline_parity=baseline_parity(),
                  infinite_kernel_mass=masses, baseline_reuse=baseline_compatibility(parity=False),
                  fast_protocol=dict(training_config=asdict(cfg), proposal_slots=PROPOSAL_SLOTS,
                                     microsteps_per_horizon=round(8/cfg.dt), decisions_per_horizon=round(8/cfg.decision_dt)))
    _json(OUTPUT_ROOT / "validation/setup.json", result)
    return result


def _sources():
    files = [ROOT / name for name in ("workflow.py", "environment.py", "specs.py")]
    files += [REPO / "cascade_ai" / name for name in ("environment.py", "native.py", "networks.py", "nominal.py", "kernel.py")]
    return {p.relative_to(REPO).as_posix(): _sha(p) for p in files}


def _signature(payload):
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def _training_identity(scenario, seed):
    return dict(scenario=asdict(scenario), seed=seed, transitions=TRAIN_TRANSITIONS,
                training_config=asdict(training_config(seed=seed)), proposal_slots=PROPOSAL_SLOTS,
                sources=_sources(), nominal_sha256=_sha(NOMINAL),
                policy="filtered PPO, fast exploratory protocol; identical budget and time grid for all configurations")


def _configure_trainer(scenario, output, seed=1, device="cuda"):
    """Use the unchanged PPO routine, with an isolated worker-local environment."""
    import torch
    from cascade_ai import native
    from . import environment
    environment.configure(scenario, proposal_slots=PROPOSAL_SLOTS)
    environment.configure_nominal(NOMINAL)
    native.core = environment
    native.OUT = Path(output)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    cfg = training_config(seed=seed, device=device)
    return native, cfg


def _merge_trace(parts, offsets):
    import numpy as np
    merged = {}
    for key in parts[0]:
        values = [part[key] for part in parts]
        if key in ("event_path", "switch_path"):
            merged[key] = np.concatenate([v + offset for v, offset in zip(values, offsets)])
        elif key.startswith("event_") or key.startswith("switch_"):
            merged[key] = np.concatenate(values)
        elif key == "t":
            for value in values[1:]:
                np.testing.assert_allclose(value, values[0])
            merged[key] = values[0]
        elif np.asarray(values[0]).ndim == 2:
            merged[key] = np.concatenate(values, axis=1)
        elif np.asarray(values[0]).ndim == 0:
            merged[key] = values[0]
        else:
            raise ValueError("Unrecognized trace field: " + key)
    return merged


def evaluate_configuration(scenario, checkpoint, output, *, paths=4096, batch=1024,
                           seed=783000000, device="cuda", burst_window=1.0, burst_threshold=3):
    """Use one common noise schedule for every configuration, save all trajectories."""
    import numpy as np
    import torch
    from cascade_ai.native import load_policy
    from . import environment
    from .reporting import burst_probability_flags
    environment.configure(scenario, proposal_slots=PROPOSAL_SLOTS)
    environment.configure_nominal(NOMINAL)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    policy = load_policy("ppo", filters=True, device=device, path=checkpoint)
    if abs(policy.cfg.dt-SIMULATION_DT)>1e-10 or abs(policy.cfg.decision_dt-DECISION_DT)>1e-10:
        raise ValueError("Checkpoint time grid is incompatible with this fast study. Train it under the current protocol.")
    receipt = dict(status="complete", scenario=asdict(scenario), paths_per_start=paths, batch_size=batch,
                   common_evaluation_seed=seed, checkpoint_sha256=_sha(checkpoint),
                   simulation_dt=SIMULATION_DT, decision_dt=DECISION_DT,
                   training_transitions=int(policy.cfg.transitions), proposal_slots=PROPOSAL_SLOTS,
                   burst=dict(window=burst_window, threshold=burst_threshold, channels="state+action", denominator="trajectories"),
                   starts={})
    for initial, label in ((1, "AI"), (0, "Human")):
        stats, traces, offsets, validity = [], [], [], []
        for batch_index, first in enumerate(range(0, paths, batch)):
            n = min(batch, paths - first)
            ev = environment.evaluate(policy, n=n, seed=seed + batch_index * 100003,
                                      device=device, initial_regime=initial, scenario=scenario, record=True,
                                      dt=SIMULATION_DT, decision_dt=DECISION_DT)
            stats.append({key: value.detach().cpu().numpy() for key, value in ev.items()
                          if torch.is_tensor(value) and value.ndim == 1})
            traces.append(ev["trace"])
            offsets.append(first)
            validity.append(ev["validity"])
            del ev
        arrays = {key: np.concatenate([part[key] for part in stats]) for key in stats[0]}
        trace = _merge_trace(traces, offsets)
        mask = trace["event_kind"] < 2
        arrays["burst"] = burst_probability_flags(trace["event_time"][mask], trace["event_path"][mask],
                                                 paths, window=burst_window, threshold=burst_threshold).astype(np.float32)
        # The trace was recorded during these same evaluations, not by separate replay.
        np.savez_compressed(output / f"{label}.npz", **arrays)
        np.savez_compressed(output / f"{label}_trace.npz", **trace)
        identity = arrays["terminal_project"].astype(float) + arrays["running"] - arrays["operating"] - arrays["rate_cost"] - arrays["switch_cost"] - 25 * arrays["qv"].astype(float)
        err = float(np.max(np.abs(identity - arrays["value"])))
        if err > .005:
            raise AssertionError("Reward decomposition does not reconcile: " + str(err))
        receipt["starts"][label] = dict(mean_objective=float(arrays["value"].mean()),
              decomposition_max_error=err, validity=validity, n=paths)
        print(json.dumps({"evaluation": scenario.id, "start": label, **receipt["starts"][label]}), flush=True)
        del stats, traces, trace, arrays
    _json(output / "receipt.json", receipt)
    return receipt


def _run_worker(args):
    from .specs import get_scenario
    import torch
    scenario = get_scenario(args.scenario)
    folder = RUNS / scenario.id
    statusfile = folder / "status.json"
    identity = _training_identity(scenario, args.seed)
    signature = _signature(identity)
    previous = _read(folder / "training_identity.json")
    if previous and previous["signature"] != signature:
        raise RuntimeError(f"Training settings/source changed for {scenario.id}. Move its generated runs folder to an archive before starting a different study version.")
    _json(folder / "training_identity.json", dict(signature=signature, **identity))
    _json(statusfile, dict(status="starting", scenario=scenario.id, updated=_now(), seed=args.seed))
    try:
        reuse = baseline_compatibility(args.seed) if scenario.id == "baseline" and args.reuse_baseline else {"compatible": False}
        trained = _read(folder / "training_receipt.json")
        best = folder / "training" / f"ppo_on_seed{args.seed}_best.pt"
        if reuse["compatible"]:
            checkpoint = BASELINE_CHECKPOINT
            _json(folder / "training_receipt.json", dict(status="complete", reused=True, compatibility=reuse,
                   signature=signature, checkpoint=str(checkpoint)))
        elif trained and trained.get("status") == "complete" and trained.get("signature") == signature and best.exists():
            checkpoint = best
        else:
            _json(statusfile, dict(status="training", scenario=scenario.id, updated=_now(), seed=args.seed))
            native, cfg = _configure_trainer(scenario, folder / "training", args.seed)
            receipt = native.train_ppo(cfg)
            checkpoint = best
            _json(folder / "training_receipt.json", dict(status="complete", reused=False, signature=signature,
                   checkpoint=str(checkpoint), receipt=receipt))
        evaluation_identity = dict(training_signature=signature, checkpoint_sha256=_sha(checkpoint), paths=args.paths,
                                   batch=args.batch, evaluation_seed=783000000,
                                   simulation_dt=SIMULATION_DT, decision_dt=DECISION_DT,
                                   training_transitions=TRAIN_TRANSITIONS, proposal_slots=PROPOSAL_SLOTS, burst_window=args.burst_window,
                                   burst_threshold=args.burst_threshold, reporting_sha256=_sha(ROOT / "reporting.py"))
        esig = _signature(evaluation_identity)
        old = _read(folder / "evaluation_identity.json")
        outputs = [folder / "evaluation" / f"{start}{suffix}.npz" for start in ("AI", "Human") for suffix in ("", "_trace")]
        if not old or old.get("signature") != esig or not all(p.exists() for p in outputs):
            _json(statusfile, dict(status="evaluating", scenario=scenario.id, updated=_now(), seed=args.seed))
            # Release the training allocations before tracing full evaluation trajectories.
            import gc
            gc.collect()
            torch.cuda.empty_cache()
            evaluate_configuration(scenario, checkpoint, folder / "evaluation", paths=args.paths, batch=args.batch,
                                   burst_window=args.burst_window, burst_threshold=args.burst_threshold)
            _json(folder / "evaluation_identity.json", dict(signature=esig, **evaluation_identity))
        _json(statusfile, dict(status="complete", scenario=scenario.id, updated=_now(), seed=args.seed,
               training_signature=signature, evaluation_signature=esig, baseline_reused=bool(reuse["compatible"])))
    except BaseException as exc:
        _json(statusfile, dict(status="failed", scenario=scenario.id, updated=_now(), error=str(exc)))
        raise


def _profile_worker(args):
    import torch
    from torch import nn
    from cascade_ai.networks import GaussianActor, RegimeNet, feature, physical
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    native, cfg = _configure_trainer("baseline", output / "training")
    # Profile real sampling and PPO updates, without development evaluation or
    # checkpoint IO disproportionately affecting these deliberately short runs.
    torch.manual_seed(760001000)
    actor = GaussianActor(cfg.hidden).to(cfg.device)
    native.initialize_switching_rate(actor, cfg.initial_nu)
    value = RegimeNet(46, 1, cfg.hidden, output_gain=1.).to(cfg.device)
    env = native.balanced_environment(cfg)
    raw = env.reset()
    ao = torch.optim.Adam(actor.parameters(), lr=cfg.actor_lr, fused=True)
    vo = torch.optim.Adam(value.parameters(), lr=cfg.critic_lr, fused=True)
    actor(feature(raw, True))
    torch.cuda.synchronize()
    (output / "ready").write_text("ready", encoding="utf-8")
    if args.barrier:
        deadline = time.monotonic() + 300
        while not Path(args.barrier).exists():
            if time.monotonic() > deadline:
                raise TimeoutError("GPU profiling start barrier timed out.")
            time.sleep(.1)
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    updates = 0
    finite = torch.ones((), device="cuda", dtype=torch.bool)
    for _ in range(args.rollouts):
        O, A, R, D, V, LP, NV = [], [], [], [], [], [], []
        for _ in range(cfg.rollout):
            with torch.no_grad():
                obs = feature(raw, True)
                action, lp, z = actor.sample(obs)
                val = value(obs).squeeze(-1)
                nxt, reward, done, _ = env.step(physical(action))
                nv = value(feature(nxt, True)).squeeze(-1)
                O.append(obs); A.append(z); R.append(reward/cfg.reward_scale)
                D.append(done.float()); V.append(val); LP.append(lp); NV.append(nv)
                raw = env.reset_done(done) if bool(done.any()) else nxt
        obs = torch.stack(O).flatten(0, 1)
        z = torch.stack(A).flatten(0, 1)
        rew, done, oldv, oldlp, nextv = map(torch.stack, (R, D, V, LP, NV))
        adv, ret = native.compute_gae(rew, done, oldv, nextv, cfg.gamma, cfg.gae_lambda)
        ret = ret.flatten().detach()
        adv = adv.flatten()
        adv = ((adv-adv.mean())/(adv.std()+1e-8)).detach()
        oldlp = oldlp.flatten()
        for _ in range(cfg.epochs):
            for j in torch.randperm(len(obs), device=cfg.device).split(cfg.batch):
                lp, entropy = actor.log_prob(obs[j], z[j])
                ratio = (lp-oldlp[j]).exp()
                aloss = -torch.minimum(ratio*adv[j], ratio.clamp(.8,1.2)*adv[j]).mean()-cfg.entropy*entropy.mean()
                ao.zero_grad(set_to_none=True); aloss.backward()
                ag = nn.utils.clip_grad_norm_(actor.parameters(),1.); ao.step()
                vl = .5*(value(obs[j]).squeeze(-1)-ret[j]).square().mean()
                vo.zero_grad(set_to_none=True); vl.backward()
                vg = nn.utils.clip_grad_norm_(value.parameters(),5.); vo.step()
                finite.logical_and_(torch.isfinite(aloss)&torch.isfinite(vl)&torch.isfinite(ag)&torch.isfinite(vg))
                updates += 1
    torch.cuda.synchronize()
    if not bool(finite):
        raise RuntimeError("Nonfinite loss or gradient in GPU profiling")
    env.check()
    _json(output / "profile.json", dict(status="complete", seconds=time.perf_counter()-started,
          transitions=cfg.worlds*cfg.rollout*args.rollouts, peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20,
          peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20, optimizer_updates=updates,
          note="Sampling and PPO update throughput only; no development evaluation, checkpoints or study results."))


def _launch(arguments, logfile):
    logfile = Path(logfile)
    logfile.parent.mkdir(parents=True, exist_ok=True)
    stream = logfile.open("w", encoding="utf-8")
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["PYTHONUNBUFFERED"] = "1"
    # A standalone module process is reliable on Windows and isolates model globals.
    try:
        process = subprocess.Popen([PYTHON, "-m", "detailed_analysis.workflow", *arguments], cwd=REPO,
                    env=env, stdout=stream, stderr=subprocess.STDOUT,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except BaseException:
        stream.close()
        raise
    return process, stream


def _stop(children):
    for process, stream in children:
        if process.poll() is None:
            process.terminate()
    for process, stream in children:
        if process.poll() is None:
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        stream.close()


def profile_parallelism(max_jobs=6, rollouts=2):
    """Measure aggregate PPO throughput at 1..max_jobs with the real batch size."""
    if max_jobs < 1 or max_jobs > 8:
        raise ValueError("max_auto_jobs must be between 1 and 8")
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    target = OUTPUT_ROOT / "profiling" / stamp
    trials = []
    print("Measuring GPU concurrency with short PPO fits; these are excluded from study results.", flush=True)
    for jobs in range(1, max_jobs + 1):
        folder = target / str(jobs)
        folder.mkdir(parents=True, exist_ok=True)
        barrier = folder / "go"
        children = []
        samples = []
        try:
            for lane in range(jobs):
                out = folder / str(lane)
                children.append(_launch(["profile", "--output", str(out), "--barrier", str(barrier),
                                         "--rollouts", str(rollouts)], folder / f"{lane}.log"))
            deadline = time.monotonic() + 240
            while not all((folder / str(lane) / "ready").exists() for lane in range(jobs)):
                if any(p.poll() is not None for p, _ in children):
                    raise RuntimeError("A profiling worker exited before CUDA initialization; see " + str(folder))
                if time.monotonic() > deadline:
                    raise TimeoutError("CUDA profiling initialization timed out")
                time.sleep(.2)
            start = time.perf_counter()
            barrier.write_text("start", encoding="utf-8")
            last_print = start
            while any(p.poll() is None for p, _ in children):
                sample = _gpu_sample()
                if sample:
                    samples.append(sample)
                if time.perf_counter() - last_print >= 20:
                    print(f"Profiling {jobs} parallel job(s): {time.perf_counter()-start:.0f}s elapsed; GPU {sample.get('utilization', '?')}%", flush=True)
                    last_print = time.perf_counter()
                time.sleep(1)
            elapsed = time.perf_counter() - start
            if any(p.returncode for p, _ in children):
                logs = "\n".join((folder / f"{i}.log").read_text(encoding="utf-8", errors="replace")[-4000:] for i in range(jobs))
                if "out of memory" in logs.lower():
                    trials.append(dict(jobs=jobs, status="out_of_memory"))
                    print(f"{jobs} parallel workers exceeded available GPU memory; using a smaller level.", flush=True)
                    break
                raise RuntimeError("GPU profile failed. See " + str(folder) + "\n" + logs[-2000:])
            results = [_read(folder / str(i) / "profile.json") for i in range(jobs)]
            transitions = sum(r["transitions"] for r in results)
            free = min((s["free_mib"] for s in samples), default=0)
            record = dict(jobs=jobs, status="complete", seconds=elapsed, transitions_per_second=transitions / elapsed,
                          minimum_free_mib=free, mean_utilization=sum(s["utilization"] for s in samples)/max(1,len(samples)), workers=results)
            trials.append(record)
            print(f"{jobs} worker(s): {record['transitions_per_second']:,.0f} transitions/s; minimum free VRAM {free:,.0f} MiB", flush=True)
            if samples and free < 768:
                break
        finally:
            _stop(children)
    valid = [t for t in trials if t["status"] == "complete" and (t["minimum_free_mib"] >= 768 or t["jobs"] == 1)]
    if not valid:
        raise RuntimeError("No GPU concurrency trial succeeded. See " + str(target))
    fastest = max(t["transitions_per_second"] for t in valid)
    # Prefer fewer workers when within 5% of the fastest measurement.
    chosen = min(t["jobs"] for t in valid if t["transitions_per_second"] >= .95 * fastest)
    receipt = dict(selected_parallel_jobs=chosen, trials=trials, timestamp=_now(), gpu=_gpu_sample(),
                   rule="highest measured aggregate throughput, 768 MiB headroom; fewer workers within 5%")
    _json(target / "summary.json", receipt)
    _json(OUTPUT_ROOT / "profiling/latest.json", receipt)
    print(f"Selected {chosen} parallel training worker(s).", flush=True)
    return receipt


def study_status():
    import pandas as pd
    from .specs import SCENARIOS
    records = []
    for scenario in SCENARIOS:
        folder = RUNS / scenario.id
        status = _read(folder / "status.json") or {"status": "not started"}
        logs = list((folder / "training").glob("*_training.json"))
        progress = _read(logs[0]) if logs else {}
        records.append(dict(configuration=scenario.id, status=status["status"],
             transitions=(progress or {}).get("actual_transitions", 0),
             best_development_objective=(progress or {}).get("best_validation_mean"),
             log=str(folder / "worker.log")))
    return pd.DataFrame(records)


def _completed(scenario, seed, paths, batch, burst_window, burst_threshold, reuse_baseline):
    folder = RUNS / scenario.id
    status = _read(folder / "status.json")
    training = _read(folder / "training_identity.json")
    evaluation = _read(folder / "evaluation_identity.json")
    receipt = _read(folder / "training_receipt.json")
    if not status or status.get("status") != "complete" or not training or not evaluation or not receipt:
        return False
    checkpoint = Path(receipt.get("checkpoint", ""))
    if not checkpoint.is_file() or _sha(checkpoint) != evaluation.get("checkpoint_sha256"):
        return False
    if training["signature"] != _signature(_training_identity(scenario, seed)):
        return False
    if bool(status.get("baseline_reused")) and not reuse_baseline:
        return False
    for key, value in dict(paths=paths, batch=batch, burst_window=burst_window, burst_threshold=burst_threshold,
                           reporting_sha256=_sha(ROOT / "reporting.py"), simulation_dt=SIMULATION_DT,
                           decision_dt=DECISION_DT, training_transitions=TRAIN_TRANSITIONS, proposal_slots=PROPOSAL_SLOTS).items():
        if evaluation.get(key) != value:
            return False
    return all((folder / "evaluation" / f"{start}{suffix}.npz").exists()
               for start in ("AI", "Human") for suffix in ("", "_trace"))


def run_study(scenario_ids=None, max_parallel="auto", seed=1, evaluation_paths=4096,
              evaluation_batch=1024, reuse_baseline=False, burst_window=1.0, burst_threshold=3, max_auto_jobs=6):
    """Run the complete one-seed study; interrupting the notebook stops its workers.

    Completed compatible configurations are skipped. Interrupted training restarts
    that configuration from the same initialization; it is not optimizer-resumed.
    """
    from .specs import SCENARIOS, get_scenario
    preflight()
    if seed < 1 or evaluation_paths < 2 or evaluation_batch < 1:
        raise ValueError("seed >= 1, evaluation_paths >= 2 and evaluation_batch >= 1 are required")
    if burst_window <= 0 or burst_threshold < 2:
        raise ValueError("Use a positive burst window and a threshold of at least two incidents")
    scenarios = list(SCENARIOS) if scenario_ids is None else [get_scenario(s) for s in scenario_ids]
    if not scenarios or len({s.id for s in scenarios}) != len(scenarios):
        raise ValueError("Select a nonempty list of unique configurations")
    if max_parallel != "auto" and (not isinstance(max_parallel, int) or not 1 <= max_parallel <= 8):
        raise ValueError("max_parallel must be 'auto' or an integer from 1 to 8")
    validate_setup()
    _json(OUTPUT_ROOT / "configurations.json", [asdict(s) for s in SCENARIOS])
    _json(OUTPUT_ROOT / "study_settings.json", dict(seed=seed, training_seeds=1,
          training_transitions=TRAIN_TRANSITIONS, proposal_slots=PROPOSAL_SLOTS, simulation_dt=SIMULATION_DT, decision_dt=DECISION_DT,
          training_config=asdict(training_config(seed=seed)), evaluation_paths=evaluation_paths,
          evaluation_batch=evaluation_batch, burst_window=burst_window, burst_threshold=burst_threshold,
          scenario_ids=[s.id for s in scenarios], max_parallel=max_parallel, evaluation_seed=783000000,
          uncertainty="90% Monte Carlo intervals conditional on one trained policy; no across-seed inference"))
    pending = [s for s in scenarios if not _completed(s,seed,evaluation_paths,evaluation_batch,burst_window,burst_threshold,reuse_baseline)]
    if not pending:
        print("All requested configurations are already complete and compatible.", flush=True)
        return study_status()
    workers = profile_parallelism(min(max_auto_jobs, len(pending)))["selected_parallel_jobs"] if max_parallel == "auto" else max_parallel
    print(f"Starting {len(pending)} configuration job(s), at most {workers} concurrently. Logs: {RUNS}", flush=True)
    active = {}
    retries = {}
    last_update = 0.
    gpu_log = []
    try:
        while pending or active:
            while pending and len(active) < workers:
                scenario = pending.pop(0)
                arguments = ["worker", "--scenario", scenario.id, "--seed", str(seed), "--paths", str(evaluation_paths),
                             "--batch", str(evaluation_batch), "--burst-window", str(burst_window), "--burst-threshold", str(burst_threshold)]
                if reuse_baseline:
                    arguments.append("--reuse-baseline")
                logfile = RUNS / scenario.id / "worker.log"
                process, stream = _launch(arguments, logfile)
                active[scenario.id] = (process, stream, scenario, logfile)
                print("Started " + scenario.id, flush=True)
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
                        print(f"GPU memory pressure in {sid}: reduced concurrency to {workers}; this incomplete job will restart.", flush=True)
                    else:
                        raise RuntimeError(f"{sid} failed; see {logfile}\n{tail[-2500:]}")
                else:
                    print("Completed " + sid, flush=True)
            if time.monotonic() - last_update > 20:
                sample = _gpu_sample()
                gpu_log.append(dict(timestamp=_now(), active=list(active), **sample))
                details = []
                for sid in active:
                    folder = RUNS / sid
                    state = _read(folder / "status.json") or {}
                    progress = _read(folder / "training" / f"ppo_on_seed{seed}_training.json") or {}
                    transitions = progress.get("actual_transitions", 0)
                    details.append(f"{sid}: {state.get('status','starting')} {transitions:,}/{TRAIN_TRANSITIONS:,}")
                print(f"GPU {sample.get('utilization','?')}%, free {sample.get('free_mib','?')} MiB | " + " | ".join(details), flush=True)
                _json(OUTPUT_ROOT / "gpu_monitor.json", gpu_log)
                last_update = time.monotonic()
            if active:
                time.sleep(1)
    except BaseException:
        _stop([(p, out) for p, out, _, _ in active.values()])
        for sid in active:
            _json(RUNS / sid / "status.json", dict(status="interrupted", scenario=sid, updated=_now(),
                  note="Completed fits are retained. Incomplete training restarts from the same seed."))
        raise
    return study_status()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    worker = sub.add_parser("worker")
    worker.add_argument("--scenario", required=True)
    worker.add_argument("--seed", type=int, default=1)
    worker.add_argument("--paths", type=int, default=4096)
    worker.add_argument("--batch", type=int, default=1024)
    worker.add_argument("--reuse-baseline", action="store_true")
    worker.add_argument("--burst-window", type=float, default=1.)
    worker.add_argument("--burst-threshold", type=int, default=3)
    profile = sub.add_parser("profile")
    profile.add_argument("--output", required=True)
    profile.add_argument("--barrier")
    profile.add_argument("--rollouts", type=int, default=2)
    sub.add_parser("validate")
    sub.add_parser("run")
    args = parser.parse_args()
    if args.command == "worker":
        _run_worker(args)
    elif args.command == "profile":
        _profile_worker(args)
    elif args.command == "validate":
        print(json.dumps(validate_setup(), indent=2))
    else:
        run_study()


if __name__ == "__main__":
    main()
