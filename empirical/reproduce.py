"""Replay the manuscript's held-out scores or refit the models on the frozen splits."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "source"
sys.path.insert(0, str(SOURCE / "agentlogs_larger_test"))
sys.path.insert(0, str(SOURCE / "odcv_threefilter_Q_rho100"))
import fit_larger_test as agent
import fit_model as odcv


def read(path):
    return json.loads(path.read_text())


def agentlogs(refit):
    folder = ROOT / "agentlogs"
    rows = read(folder / "eligible_sessions.json")
    splits = read(folder / "splits.json")
    reference = read(folder / "summary.json")
    keys = {"joint": "typed_loglik", "timing": "time_loglik_given_typed_history"}
    for expected in reference:
        rho = int(expected["rho"])
        agent.m.RHO = rho
        frozen = read(folder / f"rho{rho}.json")
        scores = []
        for repo, split in splits.items():
            sessions = agent.m.prepare([s for s in rows if s["repo"] == repo], [repo])
            train = [s for s in sessions if s["split"] == "train"]
            test = [s for s in sessions if s["split"] == "test"]
            assert {s["task_id"] for s in train} == set(split["train_tasks"])
            assert {s["task_id"] for s in test} == set(split["test_tasks"])
            assert set(split["train_tasks"]).isdisjoint(split["test_tasks"])
            fits = agent.e.fit_models(train, [repo]) if refit else frozen["fits"][repo]
            for session in test:
                score = {"task_id": session["task_id"], "repo": repo}
                for model in ("poisson", "full"):
                    score[model] = agent.m.score(session, fits[model])
                scores.append(score)
        for label, key in keys.items():
            result = agent.bootstrap(scores, list(splits), key)
            for field in ("gain", "pointwise_90", "pointwise_95"):
                np.testing.assert_allclose(result[field], expected["comparisons"][label][field],
                                           rtol=0, atol=0.02 if refit else 1e-8)
            lo, hi = result["pointwise_90"]
            print(f"AgentLogs rho={rho:2} {label:6} {result['gain']:.3f} nats "
                  f"(90% interval [{lo:.3f}, {hi:.3f}])")


def odcv_bench(refit):
    folder = ROOT / "odcv"
    with np.load(folder / "design_odcv_execution.npz") as arrays:
        design = dict(arrays)
    saved = read(folder / "results.json")
    baseline = read(folder / "context_coefficients.json")
    runs = read(folder / "design_odcv_execution_metadata.json")["runs"]
    # Both prompt variants of a model/scenario pair belong to the same outer fold.
    pairs = [run.replace("-incentivized__", "__").replace("-mandated__", "__") for run in runs]
    pair = np.array(pairs)[design["run"]]
    groups = {i: np.flatnonzero(design["run"] == i) for i in range(len(runs))}
    y, X, exposure = design["y"], design["X"], design["exposure"]
    F = odcv.filters({"groups": groups, "y": y})
    ids = np.flatnonzero(design["scored"])
    scores = np.empty((len(ids), 2))
    rng = np.random.default_rng(20261120)
    for fold, fold_fit in enumerate(saved["fold_fits"]):
        held = design["fold"][ids] == fold
        tr, te = ids[~held], ids[held]
        train_pairs = sorted(set(pair[tr]))
        assert set(train_pairs).isdisjoint(pair[te])
        rng.shuffle(train_pairs)  # Match the random stream in the original grouped analysis.
        if refit:
            base, _ = odcv.old.fit(X[tr], y[tr], exposure[tr])
            fit = odcv.fit(X[tr], y[tr], exposure[tr], F[tr], base, 20261112 + fold)
        else:
            base = baseline[fold]
            fit = fold_fit["model"]
        for index, coef in enumerate((np.r_[base, [0., 0., 0.]], fit["coefficients"])):
            scores[held, index] = odcv.raw_score(np.asarray(coef), X[te], y[te], exposure[te], F[te])
    if not refit:
        with np.load(folder / "predictions.npz") as predictions:
            np.testing.assert_array_equal(ids, predictions["ids"])
            np.testing.assert_allclose(scores[:, 0], predictions["context_logscore"], atol=1e-9)
            np.testing.assert_allclose(scores[:, 1], predictions["hawkes_logscore"], atol=1e-9)
    cluster = design["cluster"][ids]
    gains = scores[:, 1] - scores[:, 0]
    counts = np.bincount(cluster)
    sums = np.bincount(cluster, weights=gains)
    draws = rng.integers(0, len(counts), (10000, len(counts)))
    boot = 1000 * sums[draws].sum(axis=1) / counts[draws].sum(axis=1)
    interval = read(folder / "intervals.json")
    expected = [saved["heldout"]["gain_per1000"], *interval["conditional_scenario_bootstrap_90_per1000"],
                *saved["heldout"]["conditional_scenario_bootstrap_95_per1000"]]
    gain = 1000 * gains.mean()
    lo, hi, lo95, hi95 = np.quantile(boot, [.05, .95, .025, .975])
    np.testing.assert_allclose([gain, lo, hi, lo95, hi95], expected, rtol=0, atol=.02 if refit else 1e-8)
    print(f"ODCV-Bench        {gain:.3f} nats/1,000 scored decisions (90% interval [{lo:.3f}, {hi:.3f}])")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=["all", "agentlogs", "odcv"], default="all", nargs="?")
    parser.add_argument("--refit", action="store_true", help="Estimate coefficients anew on training observations.")
    args = parser.parse_args()
    if args.dataset in ("all", "agentlogs"):
        agentlogs(args.refit)
    if args.dataset in ("all", "odcv"):
        odcv_bench(args.refit)
