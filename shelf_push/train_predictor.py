"""Train and evaluate milestone 1. Run python -m shelf_push.train_predictor --help."""

import argparse
import csv
import json
import warnings
from importlib.metadata import version
from pathlib import Path

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.neural_network import MLPRegressor

from .predictor import LENGTH_UNIT_M, PushPredictor, state_action_features


def fit_mlp(before, action, delta, train, validation):
    features = state_action_features(before, action)
    targets = delta.reshape(len(delta), 6) / LENGTH_UNIT_M
    trials = []
    candidates = {}
    for alpha in (.001, .03, .3):
        model = MLPRegressor(hidden_layer_sizes=(24,), activation="tanh", solver="lbfgs",
                             alpha=alpha, max_iter=3000, max_fun=30000, tol=1e-7, random_state=17)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("error", ConvergenceWarning)
                model.fit(features[train], targets[train])
        except ConvergenceWarning as warning:
            trials.append({"alpha": alpha, "status": "solver_warning", "detail": str(warning)})
            continue
        predictor = PushPredictor(model.coefs_[0], model.intercepts_[0],
                                  model.coefs_[1], model.intercepts_[1])
        val_pred = predictor.predict_delta(before[validation], action[validation])
        np.testing.assert_allclose(val_pred.reshape(-1, 6),
                                   model.predict(features[validation]) * LENGTH_UNIT_M, atol=1e-12)
        error_mm = 1000 * np.linalg.norm(val_pred - delta[validation], axis=-1).mean()
        trials.append({"alpha": alpha, "status": "converged", "iterations": model.n_iter_,
                       "validation_endpoint_mm": float(error_mm)})
        candidates[alpha] = (error_mm, predictor)
    if not candidates:
        raise RuntimeError(f"No training fit converged: {trials}")
    best_alpha = min(candidates, key=lambda alpha: candidates[alpha][0])
    return candidates[best_alpha][1], trials, best_alpha


def typical_motion(train_actions, train_delta, query_actions):
    """Use training-set mean motion for the nearest commanded travel vector."""
    travel = np.round(train_actions[:, 1] - train_actions[:, 0], 6)
    commands, groups = np.unique(travel, axis=0, return_inverse=True)
    means = np.stack([train_delta[groups == i].mean(axis=0) for i in range(len(commands))])
    query = query_actions[:, 1] - query_actions[:, 0]
    nearest = np.linalg.norm(query[:, None] - commands, axis=-1).argmin(axis=1)
    return means[nearest]


def plot_layout(path, seeds, branch, before_xyz, actions, actual, predicted):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.lines import Line2D

    seed = seeds.min()  # Fixed illustration rule, independent of model error.
    fig = Figure(figsize=(10, 4.4), layout="constrained")
    FigureCanvasAgg(fig)
    axes = fig.subplots(1, 3, sharex=True, sharey=True)
    colors = ("#2d67a7", "#c56620")
    for ax, name in zip(axes, ("left", "right", "miss")):
        i, = np.flatnonzero((seeds == seed) & (branch == name))
        start = before_xyz[i, :, :2] * 100
        command = actions[i, :, :2] * 100
        ax.plot(*command.T, ls=":", color="#555555", linewidth=2)
        ax.scatter(*command[-1], marker="^", color="#555555", s=28)
        for j, color in enumerate(colors):
            observed = start[j] + actual[i, j, :2] * 100
            forecast = start[j] + predicted[i, j, :2] * 100
            ax.plot(*np.stack((start[j], observed)).T, color=color, alpha=.55)
            ax.scatter(*start[j], marker="s", s=60, facecolor="none", edgecolor=color)
            ax.scatter(*observed, s=75, color=color)
            ax.scatter(*forecast, s=90, marker="x", color="#202020", linewidths=1.8)
        ax.set(title={"left":"Left contact", "right":"Right contact", "miss":"No contact"}[name],
               xlabel="Shelf x (cm)", aspect="equal")
        ax.grid(alpha=.17)
    axes[0].set_ylabel("Shelf y (cm)")
    handles = [Line2D([], [], marker="s", fillstyle="none", ls="", color="#444", label="Start"),
               Line2D([], [], marker="o", ls="", color=colors[0], label="Measured box"),
               Line2D([], [], marker="o", ls="", color=colors[1], label="Measured target"),
               Line2D([], [], marker="x", ls="", color="#202020", label="Predicted endpoint"),
               Line2D([], [], ls=":", color="#555", label="Fingertip command")]
    fig.suptitle(f"One held-out shelf, three pushes  ·  layout {seed}")
    fig.legend(handles=handles, loc="outside lower center", ncol=5, fontsize=9)
    fig.savefig(path, dpi=160)


def run(dataset, output):
    with np.load(dataset, allow_pickle=False) as d:
        poses, action = d["label_object_pose"], d["action_xyz"]
        splits, seeds, branches = d["split"], d["seed"], d["branch"]
    if set(splits) != {"train", "validation", "test"}:
        raise ValueError("The experiment requires train, validation, and test layouts")
    if any(len(set(splits[seeds == seed])) != 1 for seed in np.unique(seeds)):
        raise ValueError("Overlapping layout across splits")
    before = poses[:, 0]
    delta = poses[:, 1, :, :3] - before[:, :, :3]
    train, validation, test = (splits == s for s in ("train", "validation", "test"))
    model, trials, alpha = fit_mlp(before, action, delta, train, validation)
    test_delta = delta[test]
    typical = typical_motion(action[train], delta[train], action[test])
    box_only = typical.copy()
    box_only[:, 1] = 0.
    predictions = {"stationary": np.zeros_like(test_delta), "box_only": box_only,
                   "action_mean": typical, "state_action_mlp": model.predict_delta(before[test], action[test])}
    report = {"selected_alpha": alpha, "validation_trials": trials,
              "versions": {p: version(p) for p in ("numpy", "scipy", "scikit-learn", "matplotlib")},
              "splits": {}, "test": {}}
    for name in ("train", "validation", "test"):
        mask = splits == name
        report["splits"][name] = {"layouts": np.unique(seeds[mask]).tolist(), "episodes": int(mask.sum())}
    output.mkdir(parents=True, exist_ok=True)
    with (output / "test_errors.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["seed", "branch", "model", "box_endpoint_mm", "target_endpoint_mm"])
        for name, pred in predictions.items():
            error = 1000 * np.linalg.norm(pred - test_delta, axis=-1)
            report["test"][name] = {}
            for group, mask in {"all": np.ones(len(error), bool), "contact": branches[test] != "miss",
                                "miss": branches[test] == "miss"}.items():
                avg = error[mask].mean(axis=0)
                report["test"][name][group] = {"n": int(mask.sum()), "box_mm": float(avg[0]),
                                                "target_mm": float(avg[1]), "mean_mm": float(avg.mean())}
            writer.writerows(zip(seeds[test], branches[test], [name] * len(error), error[:, 0], error[:, 1]))
    plot_layout(output / "held_out_layout.png", seeds[test], branches[test], before[test, :, :3],
                action[test], test_delta, predictions["state_action_mlp"])
    model.save(output / "predictor.npz")
    (output / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("Mean test endpoint error (mm), box / target")
    for name, metrics in report["test"].items():
        print(f"{name:18} {metrics['all']['box_mm']:7.2f} / {metrics['all']['target_mm']:.2f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("datasets/push-v0.npz"))
    parser.add_argument("--output", type=Path, default=Path("results/push_v0"))
    args = parser.parse_args()
    run(args.dataset, args.output)
