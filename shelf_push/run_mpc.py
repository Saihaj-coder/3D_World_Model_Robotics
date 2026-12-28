"""Compare horizon-two MPC with the geometric policy on matched physical retrievals."""

import argparse
from collections import Counter
from dataclasses import asdict
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from .collect_retrieval import scene
from .mpc import MPC, fit_grasp_table, reachable
from .retrieval import Grasp, LAYOUTS, OBJECT_BODY, Push, RetrievalTask
from .run_retrieval import GeometricPolicy
from .visual_state import VisualEncoder
from .visual_world import WorldModel


METHODS = ("mpc", "stationary_push", "geometric")


class StationaryPush:
    """Matched ablation: preserve visibility forecasts, remove predicted push displacement."""
    def __init__(self, model):
        self.model = model

    def forecast(self, encoder, obs, action):
        prediction = self.model.forecast(encoder, obs, action)
        if isinstance(action, Push):
            prediction["delta_xyz_m"] = np.zeros((2, 3))
        return prediction


def play(task, policy, layout, seed, goal, xy=None):
    obs = task.reset(layout=layout, seed=seed, goal=goal, layout_xy=xy)
    non_goal = next(body for name, body in OBJECT_BODY.items() if name != goal)
    steps = []
    success = False
    status = "no_candidate"
    disturbance = 0.
    while not task.done:
        start = perf_counter()
        action = policy.decide(obs)
        elapsed = perf_counter()-start
        if action is None:
            status = "no_candidate"
            break
        if isinstance(action, Grasp) and not reachable(np.asarray(action.center)):
            status = "unreachable_command"
            break
        if isinstance(action, Push) and not all(reachable(np.asarray(p)) for p in (action.start, action.end)):
            status = "unreachable_command"
            break
        # Evaluation-only measurement. The policy only receives obs and execution status.
        before = task.data.body(non_goal).xpos.copy()
        obs, reward, _, info = task.step(action)
        disturbance += np.linalg.norm(task.data.body(non_goal).xpos-before)
        step = dict(action=type(action).__name__.lower(), command=asdict(action),
                    status=info["status"], simulated_s=info["elapsed_s"], planning_s=elapsed)
        if isinstance(policy, MPC):
            step["plans"] = policy.trace
            policy.record_execution(action, info)
        steps.append(step)
        success, status = bool(reward), info["status"]
    return dict(seed=int(seed), goal=goal, success=success, status=status,
                non_goal_motion_m=float(disturbance), steps=steps)


def run(args):
    torch.set_num_threads(2)
    table = fit_grasp_table(args.dataset / "train.npz")
    model = WorldModel.load(args.checkpoint)
    encoder = VisualEncoder(args.weights)
    trials = []
    for split in args.splits:
        if split == "fixtures":
            cases = [(layout, seed, None, None) for seed in range(4) for layout in LAYOUTS]
        else:
            with np.load(args.dataset / f"{split}.npz") as d:
                seeds = np.unique(d["seed"])
            cases = [(family, seed, sizes, xy) for seed in seeds for family,sizes,xy in [scene(seed)]]
        for family, seed, sizes, xy in cases:
            task = RetrievalTask(half_sizes=sizes)
            for goal in OBJECT_BODY:
                for method in METHODS:
                    if method == "geometric":
                        policy = GeometricPolicy()
                    else:
                        transition = model if method == "mpc" else StationaryPush(model)
                        policy = MPC(transition, encoder, table)
                    trial = play(task, policy, family if xy is None else "direct", seed, goal, xy)
                    trials.append(dict(split=split, family=family, method=method, **trial))
    summary = {}
    for split in args.splits:
        summary[split] = {}
        for method in METHODS:
            group = [r for r in trials if (r["split"], r["method"]) == (split, method)]
            summary[split][method] = dict(trials=len(group), successes=sum(r["success"] for r in group),
                mean_actions=np.mean([len(r["steps"]) for r in group]),
                mean_non_goal_motion_mm=1000*np.mean([r["non_goal_motion_m"] for r in group]),
                first_actions=dict(Counter(r["steps"][0]["action"] if r["steps"] else "stop" for r in group)))
    args.output.mkdir(parents=True, exist_ok=True)
    for name, value in (("metrics", {"grasp_table": table, "results": summary}), ("trials", trials)):
        (args.output / f"{name}.json").write_text(json.dumps(value, indent=2, allow_nan=False)+"\n",
                                                   encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--splits", nargs="+", choices=("fixtures", "validation", "test"),
                        default=["fixtures", "validation", "test"])
    parser.add_argument("--output", type=Path, default=Path("results/mpc_v1"))
    parser.add_argument("--dataset", type=Path, default=Path("datasets/retrieval-v1"))
    parser.add_argument("--checkpoint", type=Path, default=Path("results/visual_v1/world.pt"))
    parser.add_argument("--weights", type=Path, default=Path("data/dinov2-small.onnx"))
    run(parser.parse_args())
