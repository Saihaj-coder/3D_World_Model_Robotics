"""Paired goal interventions on fresh shelves with a frozen model and six real actions."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from .collect_retrieval import OBJECTS, object_poses, scene
from .localize import mask_for
from .mpc import MPC, blocked, fit_grasp_table, reachable
from .retrieval import Grasp, Look, Push, RetrievalTask
from .run_retrieval import GeometricPolicy
from .visual_state import VisualEncoder
from .visual_world import WorldModel


OBJECTIVES = ("retrieval", "target_information", "scene_information")
ACTION = {"look": Look, "push": Push, "grasp": Grasp}
ROOT = Path(__file__).resolve().parents[1]


def fingerprint(*arrays):
    digest = hashlib.sha256()
    for a in arrays:
        value = np.ascontiguousarray(a)
        digest.update(str((value.dtype, value.shape)).encode())
        digest.update(value.tobytes())
    return digest.hexdigest()


def serialize(action):
    return {"kind": type(action).__name__.lower(), "params": asdict(action)} if action else {"kind": "stop", "params": {}}


def deserialize(command):
    return None if command["kind"] == "stop" else ACTION[command["kind"]](**command["params"])


def legal(action):
    if isinstance(action, Grasp):
        return reachable(np.array(action.center)) and .014 <= action.opening_m <= .136
    if isinstance(action, Push):
        start, end = np.array(action.start), np.array(action.end)
        return reachable(start) and reachable(end) and .01 <= np.linalg.norm(end-start) <= .23
    return isinstance(action, Look)


def state_diagnostic(task, sizes, goal):
    """Evaluation-only geometric controller supplied the true centers and per-scene sizes."""
    i = OBJECTS.index(goal)
    target, other = object_poses(task)[[i, 1-i], :3]
    width = sizes[OBJECTS[1-i]][0]
    if blocked(target, other, width):
        direction = -1 if other[0] <= target[0] else 1
        start = np.array([other[0]-direction*(width+.026), other[1], np.clip(other[2], .018, .034)])
        end = start.copy()
        end[0] = np.clip(start[0]+direction*.18, -.31, .31)
        return Push(tuple(start), tuple(end))
    return Grasp(tuple(target), 2*sizes[goal][0]+.024)


def episode(task, seed, family, xy, sizes, goal, policy, method, expected_reset, force=None):
    obs = task.reset(seed=seed, layout_xy=xy, goal=goal)
    reset = fingerprint(task.data.qpos, task.data.qvel, task.data.ctrl, task.data.qacc_warmstart,
                        obs.rgb, obs.depth_mm, obs.K, obs.world_from_camera, obs.wrist_xyz, obs.jaw_gap_m)
    if expected_reset is not None and reset != expected_reset:
        raise RuntimeError(f"Unmatched physical reset for seed {seed}")
    pixels = {name: int(mask_for(obs.rgb, name).sum()) for name in OBJECTS}
    reference = fingerprint(obs.goal_rgb)
    steps, menu = [], []
    travel = np.zeros(2)
    initial = object_poses(task)[:, :3]
    before = initial
    status, success, camera_mm = "no_candidate", False, 0.
    while not task.done:
        start = perf_counter()
        proposed = (state_diagnostic(task, sizes, goal) if method == "full_state" else policy.decide(obs))
        latency = perf_counter()-start
        if not steps:
            if isinstance(policy, MPC):
                menu = [dict(kind=p["first"], params=p["command"], score=p["score"],
                             known_goal=p["known_goal"], utilities=p["utilities"]) for p in policy.trace]
            action = proposed if force is None else deserialize(force)
            first = serialize(action)
        else:
            action = proposed
        if action is None or not legal(action):
            status = "no_candidate" if action is None else "unreachable_command"
            break
        camera_before = obs.world_from_camera[:3, 3]
        obs, reward, _, info = task.step(action)
        after = object_poses(task)[:, :3]
        motion = 1000*np.linalg.norm(after-before, axis=1)
        travel += motion
        camera_mm += 1000*np.linalg.norm(obs.world_from_camera[:3,3]-camera_before)
        before = after
        success, status = bool(reward), info["status"]
        steps.append(dict(**serialize(action), status=status, motion_mm=motion.tolist(),
                          planning_ms=1000*latency, simulated_s=info["elapsed_s"]))
        if isinstance(policy, MPC):
            policy.record_execution(action, info)
    return dict(seed=seed, family=family, goal=goal, method=method, initial_digest=reset,
                reference_digest=reference, initial_pixels=pixels, first=first, first_menu=menu,
                steps=steps, success=success, status=status, travel_mm=travel.tolist(),
                net_mm=(1000*np.linalg.norm(before-initial, axis=1)).tolist(),
                other_mm=travel[1-OBJECTS.index(goal)], camera_endpoint_travel_mm=camera_mm)


def run_shelf(seed):
    torch.set_num_threads(1)
    family, sizes, xy = scene(seed)
    task = RetrievalTask(half_sizes=sizes)
    model = WorldModel.load(ROOT/"results/visual_v1/world.pt")
    encoder = VisualEncoder(ROOT/"data/dinov2-small.onnx")
    table = fit_grasp_table(ROOT/"datasets/retrieval-v1/train.npz")
    rows, own = [], {}
    reset = None
    def run(goal, method, force=None):
        if method in ("full_state", "geometric"):
            policy = GeometricPolicy() if method == "geometric" else None
        else:
            objective = method if method in OBJECTIVES else "retrieval"
            policy = MPC(model, encoder, table, objective=objective)
        row = episode(task, seed, family, xy, sizes, goal, policy, method, reset, force)
        rows.append(row)
        return row

    for method in (*OBJECTIVES, "geometric", "full_state"):
        for goal in OBJECTS:
            row = run(goal, method)
            reset = row["initial_digest"]
            if method == "retrieval":
                own[goal] = row
    if own[OBJECTS[0]]["reference_digest"] == own[OBJECTS[1]]["reference_digest"]:
        raise RuntimeError("Queries must use distinct references")
    for goal, opposite in zip(OBJECTS, reversed(OBJECTS)):
        donor = own[opposite]["first"]
        run(goal, "opposite_command", force=donor)
        if donor["kind"] != own[goal]["first"]["kind"]:
            valid = [p for p in own[goal]["first_menu"] if p["kind"] == donor["kind"]]
            if valid:
                candidate = max(valid, key=lambda p: p["score"])
                run(goal, "opposite_primitive", force={"kind": candidate["kind"], "params": candidate["params"]})
    return rows


def run(start, count, workers, output):
    if start < 64 or min(count, workers) < 1:
        raise ValueError("Use fresh seeds >=64 and positive counts")
    output.mkdir(parents=True, exist_ok=True)
    path = output/"trials.jsonl"
    temp = output/"trials.partial"
    seeds = range(start, start+count)
    with ProcessPoolExecutor(max_workers=workers) as executor, temp.open("w", encoding="utf-8") as f:
        for i, rows in enumerate(executor.map(run_shelf, seeds), 1):
            for row in rows:
                f.write(json.dumps(row, separators=(",", ":"), allow_nan=False)+"\n")
            if i % 8 == 0 or i == count:
                print(f"{i}/{count} paired layouts complete", flush=True)
    temp.replace(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", type=int, default=64)
    parser.add_argument("--count", type=int, default=64)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--output", type=Path, default=ROOT/"results/goal_swap_v1")
    args = parser.parse_args()
    run(args.start, args.count, args.workers, args.output)
