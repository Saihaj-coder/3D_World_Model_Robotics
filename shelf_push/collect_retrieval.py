"""Collect paired RGB-D action sequences for learning shelf dynamics on CPU."""

import argparse
from collections import defaultdict
from pathlib import Path
import shutil
from uuid import uuid4

import numpy as np

from .collect import SPLIT_CYCLE
from .environment import INTRINSICS
from .retrieval import Grasp, Look, OBJECT_BODY, Push, RetrievalTask


OBJECTS = ("blocker", "target_cube")
BRANCHES = ("direct_grasp", "other_view", "forward", "lateral", "miss", "empty")


def scene(seed):
    rng = np.random.default_rng(seed)
    sizes = {name: rng.uniform(lo, hi) for name, lo, hi in (
        ("blocker", [.039, .026, .037], [.053, .038, .058]),
        ("target_cube", [.018, .018, .021], [.030, .030, .035]))}
    family = ("contact", "separated", "aligned", "offset")[seed // 8 % 4]
    bx, by = rng.uniform([-.10, -.115], [.10, -.06])
    # Use the front camera's sight line to place aligned targets behind the box.
    gap = rng.uniform(.017, .055) if family == "contact" else rng.uniform(.07, .15)
    ty = by + sizes["blocker"][1] + sizes["target_cube"][1] + gap
    direction = rng.choice([-1, 1])
    dx = {"contact": rng.uniform(-.018, .018), "separated": direction*rng.uniform(.13, .17),
          "aligned": bx*(ty-by)/(by+.505), "offset": direction*rng.uniform(.04, .09)}[family]
    return family, sizes, ((bx, by), (bx+dx, ty))


def object_poses(task):
    return np.stack([np.r_[task.data.body(OBJECT_BODY[name]).xpos,
                           task.data.body(OBJECT_BODY[name]).xquat] for name in OBJECTS])


def action_fields(action):
    # Keep metric and categorical parameters separate; zero means unused here.
    vector = np.zeros(7)
    station = ""
    if isinstance(action, Look):
        station = action.station
    elif isinstance(action, Push):
        vector[:6] = [*action.start, *action.end]
    else:
        vector[:3], vector[6] = action.center, action.opening_m
    return type(action).__name__.lower(), station, vector


def commands(task, size, seed, branch, goal):
    """Scripted exploration uses simulator poses to aim; poses are saved as labels."""
    rng = np.random.default_rng(seed + 10000)
    side = "left" if rng.integers(2) else "right"
    if branch == "empty":
        yield Grasp((-.28, -.16, .04))
        return
    if branch != "direct_grasp":
        opposite = "right" if side == "left" else "left"
        yield Look(opposite if branch == "other_view" else side)
    if branch in ("forward", "lateral", "miss"):
        bx, by, bz = task.data.body("box").xpos
        sx, sy, _ = size["blocker"]
        travel = rng.uniform(.12, .21)
        offset = rng.uniform(-.65, .65)
        sign = 1 if bx <= 0 else -1
        if branch == "lateral":
            start = np.array([bx-sign*(sx+.027), by+offset*sy, min(.033, bz)])
            delta = np.array([sign*travel, 0., 0.])
        else:
            x = bx+offset*sx if branch == "forward" else -.295
            start = np.array([x, by-sy-.055, min(.033, bz)])
            delta = np.array([0., travel, 0.])
        yield Push(tuple(start), tuple(start+delta))
    center = task.data.body(OBJECT_BODY[goal]).xpos.copy()
    # A knocked or tipped object can be outside the legal grasp workspace.
    center = np.clip(center, [-.31, -.26, .018], [.31, .24, .10])
    yield Grasp(tuple(center), 2*size[goal][0] + .024)


def collect_split(path, seeds):
    rows = defaultdict(list)
    for seed in seeds:
        family, sizes, xy = scene(seed)
        task = RetrievalTask(half_sizes=sizes)
        for goal in OBJECTS:
            for branch in BRANCHES:
                before = task.reset(seed=seed, goal=goal, layout_xy=xy)
                for step, action in enumerate(commands(task, sizes, seed, branch, goal)):
                    poses = object_poses(task)
                    after, reward, done, info = task.step(action)
                    kind, station, vector = action_fields(action)
                    row = dict(seed=seed, family=family, goal=goal, branch=branch, step=step,
                               action=kind, look_station=station, action_params=vector,
                               reward=reward, done=done, status=info["status"], elapsed_s=info["elapsed_s"],
                               label_object_pose=(poses, object_poses(task)),
                               label_half_sizes=[sizes[name] for name in OBJECTS])
                    for key in ("rgb", "depth_mm", "world_from_camera", "wrist_xyz",
                                "jaw_gap_m", "station", "remaining"):
                        row[key] = (getattr(before, key), getattr(after, key))
                    for key, value in row.items():
                        rows[key].append(value)
                    before = after
                    if done:
                        break
            # Each reference can have a different crop shape. Store it once per query.
            rows[f"ref_{seed}_{goal}"] = task.references[goal]
    np.savez_compressed(path, **rows, K=INTRINSICS, objects=OBJECTS)
    print(f"{path.name}: {len(seeds)} layouts, {len(rows['action'])} transitions", flush=True)


def collect(output, layouts):
    if layouts < 32 or layouts % 32:
        raise ValueError("Use a positive multiple of 32 layouts to balance families across splits")
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    # Inherit dataset-directory permissions so a published batch is readable by Git.
    stage = output.parent / f".{output.name}-{uuid4().hex}"
    stage.mkdir()
    try:
        for split in dict.fromkeys(SPLIT_CYCLE):
            seeds = [s for s in range(layouts) if SPLIT_CYCLE[s % 8] == split]
            collect_split(stage / f"{split}.npz", seeds)
        stage.rename(output)
    finally:
        if stage.exists():
            shutil.rmtree(stage)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--layouts", type=int, default=64)
    args = parser.parse_args()
    collect(args.output, args.layouts)
