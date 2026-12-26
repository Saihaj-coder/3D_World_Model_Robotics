"""Check matched trajectories and measure a small visual push baseline on validation."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from .collect_retrieval import BRANCHES, OBJECTS
from .localize import backproject, mask_for


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check_split(batch):
    d = {k: batch[k] for k in batch.files if not k.startswith("ref_")}
    seeds = np.unique(d["seed"])
    count = len(d["seed"])
    require(d["rgb"].shape == (count, 2, 96, 128, 3), "Bad RGB shape")
    require(d["depth_mm"].shape == (count, 2, 96, 128), "Bad depth shape")
    require((d["remaining"][:, 1] == d["remaining"][:, 0]-1).all(), "Action budget mismatch")
    require(np.array_equal(d["reward"] == 1, d["status"] == "retrieved"), "Reward mismatch")
    require(np.all(np.isfinite(d["label_object_pose"])), "Nonfinite pose")
    hidden = 0
    for seed in seeds:
        starts = np.flatnonzero((d["seed"] == seed) & (d["step"] == 0))
        require(len(starts) == len(BRANCHES)*len(OBJECTS), "Missing branches")
        for key in ("rgb", "depth_mm", "label_object_pose", "world_from_camera"):
            require(np.all(d[key][starts, 0] == d[key][starts[0], 0]), f"Unmatched reset in {key}")
        hidden += int(not mask_for(d["rgb"][starts[0], 0], "target_cube").any())
        for goal in OBJECTS:
            require(mask_for(batch[f"ref_{seed}_{goal}"], goal).any(), "Missing goal reference")
            for branch in BRANCHES:
                ix = np.flatnonzero((d["seed"] == seed) & (d["goal"] == goal) & (d["branch"] == branch))
                expected = {"direct_grasp": ["grasp"], "empty": ["grasp"],
                            "other_view": ["look", "grasp"]}.get(branch, ["look", "push", "grasp"])
                require(d["action"][ix].tolist() == expected, "Missing or out-of-order actions")
                require(np.array_equal(d["step"][ix], np.arange(len(ix))), "Broken step indices")
                require(not d["done"][ix[:-1]].any(), "Action after termination")
                for key in ("rgb", "depth_mm", "world_from_camera", "wrist_xyz", "jaw_gap_m",
                            "label_object_pose", "remaining", "station"):
                    require(np.array_equal(d[key][ix[:-1], 1], d[key][ix[1:], 0]), f"Broken sequence in {key}")
    # Count each physical push once, since both object requests replay the same push.
    push = np.flatnonzero((d["action"] == "push") & (d["goal"] == "target_cube"))
    twin = np.flatnonzero((d["action"] == "push") & (d["goal"] == "blocker"))
    for key in ("seed", "branch", "action_params", "label_object_pose"):
        require(np.array_equal(d[key][push], d[key][twin]), "Unmatched push across queries")
    motion = np.diff(d["label_object_pose"][push, :, :, :3], axis=1)[:, 0] * 1000
    distance = np.linalg.norm(motion, axis=2)
    stats = dict(layouts=len(seeds), sequences=len(seeds)*12, transitions=count,
                 hidden_cube_front_layouts=hidden, actions=dict(Counter(d["action"])),
                 outcomes=dict(Counter(d["status"])), unique_pushes=len(push),
                 pushes_moving_box_gt5mm=int((distance[:, 0] > 5).sum()),
                 pushes_moving_both_gt5mm=int((distance > 5).all(axis=1).sum()),
                 pushes_moving_neither_gt5mm=int((distance <= 5).all(axis=1).sum()))
    return d, push, motion, stats


def visual_features(d, rows):
    features = []
    for i in rows:
        start, end = d["action_params"][i, :6].reshape(2, 3)
        row = [*start, *(end-start)]
        for name in OBJECTS:
            mask = mask_for(d["rgb"][i, 0], name)
            points = backproject(mask, d["depth_mm"][i, 0], d["K"], d["world_from_camera"][i, 0])
            offset = np.median(points, axis=0)-start if len(points) else np.zeros(3)
            row.extend([*offset, np.log1p(len(points))])
        features.append(row)
    return np.array(features)


def learning_curve(train, validation):
    x, y, ids = train
    vx, vy, _ = validation
    def error(prediction):
        return round(float(np.linalg.norm((prediction-vy).reshape(-1, 2, 3), axis=2).mean()), 2)
    curve = {"stationary_mm": error(np.zeros_like(vy)),
             "action_only_mm_by_train_layouts": {}, "rgbd_action_mm_by_train_layouts": {}}
    seeds = np.random.default_rng(42).permutation(np.unique(ids))
    for n in sorted({8, 16, len(seeds)//2, len(seeds)}):
        ix = np.isin(ids, seeds[:n])
        mean = x[ix].mean(axis=0)
        scale = np.maximum(x[ix].std(axis=0), 1e-6)
        design = (x[ix]-mean)/scale
        targets = y[ix]
        for key, width in (("action_only", 6), ("rgbd_action", x.shape[1])):
            a = design[:, :width]
            weights = np.linalg.solve(a.T @ a + np.eye(width), a.T @ (targets-targets.mean(axis=0)))
            pred = ((vx-mean)/scale)[:, :width] @ weights + targets.mean(axis=0)
            curve[key+"_mm_by_train_layouts"][n] = error(pred)
    return curve


def evaluate(directory):
    report, used, learning = {}, set(), {}
    for split in ("train", "validation", "test"):
        with np.load(directory / f"{split}.npz", allow_pickle=False) as batch:
            d, push, motion, report[split] = check_split(batch)
            seeds = set(d["seed"])
            require(seeds.isdisjoint(used), "Layout leakage between splits")
            used.update(seeds)
            if split != "test":
                learning[split] = visual_features(d, push), motion.reshape(len(push), 6), d["seed"][push]
            del d
    report["validation_curve"] = learning_curve(learning["train"], learning["validation"])
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    result = json.dumps(evaluate(args.directory), indent=2) + "\n"
    print(result)
    if args.report:
        args.report.write_text(result, encoding="utf-8")
