"""Generate matched one-action episodes. Run from the repository root with -m."""

import argparse
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from .environment import HOME, INTRINSICS, Shelf


BRANCHES = ("left", "right", "miss")
SPLIT_CYCLE = ("train",) * 6 + ("validation", "test")


def collect(output, layouts):
    shelf = Shelf()
    rows = {key: [] for key in ("seed", "split", "branch", "action_xyz", "rgb",
                                 "depth_mm", "label_object_pose")}
    for seed in range(layouts):
        for branch in BRANCHES:
            shelf.reset(seed)
            rgb_before, depth_before = shelf.observe()
            pose_before = shelf.poses()
            action = shelf.push(branch)
            rgb_after, depth_after = shelf.observe()
            rows["seed"].append(seed)
            rows["split"].append(SPLIT_CYCLE[seed % len(SPLIT_CYCLE)])
            rows["branch"].append(branch)
            rows["action_xyz"].append(action)
            rows["rgb"].append((rgb_before, rgb_after))
            rows["depth_mm"].append((depth_before, depth_after))
            rows["label_object_pose"].append((pose_before, shelf.poses()))
    output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=output.parent, delete=False) as temp:
        temporary_path = Path(temp.name)
    try:
        with temporary_path.open("wb") as f:
            np.savez_compressed(f, **rows, K=INTRINSICS,
                                world_from_camera=np.stack([cam.pose for cam in shelf.cameras]),
                                pusher_home_xyz=HOME)
        # Linking publishes the finished batch atomically and preserves an existing file.
        os.link(temporary_path, output)
    finally:
        temporary_path.unlink(missing_ok=True)
    print(f"Saved {layouts * len(BRANCHES)} transitions to {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--layouts", type=int, default=32)
    args = parser.parse_args()
    if args.layouts < 1 or args.output.exists():
        parser.error("Choose a new output path and at least one layout")
    collect(args.output, args.layouts)
