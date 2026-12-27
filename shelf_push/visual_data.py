"""Build predictor inputs from before observations, then attach independent targets."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from .localize import OBJECTS, mask_for
from .visual_state import KINDS, VisualEncoder, geometry


def encode_split(path, encoder):
    with np.load(path, allow_pickle=False) as archive:
        d = {k: archive[k] for k in archive.files}
    rows, seen = defaultdict(list), set()
    for i, kind in enumerate(d["action"]):
        seed, goal = d["seed"][i], d["goal"][i]
        params, station = d["action_params"][i], d["look_station"][i]
        # Distinct goal requests can replay the same physical action from the same state.
        key = (seed, kind, d["station"][i, 0], station, params.tobytes(),
               d["rgb"][i, 0].tobytes(), d["depth_mm"][i, 0].tobytes(),
               goal if kind == "grasp" else "")
        if key in seen:
            continue
        seen.add(key)
        reference = d[f"ref_{seed}_{goal}"]
        requested = max(OBJECTS, key=lambda name: mask_for(reference, name).sum())
        nodes, appearance, command = encoder.encode(
            d["rgb"][i, 0], d["depth_mm"][i, 0], d["K"], d["world_from_camera"][i, 0],
            d["wrist_xyz"][i, 0], d["jaw_gap_m"][i, 0], kind, params, station, requested)
        before, after = d["label_object_pose"][i, :, :, :3]
        visible = [mask_for(d["rgb"][i, 1], name).sum() >= 12 for name in OBJECTS]
        # Privileged diagnostic only. It lives in a separate array and model variant.
        oracle = geometry(before, 2*d["label_half_sizes"][i], [100, 100], params, kind)
        for k, v in dict(nodes=nodes, appearance=appearance, command=command, oracle=oracle,
                         kind=KINDS.index(kind), delta=after-before, visibility=visible,
                         success=d["reward"][i], seed=seed, row=i).items():
            rows[k].append(v)
    return {k: np.array(v) for k, v in rows.items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=Path("data/dinov2-small.onnx"))
    parser.add_argument("--dataset", type=Path, default=Path("datasets/retrieval-v1"))
    parser.add_argument("--output", type=Path, default=Path("data/visual-features"))
    args = parser.parse_args()
    encoder = VisualEncoder(args.weights)
    args.output.mkdir(parents=True, exist_ok=True)
    for split in ("train", "validation", "test"):
        rows = encode_split(args.dataset / f"{split}.npz", encoder)
        np.savez_compressed(args.output / f"{split}.npz", **rows)
        print(split, len(rows["kind"]), "unique examples", flush=True)
