"""Check paired resets, split integrity, camera calibration and measured push outcomes."""

import argparse
from pathlib import Path

import mujoco
import numpy as np

from .collect import BRANCHES
from .environment import HEIGHT, WIDTH, Shelf


def verify(path):
    with np.load(path, allow_pickle=False) as archive:
        d = {key: archive[key] for key in archive.files}
    seeds, branches, poses = d["seed"], d["branch"], d["label_object_pose"]
    n = len(seeds)
    assert d["rgb"].shape == (n, 2, 2, HEIGHT, WIDTH, 3)
    assert d["depth_mm"].shape == (n, 2, 2, HEIGHT, WIDTH)
    assert poses.shape == (n, 2, 2, 7) and np.isfinite(poses).all()
    for seed in np.unique(seeds):
        group = np.flatnonzero(seeds == seed)
        assert sorted(branches[group]) == sorted(BRANCHES)
        assert len(set(d["split"][group])) == 1
        for key in ("rgb", "depth_mm", "label_object_pose"):
            assert np.all(d[key][group, 0] == d[key][group[0], 0])
    motion_mm = 1000 * np.linalg.norm(poses[:, 1, :, :3] - poses[:, 0, :, :3], axis=-1)
    assert np.max(motion_mm[branches == "miss"]) < 1, "No-contact control moved"
    assert np.min(motion_mm[branches != "miss", 0]) > 10, "Scripted push failed"

    # Independently backproject visible box/cube pixels onto the labeled object surface.
    model = Shelf().model
    k = d["K"]
    max_error = 0.
    checked = 0
    for i, time, view in np.ndindex(n, 2, 2):
        cam = d["world_from_camera"][view]
        for obj, geom_name in enumerate(("blocker", "target_cube")):
            geom = model.geom(geom_name)
            color = np.rint(geom.rgba[:3] * 255).astype(np.uint8)
            v, u = np.where((d["rgb"][i, time, view] == color).all(axis=-1))
            if not len(v):
                continue
            rays = np.stack(((u-k[0, 2])/k[0, 0], (v-k[1, 2])/k[1, 1], np.ones_like(u)), axis=-1)
            z = d["depth_mm"][i, time, view, v, u] / 1000
            assert np.all(z > 0)
            world = (rays * z[:, None]) @ cam[:3, :3].T + cam[:3, 3]
            pose = poses[i, time, obj]
            rotation = np.empty(9)
            mujoco.mju_quat2Mat(rotation, pose[3:])
            local = (world - pose[:3]) @ rotation.reshape(3, 3)
            delta = np.abs(local) - geom.size
            sdf = np.linalg.norm(np.maximum(delta, 0), axis=-1) + np.minimum(delta.max(axis=-1), 0)
            max_error = max(max_error, np.abs(sdf).max())
            checked += len(v)
    assert checked and max_error < .001, "Depth, labels and camera calibration disagree"
    split, counts = np.unique(d["split"], return_counts=True)
    print(f"{n} transitions, {len(np.unique(seeds))} layouts. Split counts: {dict(zip(split.tolist(), counts.tolist()))}")
    print(f"Backprojected {checked} visible object pixels. Max surface error: {max_error*1000:.3f} mm")
    print(f"Target moved >5 mm in {np.sum(motion_mm[:, 1] > 5)} transitions. "
          f"Max no-contact drift: {motion_mm[branches == 'miss'].max():.4f} mm")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    verify(parser.parse_args().dataset)
