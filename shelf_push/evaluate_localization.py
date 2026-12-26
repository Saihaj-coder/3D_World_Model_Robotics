"""Evaluate center estimates from front, oblique and combined RGB-D views."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from .localize import OBJECTS, cuboid_half_sizes, fit_center, object_views


VIEWS = {"front": [0], "oblique": [1], "fused": [0, 1]}


def score_rows(rows):
    scores = {}
    for name in OBJECTS:
        scores[name] = {}
        for view in VIEWS:
            group = [r for r in rows if r["object"] == name and r["views"] == view]
            found = [r for r in group if r["fit_mm"] is not None]
            errors = [r["fit_mm"] for r in found]
            scores[name][view] = {
                "estimated": len(found), "captures": len(group),
                "zero_pixels": sum(r["pixels"] == 0 for r in group),
                "mean_mm": float(np.mean(errors)) if found else None,
                "median_mm": float(np.median(errors)) if found else None,
                "max_mm": max(errors, default=None),
                "bounds_mean_mm": float(np.mean([r["bounds_mm"] for r in found])) if found else None,
            }
    return scores


def plot_example(path, row, rgb, depth, poses, cam, K, centers):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    i, t = row["episode"], row["time"]
    actual = poses[i, t, 1, :3]
    estimated = centers[i, t, 1]
    fig = Figure(figsize=(11.5, 3.7), layout="constrained")
    FigureCanvasAgg(fig)
    axes = fig.subplots(1, 3)
    for v, ax in enumerate(axes[:2]):
        ax.imshow(rgb[i, t, v], interpolation="nearest")
        for point, marker, color, label in [(actual, "o", "white", "True target center"),
                                            (estimated, "+", "black", "Fused estimate")]:
            camera_xyz = (point - cam[v, :3, 3]) @ cam[v, :3, :3]
            px, py, z = K @ camera_xyz
            ax.plot(px/z, py/z, marker=marker, linestyle="", markerfacecolor="none",
                    markersize=12, markeredgewidth=2, color=color, label=label)
        ax.set(title=("Front RGB", "Oblique RGB")[v])
        ax.set_axis_off()
    handles, labels = axes[0].get_legend_handles_labels()
    top = axes[2]
    views = object_views(rgb[i, t], depth[i, t], K, cam, "target_cube")
    for view in views:
        top.scatter(view.points[:, 0]*1000, view.points[:, 1]*1000, s=14, color="#c56620", alpha=.6)
    top.plot(*(actual[:2]*1000), "o", color="#385876", markerfacecolor="none", markersize=12)
    top.plot(*(estimated[:2]*1000), "+", color="black", markersize=12, markeredgewidth=2)
    top.set(title=f"Top view · {row['pixels']} target pixels", xlabel="Shelf x (mm)", ylabel="Shelf y (mm)",
            aspect="equal", xlim=actual[0]*1000 + np.array([-40, 40]),
            ylim=actual[1]*1000 + np.array([-40, 40]))
    top.grid(alpha=.2)
    fig.legend(handles, labels, loc="outside lower center", ncol=2, facecolor="#b3b3b3")
    fig.suptitle(f"Largest held-out target error  ·  layout {row['seed']}  ·  "
                 f"{row['branch']}  ·  {row['fit_mm']:.1f} mm")
    fig.savefig(path, dpi=160)


def run(dataset, output):
    with np.load(dataset, allow_pickle=False) as d:
        rgb, depth, K, cam = (d[k] for k in ("rgb", "depth_mm", "K", "world_from_camera"))
        poses, seeds, branches, splits = (d[k] for k in ("label_object_pose", "seed", "branch", "split"))
    if set(splits) != {"train", "validation", "test"}:
        raise ValueError("Expected the published layout splits")
    sizes = cuboid_half_sizes()
    centers = np.full((len(seeds), 2, len(OBJECTS), 3), np.nan)
    counts = np.zeros((len(seeds), 2, len(OBJECTS), 2), int)
    rows = []
    for seed in np.unique(seeds):
        group = np.flatnonzero(seeds == seed)
        if len(set(splits[group])) != 1:
            raise ValueError(f"Layout {seed} is shared across splits")
        first = group[0]
        if not (np.all(rgb[group, 0] == rgb[first, 0]) and np.all(depth[group, 0] == depth[first, 0])):
            raise ValueError(f"Layout {seed} has inconsistent initial captures")
        # Each layout has one common reset and a separate outcome for each branch.
        captures = [(first, 0), *((i, 1) for i in group)]
        for i, t in captures:
            for j, name in enumerate(OBJECTS):
                evidence = object_views(rgb[i, t], depth[i, t], K, cam, name)
                counts[i, t, j] = [len(v.points) for v in evidence]
                for view_name, indices in VIEWS.items():
                    estimate = fit_center([evidence[v] for v in indices], sizes[name])
                    if view_name == "fused":
                        centers[i, t, j] = estimate.fitted_center
                    row = {"seed": int(seed), "episode": int(i), "time": t,
                           "branch": str(branches[i]) if t else "reset", "split": str(splits[i]),
                           "object": name, "views": view_name, "pixels": estimate.pixels}
                    # The scoring target enters only after producing the estimate.
                    for method, xyz in [("fit", estimate.fitted_center), ("bounds", estimate.bounds_center)]:
                        row[method + "_mm"] = (float(1000 * np.linalg.norm(xyz - poses[i, t, j, :3]))
                                               if np.isfinite(xyz).all() else None)
                    rows.append(row)
        centers[group, 0] = centers[first, 0]
        counts[group, 0] = counts[first, 0]

    output.mkdir(parents=True, exist_ok=True)
    with (output / "capture_errors.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    np.savez_compressed(output / "fused_centers.npz", center_xyz_m=centers, pixels_per_view=counts,
                        seed=seeds, branch=branches, split=splits)
    metrics = {s: score_rows([r for r in rows if r["split"] == s]) for s in ("train", "validation", "test")}
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    examples = [r for r in rows if r["split"] == "test" and r["object"] == "target_cube"
                and r["views"] == "fused" and r["fit_mm"] is not None]
    if examples:
        plot_example(output / "test_example.png", max(examples, key=lambda r: r["fit_mm"]),
                     rgb, depth, poses, cam, K, centers)
    print(json.dumps(metrics["test"], indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("datasets/push-v0.npz"))
    parser.add_argument("--output", type=Path, default=Path("results/rgbd_v0"))
    args = parser.parse_args()
    run(args.dataset, args.output)
