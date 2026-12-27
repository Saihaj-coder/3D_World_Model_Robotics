"""Render the architecture using the trained checkpoint's selected architecture and a held-out view."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np


def render(output, dataset):
    metrics = json.loads((output / "metrics.json").read_text())
    graph = metrics["selected"] == "graph"
    with np.load(output / "held_out.npz") as saved, np.load(dataset) as data:
        j = next(j for j, i in enumerate(saved["row"]) if data["action"][i] == "push"
                 and data["branch"][i] == "forward")
        row = saved["row"][j]
        image, depth = data["rgb"][row, 0], data["depth_mm"][row, 0]
        truth = np.diff(data["label_object_pose"][row, :, :, :3], axis=0)[0]
        estimate = saved["delta_m"][j]

    fig = plt.figure(figsize=(16.8, 10.2), facecolor="#f6f5f0")
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, 168), ylim=(102, 0))
    ax.set_axis_off()
    ink, teal, amber = "#152d38", "#096a63", "#a84b20"
    def box(x, y, w, h, fill, edge="#c4cfca"):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=.12,rounding_size=1.2",
                                    linewidth=1, edgecolor=edge, facecolor=fill))
    def label(x, y, s, size=12, color=ink, bold=False, **kw):
        ax.text(x, y, s, va="top", color=color, fontsize=size, fontweight="bold" if bold else "normal",
                linespacing=1.42, **kw)
    def arrow(x, y, xx, yy):
        ax.annotate("", (xx, yy), (x, y), arrowprops=dict(arrowstyle="-|>", color="#687e7a",
                    mutation_scale=14, lw=1.5, shrinkA=1, shrinkB=1))
    def picture(x, y, w, h, a, **kwargs):
        view = fig.add_axes([x/168, 1-(y+h)/102, w/168, h/102])
        view.imshow(a, interpolation="nearest", **kwargs)
        view.set_axis_off()
    label(4, 3, "How a wrist view becomes a forecast", 29, bold=True)
    label(4, 10, "One observation now  +  one proposed command  →  one predicted transition in shelf coordinates", 15)
    for x, s in [(4, "OBSERVE"), (37, "ENCODE"), (78, "FUSE & INTERACT"), (122, "PREDICT")]:
        label(x, 18, s, 12, teal, True)
    box(4, 23, 27, 16, "white")
    picture(5, 24, 15, 13, image)
    label(20, 27, "Wrist\nRGB", 12, bold=True)
    box(4, 43, 27, 16, "white")
    picture(5, 44, 15, 13, np.ma.masked_equal(depth, 0), cmap="viridis_r")
    label(20, 47, "Metric\ndepth", 12, bold=True)
    box(4, 63, 27, 13, "white")
    label(6, 65, "Candidate action", 13, bold=True)
    label(6, 70, "Look · push · grasp", 11)
    for y in (31, 51, 69):
        arrow(31.5, y, 36.5, y)
    for y, h, title, body in [
        (23, 16, "Frozen DINOv2-S/14", "224 × 224 RGB → 16 × 16 patches\nPool by object mask → 384 values\nLearned projection → 12 values"),
        (43, 16, "Measured 3D geometry", "Mask pixels → backproject depth\nCamera pose → shelf coordinates\n16 values per object, including ID"),
        (63, 13, "Action & wrist encoder", "31 command and context values\nSmall MLP → 24 values")]:
        box(37, y, 35, h, "#e5f3ee")
        label(39, y+1.6, title, 14, bold=True)
        label(39, y+6, body, 10.7)
    box(78, 23, 37, 53, ink, ink)
    for y in (31, 51, 69):
        arrow(72.5, y, 77.5, y)
    label(80.5, 27, "One vector per object", 16, "white", True)
    label(80.5, 34, "12 appearance + 16 geometry\n+ 24 action = 52 values", 12, "#dcf0ea")
    label(80.5, 45, "Shared MLP → 32 each", 13, "white", True)
    ax.plot([80.5,112.5], [52,52], color="#597079", lw=1)
    label(80.5, 55, "Object interaction", 15, "white", True)
    label(80.5, 61, ("Each object receives a learned\nmessage from the other, then\nupdates its own vector." if graph
                       else "Join the two vectors → MLP.\nSplit the result and add it\nback to each object's vector."), 12, "#dcf0ea")
    for y, title, body in [(23,"3D object motion","Two XYZ displacements in meters.\nPush and grasp use separate outputs.\nLook carries positions forward."),
                           (43,"Next-view visibility","For each object, probability that\nat least 12 pixels will be visible\nafter the action."),
                           (63,"Grasp success","Probability of lifting and extracting\nthe requested object.")]:
        h = 13 if y == 63 else 16
        box(122, y, 42, h, "#fcf0df")
        arrow(115.5, y+h/2, 121.5, y+h/2)
        label(124, y+1.6, title, 14, amber, True)
        label(124, y+6, body, 11)
    box(4, 80, 160, 18, "white")
    label(6, 82, "What teaches the predictor?", 15, bold=True)
    label(6, 88, "Recorded pose changes supervise motion. The next RGB mask supervises visibility.\nThe simulator's extraction reward supervises grasp success.", 11.5)
    ax.plot([95,95], [82,96], color="#c4cfca", lw=1)
    label(98, 82, f"Held-out push · dataset row {row}", 14, amber, True)
    label(98, 88, "Motion magnitude (blue box / orange cube)\n"
          + "Predicted  %.0f / %.0f mm     Measured  %.0f / %.0f mm" %
          (*np.linalg.norm(estimate*1000,axis=1), *np.linalg.norm(truth*1000,axis=1)), 11.5)
    fig.savefig(output / "architecture.png", dpi=155)
    plt.close(fig)


if __name__ == "__main__":
    render(Path("results/visual_v1"), Path("datasets/retrieval-v1/test.npz"))
