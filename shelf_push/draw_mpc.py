"""Plot measured wrist views beside the actual horizon-two candidate scores."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .retrieval import Grasp, Look, Push, RetrievalTask


def label(plan):
    if plan["first"] == "grasp":
        return "Grasp now"
    if plan["first"] == "look":
        return f"Look {plan['command']['station']} → grasp"
    dx = plan["command"]["end"][0] - plan["command"]["start"][0]
    side = "right" if dx > 0 else "left"
    return f"Push {side} {abs(dx)*100:.0f} cm → grasp"


def render(directory):
    trials = json.loads((directory / "trials.json").read_text())
    fig, panels = plt.subplots(2, 3, figsize=(14, 7.5), gridspec_kw={"width_ratios": [1, 1.7, 1]})
    fig.subplots_adjust(top=.85, bottom=.09, left=.035, right=.98, hspace=.34, wspace=.47)
    fig.suptitle("Which first action makes a grasp possible?", fontsize=21, x=.035, ha="left")
    fig.text(.035, .905, "Orange cube requested   ·   Two-step planning horizon   ·   Same checkpoint and costs for both shelves",
             fontsize=11, color="#405461")
    for axes, layout in zip(panels, ("peek", "blocked")):
        trial = next(r for r in trials if r["method"] == "mpc" and r["split"] == "fixtures" and
                     r["family"] == layout and r["seed"] == 0 and r["goal"] == "target_cube")
        first, second = trial["steps"][:2]
        task = RetrievalTask()
        obs = task.reset(layout, 0, "target_cube")
        axes[0].imshow(obs.rgb, interpolation="nearest")
        title = "Hidden cube" if layout == "peek" else "Obstructed approach"
        axes[0].set_title(title + "\nActual front view", fontsize=12, loc="left")
        axes[0].axis("off")
        plans = first["plans"]
        scores = [c["score"] for c in plans]
        best = np.argmax(scores)
        ax = axes[1]
        bounds = ax.get_position()
        ax.set_position([bounds.x0+.025, bounds.y0, bounds.width, bounds.height])
        ax.barh(range(len(plans)), scores,
                color=["#117669" if i == best else "#b6c5cb" for i in range(len(plans))])
        ax.axvline(0, color="#354e57", lw=.8)
        ax.set_yticks(range(len(plans)), [label(c) for c in plans], fontsize=9)
        ax.invert_yaxis()
        ax.set_xlim(-.55,.57)
        ax.set_title("Forecast score before execution", loc="left", fontsize=12)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
        for i, score in enumerate(scores):
            positive = score >= 0
            ax.text(score+(.012 if positive else -.012), i, f"{score:.3f}",
                    va="center", ha="left" if positive else "right", fontsize=8)
        command = {"look": Look, "push": Push, "grasp": Grasp}[first["action"]](**first["command"])
        after, _, _, info = task.step(command)
        if first["status"] != info["status"] or second["action"] != "grasp":
            raise ValueError("The saved execution and demo replay disagree")
        axes[2].imshow(after.rgb, interpolation="nearest")
        # This is the next actual grasp command, chosen after reading this frame.
        xyz = np.array(second["command"]["center"])
        cam = (xyz-after.world_from_camera[:3, 3]) @ after.world_from_camera[:3,:3]
        pix = after.K @ cam
        axes[2].plot(pix[0]/pix[2], pix[1]/pix[2], marker="+", color="#00ffea", ms=12, mew=1.6)
        axes[2].set_title(f"Actual view after {first['action']}\n+ replanned grasp center", fontsize=12, loc="left")
        axes[2].axis("off")
    fig.savefig(directory / "plan_comparison.png", dpi=160, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=Path("results/mpc_v1"))
    render(parser.parse_args().directory)
