"""Run the geometric retrieval baseline, its grasp-only control, and optional GIF."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .environment import Camera
from .localize import cuboid_half_sizes, fit_center, mask_for, object_views
from .retrieval import Grasp, LAYOUTS, Look, OBJECT_BODY, Push, RetrievalTask


class GeometricPolicy:
    """Retain RGB-D evidence across looks; discard stale evidence after physical actions."""

    def __init__(self, grasp_only=False):
        self.grasp_only = grasp_only
        self.sizes = cuboid_half_sizes()
        self.views = {}

    def decide(self, obs):
        self.views[obs.station] = {
            name: object_views(obs.rgb[None], obs.depth_mm[None], obs.K,
                               obs.world_from_camera[None], name)[0] for name in self.sizes
        }
        centers = {name: fit_center([v[name] for v in self.views.values()], size).fitted_center
                   for name, size in self.sizes.items()}
        goal = max(self.sizes, key=lambda name: mask_for(obs.goal_rgb, name).sum())
        target = centers[goal]
        if not np.isfinite(target).all():
            if not self.grasp_only:
                for station in ("left", "right", "front"):
                    if station not in self.views:
                        return Look(station)
            return None
        other = next(name for name in self.sizes if name != goal)
        obstacle = centers[other]
        # Include the palm's half-width in the straight-in approach corridor.
        blocked = (np.isfinite(obstacle).all() and obstacle[1] < target[1] and
                   abs(obstacle[0]-target[0]) < .080 + self.sizes[other][0] + .002)
        self.views.clear()
        if blocked and not self.grasp_only:
            direction = -1 if obstacle[0] < target[0] else 1
            x = obstacle[0] - direction * (self.sizes[other][0] + .026)
            start = (x, obstacle[1], min(.034, obstacle[2]))
            end = (np.clip(x + direction * .18, -.31, .31), start[1], start[2])
            return Push(start, end)
        return Grasp(tuple(target), opening_m=2*self.sizes[goal][0] + .024)


class Replay:
    """A fixed evaluation camera shows execution beside the last policy observation."""

    def __init__(self):
        self.camera = Camera((.50, -.89, .48))
        self.frames = []
        self.label = ""
        self.active_rgb = None

    def capture(self, model, data):
        rgb, _ = self.camera.observe(model, data)
        image = Image.new("RGB", (512, 242), "#f6f6f2")
        image.paste(Image.fromarray(self.active_rgb).resize((256, 192), Image.Resampling.NEAREST), (0, 48))
        image.paste(Image.fromarray(rgb).resize((256, 192), Image.Resampling.NEAREST), (256, 48))
        pen = ImageDraw.Draw(image)
        pen.text((8, 4), self.label, fill="#16262a")
        pen.text((8, 28), "Last wrist observation", fill="#36464a")
        pen.text((264, 28), "Execution camera", fill="#36464a")
        self.frames.append(image)

    def save(self, path):
        self.frames[0].save(path, save_all=True, append_images=self.frames[1:],
                            duration=90, loop=0, optimize=True)


def episode(task, layout, seed, goal, grasp_only=False, replay=None):
    policy = GeometricPolicy(grasp_only)
    obs = task.reset(layout, seed, goal)
    actions = []
    success = False
    while not task.done:
        action = policy.decide(obs)
        if action is None:
            status = "unlocalized"
            break
        name = type(action).__name__.lower()
        if replay is not None:
            replay.active_rgb = obs.rgb
            replay.label = f"{layout} shelf  |  requested orange cube  |  {name.upper()}"
        obs, reward, done, info = task.step(action)
        actions.append({"action": name, "command": asdict(action), **info})
        status = info["status"]
        success = bool(reward)
        if done or (grasp_only and not success):
            break
    if replay is not None:
        replay.active_rgb = obs.rgb
        replay.label = f"{layout} shelf  |  {status}"
        for _ in range(5):
            replay.capture(task.model, task.data)
    return {"layout": layout, "seed": seed, "goal": goal, "success": success, "status": status,
            "policy": "grasp_only" if grasp_only else "geometric", "actions": actions}


def run(output, seeds, demo):
    output.mkdir(parents=True, exist_ok=True)
    task = RetrievalTask()
    trials = [episode(task, layout, seed, goal, control) for seed in range(seeds)
              for layout in LAYOUTS for goal in OBJECT_BODY for control in (False, True)]
    (output / "trials.json").write_text(json.dumps(trials, indent=2) + "\n", encoding="utf-8")
    for policy in ("geometric", "grasp_only"):
        for goal in OBJECT_BODY:
            group = [r for r in trials if (r["policy"], r["goal"]) == (policy, goal)]
            scores = [sum(r["success"] for r in group if r["layout"] == layout) for layout in LAYOUTS]
            print(f"{policy:10} {goal:12} direct / peek / blocked: {scores} (each out of {seeds})")
    if demo:
        replay = Replay()
        task = RetrievalTask(frame_callback=replay.capture)
        for layout in LAYOUTS:
            episode(task, layout, 0, "target_cube", replay=replay)
        replay.save(output / "retrieval.gif")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=8)
    parser.add_argument("--output", type=Path, default=Path("results/retrieval_v0"))
    parser.add_argument("--demo", action="store_true", help="Also render a replay of all three orange-cube tasks")
    args = parser.parse_args()
    if args.seeds < 1:
        parser.error("--seeds must be positive")
    run(args.output, args.seeds, args.demo)
