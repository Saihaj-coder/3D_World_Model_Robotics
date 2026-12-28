"""Horizon-two belief-space MPC for the wrist-camera retrieval task."""

from dataclasses import asdict
from pathlib import Path

import numpy as np

from .environment import Camera
from .localize import OBJECTS, cuboid_half_sizes, fit_center, mask_for, object_views
from .retrieval import Grasp, Look, Push, STATIONS


LOW = np.array([-.31, -.26, .018])
HIGH = np.array([.31, .24, .10])
COST = {"look": .04, "push": .09, "grasp": .04}
DISTURBANCE_PER_M = 1.


def reachable(points):
    return np.all((points >= LOW) & (points <= HIGH), axis=-1)


def blocked(target, other, other_half_width):
    return ((other[..., 1] < target[..., 1]) &
            (np.abs(other[..., 0]-target[..., 0]) < .080 + other_half_width + .002))


def fit_grasp_table(path):
    """Beta(1,1) mean success for aimed grasps in each approach-clearance class."""
    with np.load(Path(path), allow_pickle=False) as data:
        ix = data["action"] == "grasp"
        params = data["action_params"][ix]
        xyz = data["label_object_pose"][ix, 0, :, :3]
        sizes = data["label_half_sizes"][ix]
        goal = (data["goal"][ix] == OBJECTS[1]).astype(int)
        row = np.arange(len(goal))
        target = xyz[row, goal]
        aimed = np.linalg.norm(target-params[:, :3], axis=1) <= .015
        obstruction = blocked(target, xyz[row, 1-goal], sizes[row, 1-goal, 0])
        reward = data["reward"][ix]
    table = {}
    for key, subset in (("clear", aimed & ~obstruction), ("blocked", aimed & obstruction)):
        n, successes = int(subset.sum()), int(reward[subset].sum())
        table[key] = {"attempts": n, "successes": successes, "value": (successes+1)/(n+2)}
    return table


def project(points, pose, K, shape):
    cam = (points-pose[:3, 3]) @ pose[:3, :3]
    z = cam[..., 2]
    u = np.rint(K[0, 0]*cam[..., 0]/np.maximum(z, 1e-6) + K[0, 2]).astype(int)
    v = np.rint(K[1, 1]*cam[..., 1]/np.maximum(z, 1e-6) + K[1, 2]).astype(int)
    h, w = shape
    inside = (z > 0) & (u >= 0) & (u < w) & (v >= 0) & (v < h)
    return inside, z, np.clip(v, 0, h-1), np.clip(u, 0, w-1)


def hypotheses(centers, sizes, views, n=96):
    """Known objects use fitted centers. Hidden centers lie on a weighted shelf grid."""
    if np.isfinite(centers).all():
        return centers[None].copy()
    rng = np.random.default_rng(83)
    samples = []
    for i, center in enumerate(centers):
        if np.isfinite(center).all():
            samples.append(np.tile(center, (4*n, 1)))
            continue
        xx, yy = np.meshgrid(np.arange(-.28, .281, .02), np.arange(-.20, .201, .02))
        grid = np.column_stack((xx.ravel(), yy.ravel(), np.full(xx.size, sizes[i, 2])))
        weights = np.ones(len(grid))
        for obs, evidence in views.values():
            inside, z, v, u = project(grid, obs.world_from_camera, obs.K, obs.depth_mm.shape)
            hit = obs.depth_mm[v, u]/1000
            occluded = (hit > 0) & (hit < z-.012)
            weights *= np.where(inside, np.where(occluded, 1., .002), .15)
            points = evidence[i].points
            if len(points):
                distance = np.linalg.norm(grid-np.median(points, axis=0), axis=1)
                weights *= np.exp(-.5*(distance/.045)**2)
        samples.append(grid[rng.choice(len(grid), 4*n, p=weights/weights.sum())])
    pair = np.stack(samples, axis=1)
    overlap = np.all(abs(pair[:, 0]-pair[:, 1]) < sizes.sum(axis=0), axis=1)
    return pair[~overlap][:n]


def sightline(states, goal, sizes, pose, obs):
    """Coarse visibility check: five target points inside the image and outside the blocker shadow."""
    offsets = np.array([[0,0,0], [-.75,0,0], [.75,0,0], [0,0,.75], [0,0,-.75]])
    points = states[:, goal, None, :] + offsets*sizes[goal]
    inside, *_ = project(points, pose, obs.K, obs.depth_mm.shape)
    eye = pose[:3, 3]
    ray = points-eye
    ray = np.where(abs(ray) < 1e-10, 1e-10, ray)
    relative = states[:, 1-goal, None, :]-eye
    a, b = (relative-sizes[1-goal])/ray, (relative+sizes[1-goal])/ray
    entry, exit_ = np.minimum(a,b).max(axis=-1), np.maximum(a,b).min(axis=-1)
    shadow = np.maximum(0, entry) < np.minimum(1, exit_)
    return (inside & ~shadow).any(axis=1)


def location_information(points, detection):
    """Fraction of discrete location entropy resolved by an exact-cell reveal or a miss."""
    _, groups, counts = np.unique(points, axis=0, return_inverse=True, return_counts=True)
    if len(counts) == 1:
        return 0.
    prior = counts / len(points)
    prior_entropy = -np.sum(prior*np.log2(prior))
    missed = np.bincount(groups, weights=1.-detection, minlength=len(counts))/len(points)
    mass = missed.sum()
    if mass <= 1e-12:
        return 1.
    posterior = missed[missed > 0]/mass
    return float(np.clip(1. + mass*np.sum(posterior*np.log2(posterior))/prior_entropy, 0., 1.))


class MPC:
    def __init__(self, model, encoder, terminal_table, *, objective=None):
        if objective not in (None, "retrieval", "target_information", "scene_information"):
            raise ValueError("Unknown planning objective")
        self.objective = objective
        self.model, self.encoder, self.table = model, encoder, terminal_table
        nominal = cuboid_half_sizes()
        self.sizes = np.stack([nominal[name] for name in OBJECTS])
        self.reset()

    def reset(self):
        self.views = {}
        self.failed_grasps = []
        self.trace = []

    def candidates(self, obs, centers, goal):
        target, other = centers[goal], centers[1-goal]
        if reachable(target) and not any(np.linalg.norm(target-c) < .012 for c in self.failed_grasps):
            yield Grasp(tuple(target), 2*self.sizes[goal, 0]+.024)
        if obs.remaining < 2:
            return
        for station in STATIONS:
            if station not in self.views:
                yield Look(station)
        if np.isfinite(other).all():
            for sign in (-1, 1):
                x = other[0]-sign*(self.sizes[1-goal, 0]+.026)
                start = np.array([x, other[1], np.clip(other[2], .018, .034)])
                for travel in (.12, .18):
                    end = start + [sign*travel, 0, 0]
                    if reachable(start) and reachable(end):
                        yield Push(tuple(start), tuple(end))

    def record_execution(self, action, info):
        """Invalidate evidence only after a real manipulation has been executed."""
        if isinstance(action, (Push, Grasp)):
            self.views.clear()
        if isinstance(action, Grasp) and info["status"] in ("empty_grasp", "approach_obstructed"):
            self.failed_grasps.append(np.asarray(action.center))
        if isinstance(action, Push):
            self.failed_grasps.clear()

    def decide(self, obs):
        self.views[obs.station] = (obs, [object_views(obs.rgb[None], obs.depth_mm[None], obs.K,
                                  obs.world_from_camera[None], name)[0] for name in OBJECTS])
        centers = np.stack([fit_center([ev[i] for _,ev in self.views.values()], self.sizes[i]).fitted_center
                            for i in range(len(OBJECTS))])
        goal = int(np.argmax([mask_for(obs.goal_rgb, name).sum() for name in OBJECTS]))
        states = hypotheses(centers, self.sizes, self.views)
        self.trace = []
        actions = list(self.candidates(obs, centers, goal)) if len(states) else []
        for action in actions:
            kind = type(action).__name__.lower()
            end = states
            available = np.ones(len(states))
            delta = np.zeros((2, 3))
            q_vis = None
            info_gain = np.zeros(2)
            if kind != "grasp":
                pred = self.model.forecast(self.encoder, obs, action)
                delta = pred["delta_xyz_m"]
                end = states + delta
                q_vis = float(pred["visible_probability"][goal])
                if self.objective is not None or kind == "push" or not np.isfinite(centers[goal]).all():
                    if kind == "look":
                        mount = STATIONS[action.station]+obs.world_from_camera[:3, 3]-obs.wrist_xyz
                        pose = Camera(mount).pose
                    else:
                        pose = obs.world_from_camera
                    if kind == "push" or not np.isfinite(centers[goal]).all():
                        available = q_vis*sightline(end, goal, self.sizes, pose, obs)
                    if self.objective is not None:
                        for i in range(2):
                            if not np.isfinite(centers[i]).all():
                                detection = pred["visible_probability"][i]*sightline(end, i, self.sizes, pose, obs)
                                info_gain[i] = location_information(states[:, i], detection)
            target = end[:, goal]
            obstruction = blocked(target, end[:, 1-goal], self.sizes[1-goal, 0])
            terminal = np.where(obstruction, self.table["blocked"]["value"], self.table["clear"]["value"])
            # No grasp is attempted on the imaginary branch with no localized target.
            chance_to_grasp = available*reachable(target)
            retrieval = np.mean(chance_to_grasp*terminal)
            cost = COST[kind] + (COST["grasp"]*chance_to_grasp.mean() if kind != "grasp" else 0.)
            disturbance = np.linalg.norm(delta[1-goal])
            self.trace.append(dict(first=kind, command=asdict(action), samples=len(states),
                                   known_goal=bool(np.isfinite(centers[goal]).all()), visibility=q_vis,
                                   delta_m=delta.tolist(), probability_can_aim=float(chance_to_grasp.mean()),
                                   fraction_blocked=float(obstruction.mean()), retrieval=float(retrieval),
                                   action_cost=float(cost), non_goal_motion_m=float(disturbance),
                                   score=float(retrieval-cost-DISTURBANCE_PER_M*disturbance)))
            if self.objective is not None:
                utilities = dict(retrieval=float(retrieval), target_information=float(info_gain[goal]),
                                 scene_information=float(info_gain.mean()))
                self.trace[-1].update(utilities=utilities, score=float(
                    utilities[self.objective]-cost-DISTURBANCE_PER_M*disturbance))
        return actions[int(np.argmax([s["score"] for s in self.trace]))] if actions else None
