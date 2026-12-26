"""CPU shelf physics and two calibrated, flat-color RGB-D cameras. Units are meters."""

from pathlib import Path

import mujoco
import numpy as np


WIDTH, HEIGHT = 128, 96
INTRINSICS = np.array([[130., 0., 63.5], [0., 130., 47.5], [0., 0., 1.]])
HOME = np.array([.45, -.38, .35])
BODY_NAMES = ("box", "target")


class Camera:
    def __init__(self, position):
        self.position = np.array(position)
        forward = np.array([0., .015, .045]) - self.position
        forward /= np.linalg.norm(forward)
        right = np.cross(forward, [0., 0., 1.])
        right /= np.linalg.norm(right)
        self.pose = np.eye(4)
        self.pose[:3, :3] = np.column_stack((right, np.cross(forward, right), forward))
        self.pose[:3, 3] = self.position
        v, u = np.indices((HEIGHT, WIDTH))
        rays = np.stack(((u - INTRINSICS[0, 2]) / INTRINSICS[0, 0],
                         (v - INTRINSICS[1, 2]) / INTRINSICS[1, 1], np.ones_like(u)), axis=-1)
        lengths = np.linalg.norm(rays, axis=-1)
        self.axial_scale = 1. / lengths.ravel()
        self.world_rays = np.ascontiguousarray((rays / lengths[..., None]) @ self.pose[:3, :3].T)

    def observe(self, model, data):
        count = WIDTH * HEIGHT
        geom_ids = np.empty(count, np.int32)
        distances = np.empty(count)
        mujoco.mj_multiRay(model, data, self.position, self.world_rays.ravel(), None,
                           True, -1, geom_ids, distances, count, 2.)
        hit = geom_ids >= 0
        colors = np.full((count, 3), 235, dtype=np.uint8)
        colors[hit] = np.rint(model.geom_rgba[geom_ids[hit], :3] * 255).astype(np.uint8)
        depth_mm = np.where(hit, distances * self.axial_scale * 1000, 0)
        return colors.reshape(HEIGHT, WIDTH, 3), np.rint(depth_mm).astype(np.uint16).reshape(HEIGHT, WIDTH)


class Shelf:
    def __init__(self):
        self.model = mujoco.MjModel.from_xml_path(str(Path(__file__).with_name("scene.xml")))
        self.data = mujoco.MjData(self.model)
        self.cameras = [Camera((0., -.52, .15)), Camera((.39, -.36, .25))]

    def reset(self, seed):
        rng = np.random.default_rng(seed)
        mujoco.mj_resetData(self.model, self.data)
        xy = rng.uniform([-.055, -.105], [.055, -.065])
        gap = rng.uniform(.065, .165)
        target_xy = xy + [rng.uniform(-.043, .043), gap]
        for name, position in zip(BODY_NAMES, (xy, target_xy)):
            self.data.joint(name + "_joint").qpos[:2] = position
            yaw = rng.uniform(-.10, .10)
            self.data.joint(name + "_joint").qpos[3:] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
        mujoco.mj_step(self.model, self.data, nstep=150)
        mujoco.mj_forward(self.model, self.data)

    def poses(self):
        return np.stack([np.r_[self.data.body(name).xpos, self.data.body(name).xquat]
                         for name in BODY_NAMES])

    def observe(self):
        images = [cam.observe(self.model, self.data) for cam in self.cameras]
        return tuple(np.stack(values) for values in zip(*images))

    def push(self, branch):
        """A scripted probe is positioned in clear space, pushes, lifts, then parks."""
        bx, by = self.data.body("box").xpos[:2]
        offset, dx = {"left": (-.026, .012), "right": (.026, -.012), "miss": (.14, 0.)}[branch]
        start = np.array([bx + offset, by - .064, .026])
        end = start + [dx, .13, 0.]
        lifted = end + [0., 0., .14]
        self.data.mocap_pos[0] = start
        for a, b, steps in [(start, end, 200), (end, lifted, 80)]:
            for xyz in np.linspace(a, b, steps):
                self.data.mocap_pos[0] = xyz
                mujoco.mj_step(self.model, self.data)
        self.data.mocap_pos[0] = HOME
        mujoco.mj_step(self.model, self.data, nstep=175)
        mujoco.mj_forward(self.model, self.data)
        return np.stack((start, end))
