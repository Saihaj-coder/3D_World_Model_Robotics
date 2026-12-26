"""RGB-D shelf retrieval with guarded, physically executed Cartesian manipulation."""

from dataclasses import dataclass
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from .environment import Camera, INTRINSICS


STATIONS = {"front": np.array([0., -.54, .072]),
            "left": np.array([-.36, -.42, .19]), "right": np.array([.36, -.42, .19])}
LAYOUTS = {
    "direct": ((-.12, -.10), (.115, .05)),
    "peek": ((.126, -.17), (.274, .16)),
    "blocked": ((0., -.095), (.065, .075)),
}
OBJECT_BODY = {"target_cube": "target", "blocker": "box"}


@dataclass(frozen=True)
class Look:
    station: str


@dataclass(frozen=True)
class Push:
    start: tuple  # wrist XYZ in meters, centered between the closed jaws
    end: tuple


@dataclass(frozen=True)
class Grasp:
    center: tuple  # estimated center in shelf coordinates
    opening_m: float = .128  # inner pad-to-pad aperture during the approach


@dataclass
class Observation:
    rgb: np.ndarray
    depth_mm: np.ndarray
    K: np.ndarray
    world_from_camera: np.ndarray
    wrist_xyz: np.ndarray
    jaw_gap_m: float
    station: str
    goal: str
    goal_rgb: np.ndarray
    remaining: int


def retrieval_model(half_sizes=None):
    # Reuse the pilot shelf and preserve object density when varying cuboid dimensions.
    base = ET.parse(Path(__file__).with_name("scene.xml")).getroot()
    world = base.find("worldbody")
    for name, size in (half_sizes or {}).items():
        size = np.asarray(size, dtype=float)
        if size.shape != (3,) or not np.isfinite(size).all() or np.any(size <= 0):
            raise ValueError("Object half-sizes must be three positive lengths in meters")
        body = world.find(f"body[@name='{OBJECT_BODY[name]}']")
        geom = body.find("geom")
        original = np.fromstring(geom.get("size"), sep=" ")
        geom.set("mass", str(float(geom.get("mass")) * np.prod(size / original)))
        geom.set("size", " ".join(map(str, size)))
        body.set("pos", " ".join([*body.get("pos").split()[:2], str(size[2])]))
    world.remove(world.find("body[@name='pusher']"))
    gripper = ET.parse(Path(__file__).with_name("gripper.xml")).getroot()
    world.append(gripper.find("worldbody/body"))
    base.append(gripper.find("actuator"))
    return mujoco.MjModel.from_xml_string(ET.tostring(base, encoding="unicode"))


def reference_crop(name, half_size=None):
    """Photograph the requested object in isolation, independent of the episode."""
    base = ET.parse(Path(__file__).with_name("scene.xml"))
    geom = base.find(f".//geom[@name='{name}']")
    if half_size is not None:
        geom.set("size", " ".join(map(str, half_size)))
    reference = ET.Element("mujoco")
    ET.SubElement(reference, "worldbody").append(geom)
    model = mujoco.MjModel.from_xml_string(ET.tostring(reference, encoding="unicode"))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    rgb, depth = Camera((.16, -.30, .16)).observe(model, data)
    v, u = np.nonzero(depth)
    return rgb[v.min()-2:v.max()+3, u.min()-2:u.max()+3].copy()


def shelf_point(value):
    xyz = np.asarray(value, dtype=float)
    if (xyz.shape != (3,) or not np.isfinite(xyz).all() or
            np.any(xyz < [-.31, -.26, .018]) or np.any(xyz > [.31, .24, .10])):
        raise ValueError("Expected a finite XYZ point inside the shelf action workspace")
    return xyz


class RetrievalTask:
    def __init__(self, budget=6, frame_callback=None, half_sizes=None):
        if type(budget) is not int or budget < 1:
            raise ValueError("budget must be a positive integer")
        self.budget = budget
        self.frame_callback = frame_callback
        self.model = retrieval_model(half_sizes)
        self.data = mujoco.MjData(self.model)
        self.jaws = tuple(self.model.geom(name).id for name in ("left_pad", "right_pad"))
        self.hand = set((*self.jaws, self.model.geom("palm").id))
        self.objects = {self.model.geom(name).id: name for name in OBJECT_BODY}
        self.references = {name: reference_crop(name, (half_sizes or {}).get(name)) for name in OBJECT_BODY}
        self.done = True

    def reset(self, layout="direct", seed=0, goal="target_cube", *, layout_xy=None):
        if layout not in LAYOUTS or goal not in OBJECT_BODY:
            raise ValueError("Unknown layout or requested object")
        xy_centers = np.asarray(LAYOUTS[layout] if layout_xy is None else layout_xy, dtype=float)
        if xy_centers.shape != (2, 2) or not np.isfinite(xy_centers).all():
            raise ValueError("Expected an XY center for the blocker and target")
        mujoco.mj_resetData(self.model, self.data)
        rng = np.random.default_rng(seed)
        for name, xy in zip(("box", "target"), xy_centers):
            pose = self.data.joint(name + "_joint").qpos
            pose[:2] = np.array(xy) + rng.uniform(-.004, .004, 2)
            yaw = rng.uniform(-.035, .035)
            pose[3:] = [np.cos(yaw/2), 0, 0, np.sin(yaw/2)]
        self.station, self.goal, self.remaining, self.done = "front", goal, self.budget, False
        self._next_frame_time = 0.
        for axis, position in zip("xyz", STATIONS["front"]):
            self.data.joint("wrist_" + axis).qpos[0] = position
        self.data.ctrl[:3] = STATIONS["front"]
        self.data.ctrl[3:] = .062
        self._settle(120)
        return self.observe()

    def _settle(self, steps):
        mujoco.mj_step(self.model, self.data, nstep=steps)
        mujoco.mj_forward(self.model, self.data)

    def observe(self):
        # Gimballed optical axis aims at the shelf from the moving wrist mount.
        if not hasattr(self, "station"):
            raise RuntimeError("Start a new episode with reset()")
        camera = Camera(self.data.site("camera_mount").xpos.copy())
        rgb, depth = camera.observe(self.model, self.data)
        gap = self.data.joint("left_slide").qpos[0] + self.data.joint("right_slide").qpos[0] + .004
        return Observation(rgb, depth, INTRINSICS.copy(), camera.pose, self.data.body("wrist").xpos.copy(),
                           float(gap), self.station, self.goal, self.references[self.goal].copy(),
                           self.remaining)

    def _contacts(self, min_force=0.):
        """Yield contacting hand geom and object geom; filter inactive constraints."""
        for i, contact in enumerate(self.data.contact):
            if contact.efc_address < 0 or contact.dist > 0:
                continue
            a, b = int(contact.geom1), int(contact.geom2)
            if not ((a in self.objects and b in self.hand) or (b in self.objects and a in self.hand)):
                continue
            if min_force > 0:
                wrench = np.empty(6)
                mujoco.mj_contactForce(self.model, self.data, i, wrench)
                if wrench[0] < min_force:
                    continue
            if a in self.objects:
                yield b, a
            else:
                yield a, b

    def _move(self, destination, guard=False):
        origin = self.data.body("wrist").xpos.copy()
        # Linear interpolation at <=0.3 m/s. All objects evolve at every substep.
        steps = max(1, int(np.ceil(np.linalg.norm(destination-origin) / .0006)))
        trajectory = np.linspace(origin, destination, steps+1)[1:]
        for point in np.vstack((trajectory, np.tile(destination, (45, 1)))):
            self.data.ctrl[:3] = point
            mujoco.mj_step(self.model, self.data)
            if self.frame_callback is not None and self.data.time >= self._next_frame_time:
                self.frame_callback(self.model, self.data)
                self._next_frame_time = self.data.time + .125
            if guard and any(self._contacts()):
                mujoco.mj_forward(self.model, self.data)
                return False
        mujoco.mj_forward(self.model, self.data)
        return True

    def _push(self, start, end):
        self.data.ctrl[3:] = 0.
        self._settle(80)
        above_start = np.array([*start[:2], .20])
        self._move(above_start)
        if not self._move(start, guard=True):
            status = "approach_obstructed"
        else:
            self._move(end)
            status = "push_executed"
        self._move(np.r_[self.data.body("wrist").xpos[:2], .20])
        self._move(STATIONS[self.station])
        self.data.ctrl[3:] = .062
        self._settle(100)
        return status

    def _extracted(self):
        # Require bilateral contacts on the same body after lifting and extraction.
        contacts = set(self._contacts(min_force=.1))
        for geom, name in self.objects.items():
            if all((pad, geom) in contacts for pad in self.jaws):
                z, y = self.data.geom(geom).xpos[[2, 1]]
                # Project the oriented cuboid's half-extents onto world y and z.
                extents = np.abs(self.data.geom(geom).xmat.reshape(3, 3)) @ self.model.geom(geom).size
                if z - extents[2] > .045 and y + extents[1] < -.30:
                    return name
        return None

    def _grasp(self, center, opening):
        self.data.ctrl[3:] = (opening - .004) / 2
        self._settle(100)
        entry = np.array([center[0], -.38, center[2]])
        self._move(entry)
        if not self._move(center, guard=True):
            status = "approach_obstructed"
        else:
            self.data.ctrl[3:] = 0.
            self._settle(140)
            lift = center + [0, 0, .12]
            self._move(lift)
            self._move(np.array([lift[0], -.42, lift[2]]))
            self._settle(80)
            extracted = self._extracted()
            if extracted is not None:
                return "retrieved" if extracted == self.goal else "wrong_object"
            status = "empty_grasp"
        self.data.ctrl[3:] = .062
        if status == "approach_obstructed":
            self._move(entry)
        self._move(STATIONS[self.station])
        self._settle(80)
        return status

    def step(self, action):
        """Return observation, success reward, done and execution diagnostics."""
        if self.done:
            raise RuntimeError("Start a new episode with reset()")
        start_time = self.data.time
        if isinstance(action, Look):
            if action.station not in STATIONS:
                raise ValueError("Unknown camera station")
            self._move(STATIONS[action.station])
            self.station, status = action.station, "looked"
        elif isinstance(action, Push):
            start, end = shelf_point(action.start), shelf_point(action.end)
            if abs(start[2]-end[2]) > 1e-6 or not .01 <= np.linalg.norm(end-start) <= .23:
                raise ValueError("Push must be horizontal with 1–23 cm of travel")
            status = self._push(start, end)
        elif isinstance(action, Grasp):
            if not .014 <= action.opening_m <= .136:
                raise ValueError("Grasp opening must be 14–136 mm")
            status = self._grasp(shelf_point(action.center), action.opening_m)
        else:
            raise ValueError("Expected Look, Push or Grasp")
        self.remaining -= 1
        success = status == "retrieved"
        if status in ("retrieved", "wrong_object"):
            self.station = "extraction"
        self.done = success or status == "wrong_object" or self.remaining == 0
        return self.observe(), int(success), self.done, {
            "status": status, "elapsed_s": float(self.data.time-start_time)}
