"""Estimate settled object centers from calibrated RGB-D captures in shelf coordinates."""

from dataclasses import dataclass
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from scipy.ndimage import binary_dilation
from scipy.optimize import least_squares


OBJECTS = ("blocker", "target_cube")
MIN_PIXELS = 12


def cuboid_half_sizes():
    """The static object dimensions are known to the size-aware estimator."""
    scene = ET.parse(Path(__file__).with_name("scene.xml"))
    return {name: np.fromstring(scene.find(f".//geom[@name='{name}']").attrib["size"], sep=" ")
            for name in OBJECTS}


def mask_for(rgb, name):
    red, green, blue = np.moveaxis(rgb.astype(float), -1, 0)
    if name == "blocker":
        return (blue > 1.25 * green) & (green > 1.25 * red)
    if name == "target_cube":
        return (red > 1.5 * green) & (green > 1.5 * blue)
    raise ValueError(f"Unknown object {name}")


def pixel_rays(u, v, K):
    return np.column_stack(((u - K[0, 2]) / K[0, 0],
                            (v - K[1, 2]) / K[1, 1], np.ones(len(u))))


def backproject(mask, depth_mm, K, world_from_camera):
    """Backproject valid masked pixels. Camera depth is axial and stored in mm."""
    v, u = np.nonzero(mask & (depth_mm > 0))
    z = depth_mm[v, u].astype(float) / 1000.
    camera = pixel_rays(u, v, K) * z[:, None]
    return camera @ world_from_camera[:3, :3].T + world_from_camera[:3, 3]


@dataclass
class CenterEstimate:
    pixels: int
    bounds_center: np.ndarray
    fitted_center: np.ndarray


@dataclass
class ViewEvidence:
    points: np.ndarray
    eye: np.ndarray
    clear_rays: np.ndarray
    clear_depths: np.ndarray


def _axes(yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])


def fit_center(views, half_size):
    """Fit an upright cuboid to observed, camera-facing surfaces from selected views."""
    if not views:
        raise ValueError("Provide at least one RGB-D view")
    points = np.concatenate([view.points for view in views])
    count = len(points)
    if count < MIN_PIXELS:
        return CenterEstimate(count, np.full(3, np.nan), np.full(3, np.nan))
    midpoint = (points.min(axis=0) + points.max(axis=0)) / 2

    # Retain up to 180 pixels from each view, in scan order, to bound CPU cost.
    samples, origins = [], []
    for view in views:
        cloud = view.points
        indices = np.linspace(0, len(cloud)-1, min(180, len(cloud)), dtype=int)
        samples.append(cloud[indices])
        origins.append(np.broadcast_to(view.eye, (len(indices), 3)))
    surface, eyes = np.concatenate(samples), np.concatenate(origins)
    clear_rays = np.concatenate([v.clear_rays for v in views])
    clear_depths = np.concatenate([v.clear_depths for v in views])
    clear_eyes = np.concatenate([np.broadcast_to(v.eye, v.clear_rays.shape) for v in views])

    def residual(parameters):
        center, yaw = parameters[:3], parameters[3]
        axes = _axes(yaw)
        local = (surface - center) @ axes
        eye = (eyes - center) @ axes
        # Distance to each camera-facing finite rectangle. A point outside
        # a face's width or height also pays the distance to its nearest edge.
        excess2 = np.maximum(np.abs(local) - half_size, 0.) ** 2
        face2 = (local - np.sign(eye) * half_size) ** 2
        face2 += excess2.sum(axis=1, keepdims=True) - excess2
        face2[np.abs(eye) <= half_size] = np.inf
        distances = np.sqrt(np.maximum(face2.min(axis=1), 0.))
        # Neighboring non-object pixels provide negative evidence. The model
        # cannot occupy the part of their ray in front of the measured depth.
        ray = clear_rays @ axes
        origin = (clear_eyes - center) @ axes
        # An almost-parallel ray has immaterial displacement within this shelf.
        ray = np.where(np.abs(ray) < 1e-12, 1e-12, ray)
        t0, t1 = (-half_size - origin) / ray, (half_size - origin) / ray
        entry = np.maximum(np.minimum(t0, t1).max(axis=1), 0.)
        exit_ = np.minimum(np.maximum(t0, t1).min(axis=1), clear_depths)
        intrusion = np.maximum(exit_ - entry, 0.)
        # A single visible patch may leave a continuum of possible centers.
        # Gently favor the observed bounds midpoint along unconstrained axes.
        return np.r_[distances, intrusion, .04 * (center - midpoint)]

    period = np.pi / 2 if np.isclose(half_size[0], half_size[1]) else np.pi
    best = None
    for yaw in np.linspace(0, period, 4, endpoint=False):
        axes = _axes(yaw)
        local = points @ axes
        lower, upper = local.min(axis=0), local.max(axis=0)
        eye_direction = (eyes.mean(axis=0) - midpoint) @ axes
        initial = np.where(eye_direction > 0, upper - half_size, lower + half_size)
        result = least_squares(residual, np.r_[initial @ axes.T, yaw], max_nfev=60)
        if best is None or result.cost < best.cost:
            best = result
    return CenterEstimate(count, midpoint, best.x[:3])


def object_views(rgb, depth_mm, K, world_from_camera, name):
    """Extract per-view evidence for one object at a single capture time."""
    if rgb.ndim != 4 or rgb.shape[-1] != 3 or depth_mm.shape != rgb.shape[:-1]:
        raise ValueError("Expected RGB and depth images for the same set of views")
    if world_from_camera.shape != (len(rgb), 4, 4) or K.shape != (3, 3):
        raise ValueError("Missing or incompatible camera calibration")
    views = []
    for image, depth, pose in zip(rgb, depth_mm, world_from_camera):
        mask = mask_for(image, name)
        points = backproject(mask, depth, K, pose)
        ring = binary_dilation(mask, iterations=2) & ~mask & (depth > 0)
        v, u = np.nonzero(ring)
        keep = np.linspace(0, len(v)-1, min(160, len(v)), dtype=int)
        v, u = v[keep], u[keep]
        rays = pixel_rays(u, v, K)
        views.append(ViewEvidence(points, pose[:3, 3], rays @ pose[:3, :3].T,
                                  depth[v, u] / 1000. - .001))
    return views
