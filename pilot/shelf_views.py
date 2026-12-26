"""Render two occluded shelf scenes and localize a visible target surface in 3D.

Run: python pilot/shelf_views.py --figure pilot/shelf_views.png
Dependencies: numpy and Pillow. All lengths are meters.
"""

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


WIDTH, HEIGHT = 320, 200
FOCAL = 270.0
CX, CY = (WIDTH - 1) / 2, (HEIGHT - 1) / 2
TARGET_COLOR = (240, 112, 48)


@dataclass(frozen=True)
class Box:
    low: tuple
    high: tuple
    color: tuple


SHELF = [
    Box((-.41, -.032, .06), (.41, 0, .71), (195, 202, 191)),  # Shelf board
    Box((-.41, 0, .68), (.41, .32, .71), (196, 212, 205)),  # Back panel
    Box((-.41, 0, .06), (-.39, .32, .71), (174, 195, 185)),  # Far side
    Box((-.15, 0, .12), (.15, .215, .22), (67, 112, 151)),  # Blocker
]
FRONT = ((0, .16, -.44), (0, .095, .32))
PEEK = ((.59, .22, -.055), (0, .095, .405))


def render(boxes, view):
    """Trace calibrated rays. Camera axes are right, down, forward."""
    eye, aim = np.array(view)
    forward = (aim - eye) / np.linalg.norm(aim - eye)
    right = np.cross(forward, [0, 1, 0])
    right /= np.linalg.norm(right)
    rotation = np.column_stack([right, np.cross(forward, right), forward])
    assert np.isclose(np.linalg.det(rotation), 1.0)
    v, u = np.indices((HEIGHT, WIDTH))
    camera_rays = np.stack([(u - CX) / FOCAL, (v - CY) / FOCAL, np.ones_like(u)], axis=-1)
    rays = camera_rays @ rotation.T

    rgb = np.full((HEIGHT, WIDTH, 3), [239, 242, 236], dtype=np.uint8)
    depth = np.full((HEIGHT, WIDTH), np.inf)
    # Intersect each ray with the three pairs of box-face planes (slab test).
    # Since camera-space ray z is 1, the hit parameter is axial depth in meters.
    parallel = np.abs(rays) < 1e-12
    for box in boxes:
        lower, upper = np.array(box.low), np.array(box.high)
        with np.errstate(divide="ignore", invalid="ignore"):
            first = (lower - eye) / rays
            second = (upper - eye) / rays
        entry = np.where(parallel, -np.inf, np.minimum(first, second))
        exit_ = np.where(parallel, np.inf, np.maximum(first, second))
        distance = entry.max(axis=-1)
        outside = (parallel & ((eye < lower) | (eye > upper))).any(axis=-1)
        hit = ~outside & (distance > 0) & (distance <= exit_.min(axis=-1)) & (distance < depth)
        # Shade the three face orientations so that the rendered boxes read in 3D.
        brightness = np.array([.80, 1.0, .93])[entry[hit].argmax(axis=-1)]
        rgb[hit] = np.asarray(box.color) * brightness[:, None]
        depth[hit] = distance[hit]
    return rgb, depth, rotation, eye


def target_mask(rgb):
    """Detect the orange target using only the rendered RGB channels."""
    red, green, blue = rgb.transpose(2, 0, 1)
    return (red > 170) & (green < 135) & (blue < 80)


def localize_surface(frame):
    """Backproject the target pixel nearest its visible silhouette's centroid."""
    rgb, depth, rotation, eye = frame
    pixels = np.argwhere(target_mask(rgb))
    if not len(pixels):
        raise ValueError("No visible target surface")
    v, u = pixels[np.argmin(np.linalg.norm(pixels - pixels.mean(axis=0), axis=1))]
    ray = np.array([(u - CX) / FOCAL, (v - CY) / FOCAL, 1.0])
    return eye + rotation @ (ray * depth[v, u]), (int(u), int(v)), len(pixels)


def distance_to_box_surface(point, box):
    """Evaluation only. Return Euclidean distance to the nearest box face."""
    lower, upper = np.array(box.low), np.array(box.high)
    outside_distance = np.linalg.norm(point - np.clip(point, lower, upper))
    if outside_distance > 0:
        return outside_distance
    return np.minimum(point - lower, upper - point).min()


def font(size):
    for family in ("segoeui.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(family, size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


def make_figure(rows, path):
    canvas = Image.new("RGB", (1088, 654), "#FAFBF8")
    pen = ImageDraw.Draw(canvas)
    ink, secondary = "#182C2B", "#435956"
    pen.text((30, 16), "The target location becomes visible from the side", font=font(32), fill=ink)
    pen.text((32, 66), "Two shelf scenes. Only the orange block moves between layouts.", font=font(17), fill=secondary)
    columns = (40, 384, 728)
    for x, label in zip(columns, ["Front view", "Oblique view", "Oblique depth"]):
        pen.text((x, 106), label, font=font(20), fill=ink)
    for (label, front, peek, uv), top in zip(rows, [166, 412]):
        pen.text((40, top - 25), label, font=font(15), fill=secondary)
        canvas.paste(Image.fromarray(front[0]), (columns[0], top))
        canvas.paste(Image.fromarray(peek[0]), (columns[1], top))
        # Both rows use the same grayscale depth scale. White is near.
        near = np.clip((1.2 - peek[1]) / .9, 0, 1)
        values = np.where(np.isfinite(peek[1]), 35 + 205 * near, 12).astype(np.uint8)
        canvas.paste(Image.fromarray(values).convert("RGB"), (columns[2], top))
        x, y = columns[2] + uv[0], top + uv[1]
        pen.ellipse((x-6, y-6, x+6, y+6), outline="#FF9A54", width=2)
    pen.text((40, 624), "Depth uses a fixed 0.3–1.2 m scale. Brighter is closer. Each ring marks the pixel backprojected to 3D.",
             font=font(16), fill=secondary)
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--figure", type=Path, help="Save the RGB and depth comparison as a PNG")
    args = parser.parse_args()
    rows = []
    for label, center_x in [("Layout A", -.075), ("Layout B", .075)]:
        target = Box((center_x - .0375, 0, .455), (center_x + .0375, .075, .53), TARGET_COLOR)
        front = render([*SHELF, target], FRONT)
        peek = render([*SHELF, target], PEEK)
        assert not target_mask(front[0]).any(), "The front camera should see only the blocker"
        point, uv, count = localize_surface(peek)
        error = distance_to_box_surface(point, target)
        assert error < 1e-9, "Backprojection missed the known target surface"
        print(f"{label}: peek target pixels={count}, pixel (u,v)={uv}, "
              f"surface xyz (m)={point.round(4)}, point-to-surface error={error:.2e} m")
        rows.append((label, front, peek, uv))
    _, front_a, peek_a, uv_a = rows[0]
    _, front_b, peek_b, uv_b = rows[1]
    assert np.array_equal(front_a[0], front_b[0]) and np.array_equal(front_a[1], front_b[1])
    assert uv_a != uv_b and not np.array_equal(peek_a[1], peek_b[1])
    print("Front pair: identical RGB and depth. "
          f"Peek pair: {np.any(peek_a[0] != peek_b[0], axis=-1).sum()} RGB pixels differ.")
    # The entire straight camera movement stays in front of the shelf's leading edge.
    clearance = min(box.low[2] for box in SHELF) - max(FRONT[0][2], PEEK[0][2])
    assert clearance > 0
    print(f"Minimum forward-axis clearance for the point camera along the path: {clearance:.3f} m")
    if args.figure:
        make_figure(rows, args.figure)


if __name__ == "__main__":
    main()
