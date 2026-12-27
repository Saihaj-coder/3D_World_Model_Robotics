"""Encode a single wrist observation and candidate command without simulator access."""

import hashlib
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image

from .localize import OBJECTS, backproject, mask_for
from .retrieval import STATIONS


KINDS = ("look", "push", "grasp")
ENCODER_SHA = "83141175ec78b4ff9a2bb58a4c7c264ba0054d1c2e122e5a8114b79a8d4179ea"


class VisualEncoder:
    def __init__(self, weights):
        if hashlib.sha256(Path(weights).read_bytes()).hexdigest() != ENCODER_SHA:
            raise ValueError("Expected the published DINOv2-S/14 ONNX weights")
        options = ort.SessionOptions()
        options.intra_op_num_threads = 3
        self.session = ort.InferenceSession(str(weights), options, providers=["CPUExecutionProvider"])
        self.cache = {}

    def patch_grid(self, rgb):
        image = Image.fromarray(rgb).resize((224, 224), Image.Resampling.BILINEAR)
        x = np.asarray(image, dtype=np.float32) / 255
        x = (x - [.485, .456, .406]) / [.229, .224, .225]
        tokens = self.session.run(None, {"pixel_values": x.transpose(2, 0, 1)[None].astype("f")})[0]
        return tokens[0, 1:].reshape(16, 16, 384)

    @staticmethod
    def patch_weights(rgb, name):
        mask = Image.fromarray(mask_for(rgb, name)).resize((224, 224), Image.Resampling.NEAREST)
        return np.asarray(mask).reshape(16, 14, 16, 14).sum(axis=(1, 3))

    def appearance(self, rgb):
        key = hashlib.sha256(rgb.tobytes()).digest()
        if key not in self.cache:
            patches = self.patch_grid(rgb)
            vectors = []
            for name in OBJECTS:
                weights = self.patch_weights(rgb, name)
                v = np.einsum("ij,ijd->d", weights, patches) / max(weights.sum(), 1)
                vectors.append(v / max(np.linalg.norm(v), 1e-6))
            self.cache[key] = np.array(vectors, np.float32)
        return self.cache[key]

    def encode(self, rgb, depth, K, transform, wrist, gap, kind, params, station, goal):
        centers, spans, counts = [], [], []
        for name in OBJECTS:
            points = backproject(mask_for(rgb, name), depth, K, transform)
            counts.append(len(points))
            centers.append((points.min(0)+points.max(0))/2 if len(points) else np.zeros(3))
            spans.append(np.ptp(points, axis=0) if len(points) else np.zeros(3))
        nodes = geometry(centers, spans, counts, params, kind)
        goal_bits = [kind == "grasp" and name == goal for name in OBJECTS]
        command = np.r_[np.eye(3)[KINDS.index(kind)], np.asarray(params)*10,
                        [station == s for s in STATIONS], goal_bits, wrist*10, gap*10,
                        transform[:3, 3]*10, transform[:3, :3].ravel()].astype("f")
        return nodes, self.appearance(rgb), command


def geometry(centers, spans, counts, params, kind):
    centers = np.asarray(centers)
    observed = np.asarray(counts) > 0
    start = np.asarray(params[:3])
    travel = np.asarray(params[3:6])-start if kind == "push" else np.zeros(3)
    relative = centers-start
    fraction = np.clip(relative @ travel / max(travel @ travel, 1e-9), 0, 1)
    closest = relative-fraction[:, None]*travel
    return np.column_stack((centers*10, np.asarray(spans)*10, np.log1p(counts)/6, observed,
                            relative*observed[:, None]*10, closest*observed[:, None]*10,
                            np.eye(2))).astype("f")
