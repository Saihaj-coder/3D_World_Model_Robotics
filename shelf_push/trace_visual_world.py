"""Trace test row 4 through the published forward pass, including both loss targets."""

from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .localize import OBJECTS, backproject, mask_for
from .visual_state import VisualEncoder
from .visual_world import WorldModel


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results/visual_v1"


@torch.inference_mode()
def trace():
    row = 4
    with np.load(ROOT / "datasets/retrieval-v1/test.npz") as d:
        rgb, after_rgb = d["rgb"][row]
        depth = d["depth_mm"][row, 0]
        K, T = d["K"], d["world_from_camera"][row, 0]
        params, pose = d["action_params"][row], d["label_object_pose"][row, :, :, :3]
        encoder = VisualEncoder(ROOT / "data/dinov2-small.onnx")
        arrays = encoder.encode(rgb, depth, K, T, d["wrist_xyz"][row, 0], d["jaw_gap_m"][row, 0],
                                d["action"][row], params, d["look_station"][row], d["goal"][row])
        assert d["action"][row] == "push" and d["seed"][row] == 7
    model = WorldModel.load(OUTPUT / "world.pt")
    activations = {}
    def tap(key):
        def capture(layer, inputs, output):
            activations[key] = output[0].numpy()
            if key == "h":
                activations["fusion"] = inputs[0][0].numpy()
            if key == "raw_motion":
                activations["updated"] = inputs[0][0].numpy()
        return capture
    handles = [layer.register_forward_hook(tap(key)) for layer, key in (
        (model.appearance, "appearance12"), (model.action, "action24"), (model.node, "h"),
        (model.edge, "messages"), (model.update, "residual"), (model.motion, "raw_motion"))]
    prediction, logits, _ = model(*(torch.from_numpy(a)[None] for a in arrays))
    for hook in handles:
        hook.remove()
    delta = np.diff(pose, axis=0)[0]
    truth = np.array([mask_for(after_rgb, name).sum() >= 12 for name in OBJECTS])
    probs = logits[0].sigmoid().numpy()
    pred = prediction[0].numpy()
    with np.load(OUTPUT / "held_out.npz") as saved:
        j = np.flatnonzero(saved["row"] == row).item()
        np.testing.assert_allclose(pred, saved["delta_m"][j], atol=1e-6)
        np.testing.assert_allclose(probs, saved["visibility_probability"][j], atol=1e-6)
    nodes, pooled, cmd = arrays
    weights = np.stack([encoder.patch_weights(rgb, name) for name in OBJECTS])
    patches = encoder.patch_grid(rgb)
    clouds = [backproject(mask_for(rgb, name), depth, K, T) for name in OBJECTS]
    v, u = np.nonzero(mask_for(rgb, OBJECTS[1]) & (depth > 0))
    pixel = np.array([u[len(u)//2], v[len(v)//2], 1])
    z = depth[pixel[1], pixel[0]]/1000
    cam = z*np.linalg.solve(K, pixel)
    rc = np.unravel_index(weights[1].argmax(), (16, 16))
    mean_tokens = np.stack([np.average(patches.reshape(256, 384), axis=0, weights=w.ravel()) for w in weights])
    np.testing.assert_allclose(mean_tokens/np.linalg.norm(mean_tokens, axis=1, keepdims=True), pooled, atol=1e-6)
    np.testing.assert_allclose(activations["h"]+activations["residual"], activations["updated"], atol=1e-6)
    record = dict(row=row, objects=OBJECTS, K=K, shelf_from_camera=T, pixel_uv=pixel[:2],
                  pixel_depth_m=z, pixel_camera_m=cam, pixel_shelf_m=T[:3,:3]@cam+T[:3,3],
                  valid_pixels=[len(c) for c in clouds], cube_patch_rc=np.array(rc),
                  cube_patch_token=patches[rc], patch_weights=weights, pooled384=pooled,
                  cube_patch_tokens=patches[weights[1] > 0], cube_patch_indices=np.argwhere(weights[1] > 0),
                  pool_norm=np.linalg.norm(mean_tokens, axis=1), geometry16=nodes, command31=cmd,
                  action_params_m=params, **activations, position_m=pose,
                  prediction_m=pred, actual_delta_m=delta, visibility_logits=logits[0].numpy(),
                  visibility_probability=probs, visibility_target=truth,
                  after_mask_pixels=[int(mask_for(after_rgb, name).sum()) for name in OBJECTS],
                  push_mse=np.mean(((pred-delta)/.1)**2),
                  visibility_bce=F.binary_cross_entropy_with_logits(logits[0], torch.tensor(truth).float()).item())
    return record, rgb, after_rgb, depth, clouds, patches
