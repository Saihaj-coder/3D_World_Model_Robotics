"""Train on training layouts, select checkpoints on validation, then score held-out layouts."""

import argparse
import copy
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .visual_state import KINDS
from .visual_world import WorldModel


def load(path):
    with np.load(path, allow_pickle=False) as data:
        return {k: torch.as_tensor(data[k], dtype=torch.float32) for k in data.files}


def predict(model, d):
    nodes = d["oracle"] if model.variant == "graph_oracle" else d["nodes"]
    return model(nodes, d["appearance"], d["command"])


def objective(pred, d):
    delta, visibility, success = pred
    push, grasp = d["kind"] == 1, d["kind"] == 2
    motion = (F.mse_loss(delta[push]/.10, d["delta"][push]/.10) +
              F.mse_loss(delta[grasp]/.30, d["delta"][grasp]/.30))
    vis = torch.stack([F.binary_cross_entropy_with_logits(visibility[d["kind"] == k],
                       d["visibility"][d["kind"] == k]) for k in range(3)]).mean()
    grasp_loss = F.binary_cross_entropy_with_logits(success[grasp], d["success"][grasp])
    return motion + .15*vis + .15*grasp_loss


def fit(variant, train, val):
    torch.manual_seed(217)
    model = WorldModel(variant)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.003, weight_decay=.002)
    best = float("inf")
    for epoch in range(1, 301):
        optimizer.zero_grad()
        loss = objective(predict(model, train), train)
        loss.backward()
        optimizer.step()
        if epoch % 5 == 0:
            with torch.inference_mode():
                score = objective(predict(model, val), val).item()
            if score < best:
                best, best_epoch, state = score, epoch, copy.deepcopy(model.state_dict())
    model.load_state_dict(state)
    return model.eval(), {"validation_loss": best, "epoch": best_epoch}


@torch.inference_mode()
def evaluate(model, data):
    delta, vis, success = predict(model, data)
    error = (delta-data["delta"]).norm(dim=-1)*1000
    stats = {}
    for k, name in enumerate(KINDS):
        m = data["kind"] == k
        visible = data["visibility"][m].bool()
        previous = data["nodes"][m, :, 6] >= np.log1p(12)/6-1e-7
        stats[name] = {
            "count": int(m.sum()), "motion_mm": error[m].mean().item(),
            "object_errors_mm": error[m].mean(0).tolist(),
            "stationary_mm": (data["delta"][m].norm(dim=-1)*1000).mean().item(),
            "visibility_accuracy": ((vis[m] >= 0) == visible).float().mean().item(),
            "copy_visibility_accuracy": (previous == visible).float().mean().item()}
    grasp = data["kind"] == 2
    stats["grasp"]["success_accuracy"] = ((success[grasp] >= 0) ==
                                          data["success"][grasp].bool()).float().mean().item()
    stats["grasp"]["success_prevalence"] = data["success"][grasp].mean().item()
    secondary = (data["kind"] == 1) & (data["delta"][:, 1].norm(dim=-1) > .005)
    stats["push"]["cube_moved_count"] = int(secondary.sum())
    stats["push"]["moving_cube_error_mm"] = error[secondary, 1].mean().item()
    return stats


def run(features, output):
    torch.set_num_threads(2)
    train, val = (load(features / f"{s}.npz") for s in ("train", "validation"))
    models, report = {}, {}
    for variant in ("action", "geometry", "flat", "graph", "graph_geometry", "graph_oracle"):
        model, result = fit(variant, train, val)
        result["validation"] = evaluate(model, val)
        models[variant], report[variant] = model, result
        print(variant, result["epoch"], result["validation_loss"], flush=True)
    selected = min(("flat", "graph"), key=lambda v: report[v]["validation_loss"])
    output.mkdir(parents=True, exist_ok=True)
    torch.save({"variant": selected, "weights": models[selected].state_dict()}, output / "world.pt")
    test = load(features / "test.npz")
    for variant, model in models.items():
        report[variant]["test"] = evaluate(model, test)
    with torch.inference_mode():
        pred, vis, success = predict(models[selected], test)
        np.savez_compressed(output / "held_out.npz", row=test["row"].long(), delta_m=pred,
                            visibility_probability=vis.sigmoid(), grasp_probability=success.sigmoid().masked_fill(
                                test["kind"] != 2, float("nan")))
    report["selected"] = selected
    (output / "metrics.json").write_text(json.dumps(report, indent=2)+"\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, default=Path("data/visual-features"))
    parser.add_argument("--output", type=Path, default=Path("results/visual_v1"))
    args = parser.parse_args()
    run(args.features, args.output)
