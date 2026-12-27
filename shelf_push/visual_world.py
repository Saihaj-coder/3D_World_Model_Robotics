"""One-step object dynamics, visibility and retrieval outcome predictor."""

import torch
from torch import nn

from .collect_retrieval import action_fields
from .localize import OBJECTS, mask_for


def mlp(inputs, hidden, outputs):
    return nn.Sequential(nn.Linear(inputs, hidden), nn.SiLU(), nn.Linear(hidden, outputs))


class WorldModel(nn.Module):
    def __init__(self, variant):
        super().__init__()
        self.variant = variant
        self.appearance = nn.Linear(384, 12)
        self.action = mlp(31, 32, 24)
        self.node = mlp(16+12+24, 48, 32)
        if variant.startswith("graph"):
            self.edge = mlp(64, 32, 32)
            self.update = mlp(64, 48, 32)
        else:
            self.mix = mlp(64, 64, 64)
        self.motion = nn.Linear(32, 6)
        self.visibility = nn.Linear(32, 1)
        self.success = mlp(64, 24, 1)

    def forward(self, nodes, appearance, command):
        if self.variant == "action":
            nodes = torch.zeros_like(nodes)
            command = torch.cat((command[:, :15], torch.zeros_like(command[:, 15:])), dim=1)
        visual = self.appearance(appearance)
        if self.variant in ("action", "geometry", "graph_geometry", "graph_oracle"):
            visual = torch.zeros_like(visual)
        a = self.action(command)[:, None].expand(-1, 2, -1)
        h = self.node(torch.cat((nodes, visual, a), dim=-1))
        if self.variant.startswith("graph"):
            message = self.edge(torch.cat((h, h.flip(1)), dim=-1))
            h = h + self.update(torch.cat((h, message), dim=-1))
        else:
            h = h + self.mix(h.flatten(1)).reshape_as(h)
        push, grasp = self.motion(h).chunk(2, dim=-1)
        delta = (.10*command[:, 1, None, None]*push + .30*command[:, 2, None, None]*grasp)
        return delta, self.visibility(h).squeeze(-1), self.success(h.flatten(1)).squeeze(-1)

    @classmethod
    def load(cls, path):
        saved = torch.load(path, weights_only=True, map_location="cpu")
        model = cls(saved["variant"])
        model.load_state_dict(saved["weights"])
        return model.eval()

    @torch.inference_mode()
    def forecast(self, encoder, obs, action):
        """Normal inference entry point for a hypothetical action on one observation."""
        kind, station, params = action_fields(action)
        goal = max(OBJECTS, key=lambda name: mask_for(obs.goal_rgb, name).sum())
        features = encoder.encode(obs.rgb, obs.depth_mm, obs.K, obs.world_from_camera,
                                  obs.wrist_xyz, obs.jaw_gap_m, kind, params, station, goal)
        delta, visibility, success = self(*(torch.from_numpy(x)[None] for x in features))
        return {"delta_xyz_m": delta[0].numpy(), "visible_probability": visibility[0].sigmoid().numpy(),
                "retrieval_probability": success.sigmoid().item() if kind == "grasp" else None}
