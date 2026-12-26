# 3D world models for shelf retrieval

Can an agent decide when to change viewpoint, push a blocker, or grasp a requested object? The first milestone studies a smaller question. When a spherical fingertip pushes a box, how far does the box move, and does it bump a nearby target?

## First dataset

[push-v0.npz](datasets/push-v0.npz) contains **96 one-action episodes from 32 simulated layouts**, generated with MuJoCo 3.3.7. Each layout is reset to the same initial state three times. Two pushes approach opposite sides of the blocker's front face. A third passes beside both objects as a no-contact control. The seeded layouts vary the initial object positions, yaw and separation. The splits contain 24 training, four validation and four test layouts.

For this controlled pilot the target is an orange cube, the blocker is a blue box, and the actuator is a scripted, position-controlled spherical fingertip. The collector uses the initial blocker position to place the probe. Two fixed virtual cameras record simultaneous, flat-color RGB and optical-axis depth before the action and after the probe lifts, parks and the objects settle. Multi-view training data are available even when an individual camera cannot see the target. Wrist-mounted sensing, grasp execution, learned dynamics, and MPC are subsequent experiments. The [project brief](PROJECT_BRIEF.md) describes the larger shelf-search study and its proposed PyBullet benchmark.

### Inspect one example

```python
import numpy as np
from PIL import Image

with np.load("datasets/push-v0.npz", allow_pickle=False) as batch:
    before, after = batch["rgb"][0, :, 1]  # First episode, side camera
    print("Push start and end (meters):", batch["action_xyz"][0])
    poses = batch["label_object_pose"][0]
    print("Box and target displacement (meters):", poses[1, :, :3] - poses[0, :, :3])
    Image.fromarray(np.concatenate([before, after], axis=1)).show()
```

| Array | Dimensions or meaning |
| --- | --- |
| `seed`, `branch`, `split` | One layout ID, action variant, and split per episode. Branches are ordered left, right, miss. |
| `rgb` | uint8, ordered as episode × time (before/after) × view (front/oblique) × 96 × 128 × RGB. |
| `depth_mm` | uint16, same axes through image width. Axial depth in millimeters. Zero indicates no ray hit. |
| `K`, `world_from_camera` | Shared 3 × 3 camera intrinsics, then one 4 × 4 camera-to-world transform per view. Camera axes are right, down, forward. |
| `pusher_home_xyz`, `action_xyz` | Common parked fingertip position at capture times, and episode × (start/end of push) × xyz in world coordinates, meters. |
| `label_object_pose` | Privileged training/evaluation labels. Episode × time × object (blocker/target) × (x, y, z in meters, quaternion w, x, y, z). |

### Reproduce and verify

Use Python 3.12 in a virtual environment. From the repository root run:

```sh
python -m pip install -r requirements.txt
python -m shelf_push.collect data/reproduced.npz
python -m shelf_push.verify data/reproduced.npz
```

The collector requires a new output path. To check the published batch directly, run `python -m shelf_push.verify datasets/push-v0.npz`. On the published batch 56 of the 64 contact pushes moved the target more than 5 mm, and the maximum no-contact drift was 0.0034 mm. The verifier backprojected 336,246 visible object pixels onto the labeled object surfaces. The maximum surface error was 0.496 mm with depth stored to the nearest millimeter. These are simulation and data-integrity measurements.

**Read the code in this order.** [scene.xml](shelf_push/scene.xml) defines the bodies and contact surfaces. [environment.py](shelf_push/environment.py) executes one push and converts ray hits into RGB-D observations. [collect.py](shelf_push/collect.py) pairs observations and commands and assigns entire layouts to splits. [verify.py](shelf_push/verify.py) checks the paired resets, split integrity, controls and depth geometry.
