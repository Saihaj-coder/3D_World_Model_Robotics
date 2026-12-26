# 3D world models for shelf retrieval

Can an agent decide when to change viewpoint, push a blocker, or grasp a requested object? The first milestone studies a smaller question. When a spherical fingertip pushes a box, how far does the box move, and does it bump a nearby target?

## Milestone 1 — Predict one push

Given the initial simulator poses of both objects and a proposed push, a small CPU-trained neural network predicts the 3D displacement of each object after settling. On **12 transitions from four held-out layouts**, the target's mean endpoint error was **8.82 mm**. The strongest baseline averaged the training outcomes for each command and reached **15.67 mm**. That baseline retained a slight advantage for the directly pushed box.

| Method | Box error (mm) | Target error (mm) |
| --- | ---: | ---: |
| Both objects stay still | 66.79 | 32.56 |
| Only the box moves by its typical displacement for the command | 5.20 | 32.56 |
| Both objects move by their typical displacements for the command | 5.20 | 15.67 |
| State-and-action neural network | 5.49 | 8.82 |

Endpoint error is the Euclidean distance between predicted and measured final centers in 3D, averaged over episodes. All three matched actions per layout count equally. On the eight contact pushes, the network's target error was 11.78 mm versus 23.51 mm for the command-average baseline. On the four misses, the network predicted small spurious movements and its target error was 2.89 mm. Its largest target error was 27.35 mm on layout 15's left push. It predicted 61.7 mm of forward target travel where MuJoCo measured 38.7 mm. Results cover the same shapes and three scripted commands as training. The inputs use privileged starting poses, and the outputs describe translation.

![Top-down overlay for the first held-out layout. Squares show starting centers, circles measured endpoints and crosses predicted endpoints.](results/push_v0/held_out_layout.png)

### Follow one prediction through the code

1. In [predictor.py](shelf_push/predictor.py), `state_action_features` measures the target and fingertip start relative to the box, adds the commanded travel vector and encodes both starting yaw angles. This gives 13 numbers. Layout IDs, branch labels, images and future poses are excluded from the inputs.
2. In [train_predictor.py](shelf_push/train_predictor.py), `fit_mlp` trains one 24-unit tanh hidden layer to predict six displacement coordinates. Training uses 72 examples from 24 layouts. Twelve examples from four separate validation layouts select the regularization strength by mean endpoint error across the two objects. Two candidate fits converged. A third produced an optimizer warning and was excluded. The selected model was frozen before test scoring.
3. In `predict_delta`, the saved weights turn a proposed action and initial poses into two XYZ vectors in meters. Add them to the initial centers to obtain the predicted final positions. `typical_motion` is the stronger baseline: it finds the closest training command by its travel vector and uses the mean displacement for that command.

```python
import numpy as np
from shelf_push.predictor import PushPredictor

model = PushPredictor.load("results/push_v0/predictor.npz")
with np.load("datasets/push-v0.npz") as batch:
    i = np.flatnonzero((batch["seed"] == 7) & (batch["branch"] == "left"))[0]
    before, after = batch["label_object_pose"][i]
    predicted = before[:, :3] + model.predict_delta(before, batch["action_xyz"][i])
    print("Box and target endpoint errors (mm):", 1000 * np.linalg.norm(predicted - after[:, :3], axis=1))
```

After installing `requirements.txt`, reproduce the fit, checkpoint, metrics and figure with `python -m shelf_push.train_predictor --output data/milestone1`. [Validation trials, splits and test metrics](results/push_v0/metrics.json) · [Per-episode test errors](results/push_v0/test_errors.csv) · [Trained weights](results/push_v0/predictor.npz)

## First dataset

[push-v0.npz](datasets/push-v0.npz) contains **96 one-action episodes from 32 simulated layouts**, generated with MuJoCo 3.3.7. Each layout is reset to the same initial state three times. Two pushes approach opposite sides of the blocker's front face. A third passes beside both objects as a no-contact control. The seeded layouts vary the initial object positions, yaw and separation. The splits contain 24 training, four validation and four test layouts.

For this controlled pilot the target is an orange cube, the blocker is a blue box, and the actuator is a scripted, position-controlled spherical fingertip. The collector uses the initial blocker position to place the probe. Two fixed virtual cameras record simultaneous, flat-color RGB and optical-axis depth before the action and after the probe lifts, parks and the objects settle. Multi-view training data are available even when an individual camera cannot see the target. RGB-D state estimation, wrist-mounted sensing, grasp execution and MPC are subsequent experiments. The [project brief](PROJECT_BRIEF.md) describes the larger shelf-search study and its proposed PyBullet benchmark.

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
