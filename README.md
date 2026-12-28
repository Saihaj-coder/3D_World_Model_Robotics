# 3D world models for shelf retrieval

Can an agent decide when to change viewpoint, push a blocker, or grasp a requested object? This project builds from predicting a single push to locating objects from RGB-D and retrieving one in a MuJoCo shelf.

## Milestone 7 — Change the request on the same shelf

On 64 fresh layouts, switching the request from the blue box to the orange cube changed the first primitive on **51/64 shelves**. A box request always began with a grasp. A cube request began with a look on 40 shelves, a push on 11, and a differently aimed grasp on 13. Ordinary retrieval MPC succeeded on **102/128 requests**. Forcing the opposite request's exact opening and then replanning succeeded on **62/128**. When transferring just the primitive and keeping its parameters appropriate for the actual goal, the comparison was **53/62 versus 49/62** eligible requests.

Median non-goal travel was 0.008 mm for box requests and 123.6 mm for cube requests. One repeated push sequence sent the blue box off the shelf and strongly affected the mean. [Paired outcomes, controlled replays and failure analysis](GOAL_SWAP_RESULTS.md) · [Experiment protocol](GOAL_SWAP_PROTOCOL.md) · [Per-shelf results](results/goal_swap_v1/pairs.csv)

## Milestone 6 — Plan a grasp through a look or a push

The controller compares a direct grasp with two-step plans using the frozen visual world model and a terminal grasp value fitted on training outcomes. The model forecasts object motion and visibility from the current wrist RGB-D. The planner tests the grasp corridor in each possible resulting layout, executes one command, reads a real observation and replans. A hidden target has several plausible centers until a camera view supplies enough points to fit it. [Worked scores, belief update and runnable example](MPC_PLANNER.md)

![Wrist views and candidate plan scores on a hidden shelf and a blocked shelf](results/mpc_v1/plan_comparison.png)

| Controller | Fixtures | Validation | Test | Mean test actions | Mean test non-goal travel |
| --- | ---: | ---: | ---: | ---: | ---: |
| Horizon-two MPC | 24/24 | 12/16 | 15/16 | 2.25 | 71.1 mm |
| MPC with predicted push displacement set to zero | 24/24 | 11/16 | 14/16 | 3.13 | 52.8 mm |
| Milestone 3 geometric controller | 24/24 | 7/16 | 13/16 | 2.31 | 64.2 mm |

Each validation or test column contains two goal requests on each of eight layouts. The stationary-push control still executes real pushes and replans on real observations. MPC gained one test extraction over that control and two over the geometric controller, while moving the other object farther on average. On the failed test request (layout 31, orange cube), two pushes and two looks ended with no feasible candidate. This is an initial comparison on a small two-object benchmark. [All results](results/mpc_v1/metrics.json) · [Decision traces](results/mpc_v1/trials.json)

## Milestone 5 — Train the visual world model

Given a wrist RGB-D observation and a hypothetical look, push or grasp, the trained model predicts what happens one action later. Frozen DINOv2 patch embeddings supply appearance. Backprojected depth supplies shelf geometry. A two-object graph combines both with the proposed action and predicts object displacements, visibility and grasp success. [Architecture, worked example, loss and reproduction commands](VISUAL_WORLD_MODEL.md)

![Architecture and an example held-out forecast](results/visual_v1/architecture.png)

Inspect a real forward pass from patch weights to loss in the [illustrated tensor walkthrough](VISUAL_WORLD_MODEL.md). The [four-page vector PDF](results/visual_v1/architecture_plates.pdf) shows the encoder internals, measured point cloud, both predictors and training targets. The [numeric trace](results/visual_v1/row4.json) contains the complete pooled DINO vectors, fused tokens, messages, logits and targets for the same push.

We trained on 48 layouts, selected a checkpoint on eight validation layouts and evaluated once the model selection was fixed on eight separate test layouts. Removing repeated transitions left 816 training, 136 validation and 136 test examples. AdamW optimized the full training batch for 300 epochs with one fixed initialization per architecture. Checkpoints were compared every five epochs using the combined validation loss. Among the two DINOv2 models the graph checkpoint at epoch 165 had the lowest validation loss (0.0764 versus 0.0838 for the flat network).

| Model inputs and interaction | Validation push error | Test push error | Test grasp motion error |
| --- | ---: | ---: | ---: |
| Copy object positions | 44.09 mm | 41.46 mm | 69.70 mm |
| Command only, flat network | 23.34 mm | 24.43 mm | 76.29 mm |
| RGB-D geometry, flat network | 20.99 mm | 24.11 mm | 58.58 mm |
| Geometry + DINOv2, flat network | 22.33 mm | **22.72 mm** | 65.28 mm |
| RGB-D geometry, graph network | 24.00 mm | 24.51 mm | 59.75 mm |
| Geometry + DINOv2, graph network (selected) | 20.67 mm | 23.36 mm | 61.45 mm |
| Privileged centers and sizes, graph diagnostic | 20.30 mm | 23.79 mm | 59.83 mm |

Errors average the Euclidean displacement error of both objects. The privileged diagnostic replaces observed geometry with simulator centers and sizes, removes appearance, and retrains the predictor. Its test result is close to the visual graph's. With these eight layouts we cannot reliably assign a fraction of the error to perception. On the five test pushes that moved the cube more than 5 mm, the selected graph's cube error was 26.34 mm versus 20.79 mm for the flat visual model. The present sample gives no consistent graph advantage on contact dynamics.

The selected model classified **77 of 96 grasp outcomes** correctly. Always predicting failure gets 64 of 96. It also predicted both objects visible on all 16 looks. Both objects actually appeared in every resulting view, so an always-visible rule also scores 100%. The dataset uses two color-coded cuboids and commands scripted with simulator access. These results measure one-step forecasts under that collection policy. [Checkpoint](results/visual_v1/world.pt) · [Per-action metrics](results/visual_v1/metrics.json) · [Held-out predictions keyed by dataset row](results/visual_v1/held_out.npz)

## Milestone 4 — Collect sequences for the visual world model

The [retrieval-v1 dataset](datasets/retrieval-v1) contains **1,664 transitions in 768 short sequences from 64 layouts**. Each sequence requests one of two cuboids. Four arrangement families vary separation and occlusion. Each layout samples object dimensions, masses at fixed density, positions, and yaw. For each goal we reset the same layout six times to try alternative actions. On training layout 0, after the same camera move, a forward push moved the blue box 142 mm and the orange cube 103 mm. A lateral push moved the box 152 mm and left the cube still. The missed push moved neither object appreciably.

| Split | Layouts | Transitions | Distinct pushes | Pushes moving both objects >5 mm | Initially fully hidden orange cubes |
| --- | ---: | ---: | ---: | ---: | ---: |
| Train | 48 | 1,248 | 144 | 24 | 25 |
| Validation | 8 | 208 | 24 | 3 | 4 |
| Test | 8 | 208 | 24 | 5 | 5 |

All branches, requests and frames from a layout share a split. Physical pushes are repeated for both goals, so motion fits and counts use one copy. The scripts include successful extractions, obstructed approaches, empty grasps and pushes through free space. Each sequence ends after its grasp attempt, even when the simulator would permit a retry. The scripts use simulator poses to aim exploration commands. At training time the predictor can read the current observation and the command, and the simulator poses supply the target displacement.

### Read one push as a training example

```python
import numpy as np

with np.load("datasets/retrieval-v1/train.npz") as d:
    i = np.flatnonzero((d["seed"] == 0) & (d["goal"] == "target_cube") &
                       (d["action"] == "push") & (d["branch"] == "forward"))[0]
    rgb, depth = d["rgb"][i, 0], d["depth_mm"][i, 0]
    K, camera = d["K"], d["world_from_camera"][i, 0]
    start, end = d["action_params"][i, :6].reshape(2, 3)
    before, after = d["label_object_pose"][i, :, :, :3]
    print("Observed displacement per object (m)", after - before)
```

In milestone 5, the encoder can turn the before RGB into features, and depth and camera calibration can place those features in shelf coordinates. The predictor will take that scene description and a candidate push and predict both objects' motion. The recorded after pose lets us score the prediction even when an object disappears behind its neighbor.

**File guide.** Each split is one compressed NumPy archive. A row represents one action. Sensor arrays have a before/after axis immediately after the row index. RGB is uint8 at 96 × 128, depth is uint16 optical-axis millimeters, and calibration maps camera coordinates to shelf coordinates. Wrist XYZ and jaw gap are in meters. The action vector stores start XYZ and end XYZ for pushes, or center XYZ and opening in the seventh element for grasps. Looks use the separate `look_station` field. `ref_{seed}_{goal}` stores the reference crop. The `objects` array names the order of privileged pose and half-size labels. A pose contains XYZ in meters followed by a wxyz quaternion. Group rows by seed, branch and goal and sort by step to recover a trajectory.

**First learning curve.** A ridge regression uses the push command and each object's median visible 3D point relative to the push start, plus its visible pixel count. Mean validation displacement error across objects was 38.21, 31.68, 31.97 and 29.87 mm with 8, 16, 24 and 48 training layouts. At 48 layouts, predicting zero motion gave 44.09 mm and fitting the command alone gave 29.40 mm. These 24 validation pushes give us a baseline. The current visual features have yet to show an advantage, and broader contact and miss variation would help test what the camera adds. [Metrics and outcome counts](datasets/retrieval-v1/metrics.json)

Generate a fresh copy with `python -m shelf_push.collect_retrieval data/retrieval-v1 --layouts 64`. Verify resets, sequence continuity, goals, splits and the validation curve with `python -m shelf_push.check_retrieval_data data/retrieval-v1`. [Collector and action scripts](shelf_push/collect_retrieval.py) · [Verifier and baseline](shelf_push/check_retrieval_data.py)

## Milestone 3 — Retrieve the requested object

Give the robot a reference picture of the orange cube or the blue box. Its first observation comes from a wrist-mounted RGB-D camera in front of the shelf. Each turn, it can **look** from the front, left or right, **push** between two shelf coordinates with its fingers closed, or **grasp** at a 3D center with a chosen opening. Every attempt uses one of six actions and returns a fresh wrist observation. A successful grasp must lift the requested object and carry it entirely past the shelf edge with both fingers still in contact. Extracting the other object ends the episode with zero reward.

![Three orange-cube retrievals. The left pane shows the last wrist observation used for a decision. The right pane shows the gripper executing it.](results/retrieval_v0/retrieval.gif)

| Shelf layout | Actions for the orange cube | Orange cube successes (full / grasp-only) | Blue box successes (full / grasp-only) |
| --- | --- | ---: | ---: |
| Direct | Grasp | 8/8 · 8/8 | 8/8 · 8/8 |
| Hidden cube | Look left → grasp | 8/8 · 0/8 | 8/8 · 8/8 |
| Blocked approach | Push blue box aside → grasp | 8/8 · 0/8 | 8/8 · 8/8 |

On the hidden shelf, the grasp-only policy could not locate the orange cube in its initial view. On the blocked shelf, it located the cube, but the gripper touched the blue box on the way in. On those same shelves, changing just the reference to the blue box made an immediate grasp succeed. Each row uses eight variations of one hand-designed arrangement, with up to 4 mm of position jitter on each horizontal axis and about 2° of yaw in either direction. These trials test the action primitives and goal selection on two known shapes. [Commands, outcomes and simulated durations for all 96 trials](results/retrieval_v0/trials.json)

### Follow one retrieval

1. [gripper.xml](shelf_push/gripper.xml) defines a wrist that moves along three Cartesian axes, a camera mount, and two force-limited fingers. The gripper faces into the shelf. Its camera aims toward the shelf as the wrist moves.
2. [retrieval.py](shelf_push/retrieval.py) turns one decision into physical motion. For a grasp it approaches from the front, stops if the approach is obstructed, closes the fingers, lifts and withdraws. MuJoCo computes the contact forces that carry the object. At the end, the simulator checks which object is between the fingers and whether it cleared the shelf.
3. [run_retrieval.py](shelf_push/run_retrieval.py) connects the milestone 2 localizer to a rule-based controller. It identifies the requested color from the reference picture, fits object centers in shelf coordinates from calibrated RGB-D views, and checks the gripper's approach for obstacles. It keeps earlier views across camera moves and measures the scene again after a push. Its decisions use observations and known object sizes. This is the baseline for a future learned planner.

```python
from shelf_push.retrieval import RetrievalTask
from shelf_push.run_retrieval import GeometricPolicy

task = RetrievalTask()
policy = GeometricPolicy()
obs = task.reset(layout="peek", seed=0, goal="target_cube")
while not task.done:
    action = policy.decide(obs)
    if action is None:  # No view yielded a usable target estimate
        break
    obs, reward, done, info = task.step(action)
    print(action, info["status"], reward)
```

Run the paired evaluation and render a replay with `python -m shelf_push.run_retrieval --seeds 8 --demo --output data/milestone3`. Run the geometry and retrieval tests with `python -m unittest discover -s tests -v`. Both run on CPU.

## Milestone 2 — Locate objects from RGB-D

Can we find the center of a partly hidden object using the camera images? On the four held-out shelf layouts, combining the front and oblique views produced a target estimate in **13 of 16 captures**, with a **1.17 mm mean 3D center error** on those 13. Both cameras completely missed the target in the remaining three. The blue blocker was visible in every capture.

| Camera input | Blocker coverage | Blocker mean error | Target coverage | Target mean error |
| --- | ---: | ---: | ---: | ---: |
| Front | 16/16 | 0.207 mm | 4/16 | 0.88 mm |
| Oblique | 16/16 | 0.032 mm | 11/16 | 1.40 mm |
| Both | 16/16 | 0.024 mm | 13/16 | 1.17 mm |

Coverage counts estimates supported by at least 12 valid object pixels across the selected views. Error is Euclidean distance to the MuJoCo object center, conditional on an estimate. The four layouts each contribute the common starting frame once and one final frame for each of the three commands. On the **same four** target captures observable from the front, switching from front-only to fused reduced error from 0.88 to 0.05 mm. As a size-free baseline, the midpoint of the visible points' axis-aligned bounds missed the target center by 11.00 mm on the same 13 captures where the fused estimator returned a result.

### How one estimate works

1. **Separate the visible objects.** In [localize.py](shelf_push/localize.py), `mask_for` identifies the blue blocker and orange target by color. `backproject` takes each valid masked pixel, converts its axial depth from millimeters to meters and uses the camera intrinsics to obtain a 3D point. The known camera-to-shelf transform puts both views in one coordinate system.
2. **Fit the center.** `fit_center` fits an upright cuboid of known dimensions to the measured surfaces. It searches over the center and yaw. Neighboring depth pixels help reject poses that would fill observed free space. A weak preference for the observed midpoint resolves ties in poorly observed directions. A capture below the pixel threshold returns an unknown position (`NaN`).
3. **Score it.** [evaluate_localization.py](shelf_push/evaluate_localization.py) compares the estimate to the simulator label after fitting. Each estimator call uses one capture time. The estimator receives RGB-D and calibration plus the two objects' fixed dimensions. The scoring labels, robot command and later frames are outside its inputs.

![The hardest held-out estimate. The thin orange strip supplies the only visible target pixels. The top view marks its visible surfaces and the estimated and true centers.](results/rgbd_v0/test_example.png)

On layout 23 after the missed push, the oblique image contained just 12 valid target pixels and the front image contained zero. The estimated center was 6.70 mm from ground truth. The circle can project onto the blue blocker because the target's center is behind it. Submillimeter values elsewhere reflect the ideal calibrated renderer, flat colors, known rigid dimensions and a fit across many depth samples. These results apply to settled cuboids in this simulation.

### Try it

```python
import numpy as np
from shelf_push.localize import cuboid_half_sizes, fit_center, object_views

with np.load("datasets/push-v0.npz") as batch:
    i = np.flatnonzero((batch["seed"] == 7) & (batch["branch"] == "left"))[0]
    views = object_views(batch["rgb"][i, 0], batch["depth_mm"][i, 0],
                         batch["K"], batch["world_from_camera"], "target_cube")
    estimate = fit_center(views, cuboid_half_sizes()["target_cube"])
    print("Visible pixels per view:", [len(v.points) for v in views])
    print("Estimated shelf XYZ in meters:", estimate.fitted_center)
    truth = batch["label_object_pose"][i, 0, 1, :3]
    print("3D center error in mm:", 1000 * np.linalg.norm(estimate.fitted_center - truth))
```

Reproduce with `python -m shelf_push.evaluate_localization --output data/milestone2`. The [saved center estimates](results/rgbd_v0/fused_centers.npz) cover all 96 episodes in dataset order. `center_xyz_m` has axes episode × before/after × blocker/target × XYZ. `pixels_per_view` uses front/oblique counts on its last axis. Orientation is a nuisance variable in the fit and is not exported as an observed pose. [Metrics by split](results/rgbd_v0/metrics.json) · [Per-capture errors and pixel counts](results/rgbd_v0/capture_errors.csv)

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

For this controlled pilot the target is an orange cube, the blocker is a blue box, and the actuator is a scripted, position-controlled spherical fingertip. The collector uses the initial blocker position to place the probe. Two fixed virtual cameras record simultaneous, flat-color RGB and optical-axis depth before the action and after the probe lifts, parks and the objects settle. Multi-view training data are available even when an individual camera cannot see the target. Milestone 3 adds wrist-mounted sensing and grasp execution. Model-predictive control is a later experiment. The [project brief](PROJECT_BRIEF.md) describes the larger shelf-search study and its proposed PyBullet benchmark.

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
