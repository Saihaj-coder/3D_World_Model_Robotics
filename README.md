# A 3D world model for shelf retrieval

Give a simulated gripper a picture of the object you want. Should it reach in now, move its wrist camera for a better view, or push the other object aside? This project trains an action-conditioned world model on RGB-D interactions and uses it to make that decision in MuJoCo.

[**Download the narrated demo (1:08, MP4)**](https://raw.githubusercontent.com/Saihaj-coder/3D_World_Model_Robotics/main/demo/shelf-retrieval.mp4) · [Read the transcript](demo/transcript.md) · [Explore the model architecture](VISUAL_WORLD_MODEL.md) · [Read the experiment](GOAL_SWAP_RESULTS.md)

[![Two synchronized replays of shelf 76. The left gripper extracts the requested blue box directly. The right gripper pushes the box aside before extracting the requested orange cube.](demo/paired-replay.gif)](demo/shelf-retrieval.mp4)

Both runs begin with identical physics and wrist images. The outside camera lets you see the fingers clear the shelf. The robot makes its decisions from the camera on its wrist.

## What changed when we changed the request?

We reset each of **64 previously unseen simulated shelves** twice, once per target, and gave the gripper six actions per request. Changing only the reference picture changed the first **action type on 51 of 64 shelves**. The blue box always prompted a grasp. For the orange cube, the first move was a look on 40 shelves, a push on 11, and a grasp on 13. In those last 13 pairs, the gripper aimed at a different object.

| What the planner rewards | Blue box retrieved | Orange cube retrieved | Total |
| --- | ---: | ---: | ---: |
| Expected retrieval success | 58/64 | **44/64** | **102/128 (79.7%)** |
| Information about the target’s location | 58/64 | 18/64 | 76/128 (59.4%) |
| Information about both objects’ locations | 58/64 | 18/64 | 76/128 (59.4%) |

All three planners used the same world model and the same candidates at a given state and goal. **All 26 extra extractions came from cube requests.** Knowing where the cube is and having enough room to grasp it are different conditions. On shelf 76, the gripper already had a cube estimate. Pushing the box left cleared its approach.

**The tradeoff was movement of the other object.** We summed the distance its center moved between successive action endpoints, counting successful and failed requests. For retrieval MPC, median non-goal travel was **0.008 mm** when requesting the front box and **123.6 mm** when requesting the rear cube. One sequence pushed the box off the shelf. Including its continued fall, that trial recorded 22.87 m of travel. The benchmark uses two known, color-coded cuboids with the box in front. These results apply to new arrangements of that pair. [Per-shelf measurements](results/goal_swap_v1/pairs.csv) · [Interventions, confidence intervals and failure replay analysis](GOAL_SWAP_RESULTS.md)

## How the gripper plans without rendering future images

1. **Observe.** A wrist camera records color and depth. A reference crop identifies the requested object by color. Frozen DINOv2-S/14 patch features are pooled over each object’s color mask. Calibrated depth puts its visible surfaces in shelf coordinates.
2. **Predict.** For each object, concatenate 16 geometry values, 12 learned appearance features and a shared 24-value action embedding. A graph network exchanges a message between the two object nodes. Given one command, it predicts each object’s 3D translation and next-view visibility. A separate head estimates success for an observed-state grasp. The training targets come from executing the command in simulation. [Tensor shapes, loss and a worked forward pass](VISUAL_WORLD_MODEL.md) · [Zoomable architecture figures](results/visual_v1/architecture_plates.pdf)
3. **Act and reobserve.** Model-predictive control (MPC) scores a direct grasp against a look or push followed by a possible grasp. It tests visibility and gripper clearance over plausible object locations and uses a grasp value fitted on training outcomes. It executes only the first command, reads the wrist camera again and replans. [Two decisions with actual candidate scores](MPC_PLANNER.md)

The world-model dataset contains **1,664 transitions from 64 layouts**, split by layout into 48 training, eight validation and eight test layouts. The 64 shelves in the table above are additional evaluation layouts. The graph checkpoint was selected on validation loss. On the eight world-model test layouts its mean push displacement error was 23.36 mm, compared with 22.72 mm for the flat DINOv2 model and 41.46 mm for predicting zero motion. [Dataset](datasets/retrieval-v1) · [Model comparisons](MILESTONES.md#milestone-5--train-the-visual-world-model)

## Reproduce the demo shelf on CPU

From a clone of this repository, create a Python 3.12 virtual environment with `python -m venv .venv`. Activate it with `.\.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` on macOS/Linux. The predictor checkpoint and training transitions are included. Download the frozen image encoder once (use `curl.exe` for the curl command in Windows PowerShell). The loader verifies its checksum.

```sh
python -m pip install -r requirements.txt
curl -fL --create-dirs -o data/dinov2-small.onnx https://huggingface.co/Xenova/dinov2-small/resolve/main/onnx/model.onnx
python -m shelf_push.goal_swap --start 76 --count 1 --workers 1 --output data/demo76
python -m shelf_push.analyze_goal_swap --directory data/demo76
python -m shelf_push.draw_goal_swap --directory data/demo76
```

Open `data/demo76/same_shelf.gif` for the synchronized replay and `data/demo76/pairs.csv` for both requests’ commands, extraction outcomes and measured travel. The expected openings are **grasp** for the blue box and **push left** for the orange cube. Both requests succeed.

## Follow the implementation

| To explore | Start here |
| --- | --- |
| Wrist, fingers, camera and action primitives | [Gripper model](shelf_push/gripper.xml) · [MuJoCo task](shelf_push/retrieval.py) |
| Data collection, splits and simulator supervision | [Interaction collector](shelf_push/collect_retrieval.py) · [Dataset verifier](shelf_push/check_retrieval_data.py) |
| RGB-D encoding, graph dynamics and loss | [Visual encoder](shelf_push/visual_state.py) · [Predictors](shelf_push/visual_world.py) · [Training](shelf_push/train_visual_world.py) |
| Planning and evaluation | [MPC controller](shelf_push/mpc.py) · [Paired experiment protocol](GOAL_SWAP_PROTOCOL.md) · [Episode logs](results/goal_swap_v1/trials.jsonl) |

[Milestone walkthroughs and earlier baselines](MILESTONES.md) · [Training and checkpoint reproduction](VISUAL_WORLD_MODEL.md#how-to-reproduce-it) · [Full 64-shelf reproduction](GOAL_SWAP_PROTOCOL.md#reproduce-the-experiment)
