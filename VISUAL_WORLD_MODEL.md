# Inside the shelf world model

Ask the model *“What would happen if I moved left, pushed here, or tried this grasp?”* Give it one wrist observation and one hypothetical command. It forecasts a single decision step. You can ask about another command while the real simulator stays at the same instant. The later planner will use those forecasts to choose its actions.

![Architecture of the trained visual world model, from wrist observations through two interacting object representations to motion, visibility and extraction forecasts](results/visual_v1/architecture.png)

## Trace the push shown in the diagram

The gripper is at the right viewing station on held-out layout 7. Its proposed command starts between the closed jaws at shelf XYZ (−105, −158, 33) mm and ends at (−105, −34, 33) mm. The wrist will advance about 125 mm. The question is how much of that motion reaches the blue box, and whether the orange cube behind it also moves.

1. **Read appearance.** The wrist returns one 128 × 96 RGB image and an aligned depth map. We resize the RGB to 224 × 224 and normalize the channels. Frozen DINOv2-S/14 produces a 16 × 16 grid of 384-dimensional patch embeddings. The blue and orange color masks tell us which patches overlap each object. We average patch embeddings with weights proportional to mask area, normalize the vector, and learn a projection from 384 values to 12. A hidden object gets a zero pooled embedding. The mask also provides an explicit observation flag.
2. **Put the pixels on the shelf.** At an original image pixel `(u,v)`, depth gives the distance `z` along the optical axis in meters. Its camera coordinates are `((u−cx)z/fx, (v−cy)z/fy, z)`. Camera rotation and translation place that point in the shelf frame. We summarize each object's visible points with a bounding-box midpoint and spans. A front surface can bias this midpoint toward the camera. We also include the pixel count, observation flag, two identity bits, and vectors from the action start and nearest point on its path to the midpoint. That makes **16 geometry values per object**. Missing geometry uses a zero placeholder and the observation flag. The deployed model never receives hidden object poses or true dimensions.
3. **Describe the candidate command.** A 31-value vector includes the action type, its metric parameters, the proposed look station, the requested object for a grasp, the current wrist XYZ and jaw gap, and the current camera transform. The reference picture identifies the requested color. A small network maps the vector to **24 values**. Both objects receive the same command. Their geometry differs, so the same path can intersect one object and miss the other.
4. **Let one object affect the other.** For each object, concatenate 12 appearance, 16 geometry and 24 action values. A shared neural network turns the resulting 52 values into 32. In the selected graph network, a small network reads the two object vectors in receiver/sender order to compute a message. Each receiver combines that message with its own vector. One round lets the cube's forecast depend on what the push might do to the box. The message is learned from outcomes and has no explicit contact-force label.
5. **Read the forecast.** The model predicts roughly +83 mm of forward box travel and +37 mm of forward cube travel. MuJoCo measured +108 mm and +72 mm. The network anticipated movement of the second object and underestimated its magnitude. These are shelf-axis displacements. For a located object, adding the predicted XYZ change to its estimated center gives an estimated next center. A displacement alone cannot locate an object whose starting center is unknown.

## Why train on look and grasp too?

| Proposed action | What can change in one decision step | Outputs used |
| --- | --- | --- |
| Look from a side station | Camera pose, occlusion, which objects are visible | The command specifies the destination. Copy object positions and predict a visibility probability per object in the new view. |
| Push along a segment | Position of the contacted object, motion of a neighbor, visibility after settling | Predict two XYZ displacements and two next-view visibility probabilities. |
| Grasp at XYZ with a given opening | The gripper can extract the requested object, move another one, hit an obstacle or close on empty space | Predict two XYZ displacements, two visibility probabilities and the probability of successful extraction. |

Push was the first experiment because it separates contact dynamics from view selection and extraction. All three actions now train the same model. This version's *state* consists of task-relevant quantities. It predicts object translation, visibility, and the grasp outcome. Wrist motion is executed by the existing primitives. Image synthesis, object rotation, continuous joint trajectories, and a persistent belief over hidden objects remain outside this one-step model.

## What training optimizes

Each example has an actual action and its before/after measurements. The network sees the before observation and action. The targets come from the completed transition.

| Loss term | Target | Exact calculation |
| --- | --- | --- |
| Push motion | True after XYZ minus true before XYZ, per object | Mean squared error over push examples, both objects and XYZ coordinates, with displacement measured in units of 0.10 m |
| Grasp motion | The same displacement target after the grasp attempt | Same calculation on grasps, in units of 0.30 m |
| Visibility | For each object, whether its color occupies at least 12 pixels of the after image | Binary cross-entropy on logits, averaged within each action type and then equally across the three types |
| Retrieval | The simulator's binary reward for physical extraction of the requested object | Binary cross-entropy on the grasp-success logit, averaged over grasps |

**Total loss = push motion loss + grasp motion loss + 0.15 × visibility loss + 0.15 × retrieval loss.** The motion scales keep larger grasp travel from dominating. A 10 mm error on one push coordinate contributes `(0.010/0.10)² = 0.01` before averaging. A successful grasp predicted with probability 0.8 contributes `−ln(0.8) ≈ 0.223` to the unweighted retrieval loss. Looks have a fixed zero-motion output. The held-out simulator drift on looks averaged 0.008 mm.

Gradients update the appearance projection, command encoder, object and interaction networks, and output heads. DINOv2, color masking, backprojection and simulator labels stay fixed. Supervision comes directly from measured outcomes. This differs from a JEPA objective that asks a predictor to match a target encoder's future embedding. The reported motion metric is mean Euclidean 3D error per object in millimeters, distinct from the coordinate-wise squared training loss.

## How to reproduce it

Install the repository requirements in a Python 3.12 environment. Training and inference run on CPU. From the repository root, create the local data folder if needed and run the following commands. The encoder loader checks the SHA-256 of the downloaded weights.

```sh
curl -fL https://huggingface.co/Xenova/dinov2-small/resolve/main/onnx/model.onnx -o data/dinov2-small.onnx --create-dirs
python -m shelf_push.visual_data
python -m shelf_push.train_visual_world
python -m shelf_push.draw_visual_world
python -m unittest discover -s tests -v
```

Try a hypothetical push from the initial camera on a blocked shelf. Calling `forecast` reads the observation. Calling `task.step` would execute the action.

```python
from shelf_push.retrieval import Push, RetrievalTask
from shelf_push.visual_state import VisualEncoder
from shelf_push.visual_world import WorldModel

encoder = VisualEncoder("data/dinov2-small.onnx")
model = WorldModel.load("results/visual_v1/world.pt")
task = RetrievalTask()
obs = task.reset(layout="blocked", seed=0)
candidate = Push((0.0, -0.18, 0.033), (0.0, -0.05, 0.033))
print(model.forecast(encoder, obs, candidate))
```

Read [visual_state.py](shelf_push/visual_state.py) for image encoding and geometry, [visual_world.py](shelf_push/visual_world.py) for message passing and inference, [visual_data.py](shelf_push/visual_data.py) for transition targets, and [train_visual_world.py](shelf_push/train_visual_world.py) for the loss, ablations and checkpoint selection. [Frozen encoder distribution](https://huggingface.co/Xenova/dinov2-small) · [Held-out forecasts](results/visual_v1/held_out.npz) · [All metrics](results/visual_v1/metrics.json)
