# Planning two actions ahead from a single wrist image

The shelf model predicts a **change in the 3D scene**, but its encoder expects a real RGB-D observation. How can the robot score a second action? In this implementation the second action is a *conditional grasp*. We evaluate whether a grasp would be possible in the **forecast object layout**. We choose its physical coordinates later, once the robot actually sees the shelf.

![Real wrist images before and after the selected action, alongside the scores for every candidate first action on two shelves.](results/mpc_v1/plan_comparison.png)

The images in the right column were captured **after** executing the selected action. The bars in the middle were computed **before** either of those images existed. The cross is the next grasp chosen from the real observation. Green marks the selected first action, including when all available plans have negative utility.

## One real observation, several hypothetical shelves

1. **Measure.** Match the goal reference by color. Segment each object in the real RGB-D image, backproject its points into shelf coordinates, and fit a nominal cuboid center using the accumulated camera views. A fitted center is an estimate. The policy receives neither the simulator's true centers nor the dimensions sampled for this episode.
2. **Represent missing information.** When both centers are known, one estimated layout suffices. For a hidden object, build a 20 mm XY grid at its nominal resting height. Project candidates into all measured views. Candidates behind measured surfaces receive more weight than points in observed free space. Out-of-frame positions retain some weight. Sparse object pixels, when present, favor nearby centers. Draw up to 96 nonintersecting layouts. These are possible locations, not observations. An object without a fitted center cannot be grasped immediately.
3. **Predict a first action.** Enumerate immediate grasp, unvisited camera stations, and reachable 12 cm and 18 cm lateral pushes of the non-goal object in both directions. For each look or push, the frozen milestone 5 network reads the **real current observation** and the candidate command. A look carries positions forward. A push adds the network's predicted displacement to *both* objects in each hypothesis. The same learned displacement is used across hypotheses because the network was conditioned on the same observed image. This approximation misses layout-dependent secondary contacts behind an occluder.
4. **Evaluate a conditional grasp.** For each forecast layout, ask whether the target can be localized, whether its estimated center lies in the action workspace, and whether the palm's straight-in approach is blocked. A look preserves a previously measured target center. For a hidden target or after a push, multiply the model's target visibility estimate by a coarse geometric test: at least one of five target points must project into the candidate camera and have a clear sight line past the other cuboid. The branch with no localization receives zero extraction credit. No second RGB image, depth map or DINO embedding is synthesized.
5. **Execute and replan.** Select the highest-ranked feasible plan, execute its first command in MuJoCo, read the new wrist RGB-D and solve again. Static camera moves retain geometric memory; executed pushes and grasp attempts invalidate the old surface measurements. A failed grasp at nearly the same center is suppressed until the estimate changes or a push occurs. With one action left, only a feasible immediate grasp is considered. The episode stops if there is no candidate.

### Where the terminal grasp value comes from

The model's neural grasp-success head was trained on current **observed** features. Its one-step forecast does not supply what that head would need as input at an imagined second step. We use the **same geometry-based terminal value for immediate and imagined grasps** so the two scores are comparable.

We fit a two-entry table using only the milestone 4 **training split**. Keep aimed grasps with commands within 15 mm of the true pre-action target center. Use training labels to classify whether the non-goal object sits in front of the target and inside its lateral approach corridor. The half-width of this corridor includes the 80 mm palm half-width, the non-goal half-width and a 2 mm margin. With add-one smoothing, the estimated conditional success values are

| Approach for an aimed grasp | Training extractions / attempts | Smoothed terminal value |
| --- | ---: | ---: |
| Clear | 239 / 310 | 240 / 312 = 0.7692 |
| Blocked | 5 / 170 | 6 / 172 = 0.0349 |

At decision time the controller applies this test to **estimated or hypothetical centers**, using nominal sizes. These values describe the scripted training grasps; policy-generated grasps can have different success rates.

### The score

For a preparatory action $a$, let $p_k$ be the availability weight for an in-bounds grasp in hypothetical layout $k$, and $V_k$ its clear/blocked terminal value. With $K$ equally weighted hypotheses,

$$
J(a)=\frac{1}{K}\sum_{k=1}^K p_k V_k
      -c(a)-0.04\frac{1}{K}\sum_{k=1}^K p_k
      -\lambda\lVert\widehat{\Delta x}_{\rm non\!-\!goal}(a)\rVert_2 .
$$

The implementation sets $c(\mathrm{look})=0.04$, $c(\mathrm{push})=0.09$, and $\lambda=1$ per meter. The contingent grasp costs 0.04 only on branches where it can be attempted. The direct-grasp score is mean terminal value minus 0.04. The forecast disturbance penalty covers the preparatory action. Evaluation separately sums measured non-goal displacement magnitudes across **all** executed actions. These costs are design choices in reward units. The visibility gate and terminal table give a planning score, not a calibrated probability of completing the episode.

## Work through two actual decisions

**Visible cube, blocked arm path.** At the front station on fixture seed 0 the fitted orange center was approximately (64, 77, 26) mm. The blue box was in the grasp corridor.

| Plan | Forecast used before execution | Utility |
| --- | --- | ---: |
| Grasp now | Blocked terminal value; one grasp cost | −0.005 |
| Look left → grasp | Known target stays localized; the blocker stays in the path | −0.045 |
| Push left 12 cm → grasp | Predicted motion still leaves the approach blocked | −0.164 |
| Push left 18 cm → grasp | Predicted blue ΔXYZ ≈ (−127, +5, −2) mm clears the corridor | **+0.465** |

For the 18 cm push the target's visibility weight was 0.9353. The terminal extraction credit was $0.9353\times0.7692=0.7195$. Subtract the first action and expected grasp costs (0.1274) and 0.1274 for predicted blue-box motion. The robot executed the push. The model had also forecast **+14 mm of lateral cube movement**. The next grasp instead used the newly measured center (61, 77, 26) mm and succeeded. This is the benefit of replanning even after the first action was chosen correctly.

**Hidden cube.** The front view supplied no target fit, so a direct grasp had no command. The planner considered 96 plausible shelves. Looking left had learned visibility 0.9564; the geometric and workspace checks reduced the mean ability-to-aim weight to 0.8668. Many hypotheses still had a blocked grasp path, so the extraction credit was only 0.0668. Looking left scored −0.008, looking right −0.029, and the best push −0.094. The controller must choose among feasible commands when any exist. The real left view resolved the ambiguity, yielding a grasp near (270, 163, 26) mm and a successful extraction. A visibility probability supplied no XYZ coordinates by itself.

## Run and inspect

From the project root with the milestone 5 CPU environment, frozen encoder and checkpoint installed:

```sh
python -m shelf_push.run_mpc
python -m shelf_push.draw_mpc
python -m unittest discover -s tests -v
```

The runner uses four seeds in each of the three milestone 3 fixtures and the separate validation/test layout IDs from the milestone 4 archives. It asks for **both** objects, resets the same physical scene for each policy, and gives each run six real actions. It compares MPC, the same planner with predicted push translations set to zero, and the existing geometric controller. Illegal or unavailable commands end the trial. The evaluator can read object positions to measure disturbance; the planning call accepts only an observation.

To inspect a single decision in Python, print the candidates before calling the simulator. Start each subsequent episode with `policy.reset()`.

```python
from shelf_push.mpc import MPC, fit_grasp_table
from shelf_push.retrieval import RetrievalTask
from shelf_push.visual_state import VisualEncoder
from shelf_push.visual_world import WorldModel

policy = MPC(WorldModel.load("results/visual_v1/world.pt"),
             VisualEncoder("data/dinov2-small.onnx"),
             fit_grasp_table("datasets/retrieval-v1/train.npz"))
task = RetrievalTask()
obs = task.reset("blocked", seed=0, goal="target_cube")
while not task.done:
    action = policy.decide(obs)
    if action is None:
        break
    for plan in policy.trace:
        print(plan["first"], plan["command"], round(plan["score"], 3))
    obs, reward, done, info = task.step(action)
    policy.record_execution(action, info)
    print(action, info["status"])
```

[Planner and terminal-value fit](shelf_push/mpc.py) · [Evaluation loop](shelf_push/run_mpc.py) · [Metrics](results/mpc_v1/metrics.json) · [Every candidate score and executed action](results/mpc_v1/trials.json)
