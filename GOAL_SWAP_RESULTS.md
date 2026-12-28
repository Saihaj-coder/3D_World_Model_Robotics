# When the same shelf calls for a different first move

Changing the reference from the blue box to the orange cube changed the retrieval planner's first **action type on 51 of 64 fresh shelves** (79.7%, layout-paired 95% interval 73.4–85.9%). On the other 13 shelves it grasped in both runs and changed the grasp command to aim at the requested object. **All 64 pairs therefore changed the physical command.**

![First-action pair counts, paired differences in non-goal movement and success under different movement limits](results/goal_swap_v1/paired_outcomes.png)

The simulator ran 830 episodes, including controls. Every episode on a given layout had the same initial RGB-D, physical reset digest and six-action budget. The weights and cost coefficients came from milestone 6. We asked for both objects on each of 16 layouts from each of four families. The generator places the blue box in front of the orange cube, so object identity, size and front/back role covary. Swapping the reference isolates the **effect of requesting the other object in that scene**. Reversing which object stands in front would be a separate experiment. [Protocol and reproduction commands](GOAL_SWAP_PROTOCOL.md)

## When did the decision switch?

The box query always opened with a grasp. The table groups orange-cube queries by the front camera's cube-pixel count and, when visible, the simulator geometry's straight-in grasp corridor. Ground truth was used to label these groups after the decisions.

| Initial cube condition | Shelves | Look first | Push first | Grasp first |
| --- | ---: | ---: | ---: | ---: |
| Fewer than 12 cube pixels | 36 | 36 | 0 | 0 |
| At least 12 pixels, approach blocked | 14 | 1 | 11 | 2 |
| At least 12 pixels, approach clear | 14 | 3 | 0 | 11 |
| All layouts | 64 | 40 | 11 | 13 |

The planner changed primitive on all 16 aligned shelves, all 16 contact shelves, 14/16 offset shelves and 5/16 separated shelves. A family name describes how the centers were sampled. A separated pair can still present a blocked approach because the palm must fit past the front object. [One row per shelf, including both exact commands and outcomes](results/goal_swap_v1/pairs.csv)

![Three real shelf observations, both requested-object runs, and the result of forcing the opposite opening](results/goal_swap_v1/paired_examples.png)

## What difference did the opening make?

**Natural goal swap.** The controller extracted the box on 58/64 shelves and the cube on 44/64. Both queries succeeded on 42 shelves, only the box on 16, only the cube on two, and neither on four. Median motion of the non-goal object was **0.008 mm** when requesting the box (cube motion), versus **123.6 mm** when requesting the cube (box motion). Those medians include failed trials.

**Hold the request fixed and intervene on the first move.** Reset the shelf, execute the opposite query's complete command once, and then let ordinary MPC continue for the actual request. The large loss in success includes the effect of aiming a grasp at the wrong item. A stricter control transfers just the primitive and uses the recipient planner's best legal parameters for that type.

| Controlled comparison | Ordinary MPC | Forced opening | Difference in success, paired 95% interval |
| --- | ---: | ---: | --- |
| Exact opposite command, all requests | 102/128 | 62/128 | +31.3 percentage points [23.4, 39.1] |
| Exact opposite command, different-primitive shelves | 78/102 | 55/102 | +22.5 points [14.1, 30.8] |
| Exact opposite command, both first actions grasp | 24/26 | 7/26 | +65.4 points [45.8, 85.0] |
| Opposite primitive with recipient-specific parameters, eligible cases | 53/62 | 49/62 | +6.5 points [−1.6, 14.8] |

Forcing the exact command caused 45 wrong-object extractions, compared with zero for ordinary MPC. Its median collateral motion was 110.1 mm versus 0.008 mm for ordinary MPC across all 128 requests. On the stricter 62-case comparison, ordinary MPC moved the other object **13.1 mm less on average** (interval −31.2 to +6.6 mm for ordinary minus forced). Correct extraction within the 115 mm movement limit was **47/62 versus 37/62** (+16.1 points, interval +3.6 to +27.9). The eligible set comprises 51 box requests and 11 cube requests. In 40 additional switched cube requests, the recipient planner's first menu offered no grasp to transfer. These conditional estimates apply to the eligible cases. The success-only result leaves uncertainty about the advantage of primitive choice by itself.

**Read shelf 76 as a concrete intervention.** Asking for the box produced a direct extraction with less than 0.01 mm of cube motion. Asking for the cube produced a leftward push followed by a successful grasp, moving the box **112.1 mm**. For the cube request, forcing the actual box-directed grasp extracted the wrong item and moved the box **374.0 mm**. Forcing a *cube-directed* grasp first hit the obstruction, but the planner recovered with a push and another grasp, moving the box **114.7 mm**. Here the choice of primitive saved one attempt; aiming at the wrong object ended the episode.

![Shelf 76 replay with both real queries on the same simulation clock. Blue-box retrieval finishes first. The right-hand run clears the blue box and then extracts the cube.](results/goal_swap_v1/same_shelf.gif)

The two panels replay the logged commands with a fixed observer camera. The controller used its wrist camera during the experiment. Each motion counter updates at action completion to match the reported disturbance metric.

## Objective comparison and a failure that changes the mean

The three MPC policies score the same candidate actions, visibility and motion forecasts at any shared state and goal. They differ in the benefit being optimized. The information objectives reward reduction in location uncertainty. Retrieval rewards a localizable object **and** clearance for a grasp. The geometric and privileged-state rows are separate diagnostic controllers.

| Controller | Changed primitive / 64 | Retrieved / 128 | Retrieved with ≤115 mm collateral motion | Mean collateral motion |
| --- | ---: | ---: | ---: | ---: |
| Retrieval MPC | 51 | 102 | 74 | 251.9 mm |
| Target-location information MPC | 40 | 76 | 65 | 52.6 mm |
| Whole-scene location information MPC | 4 | 76 | 66 | 48.5 mm |
| Geometric controller | 51 | 81 | 45 | 56.0 mm |
| True-state geometric diagnostic | 50 | 108 | 63 | 62.7 mm |

Retrieval MPC gained 26 extractions over either information objective. All three retrieved the box 58 times. Their difference was on the cube: **44 extractions versus 18** for each information objective. Whole-scene information produced the identical physical opening for both queries on 36 shelves. Each goal-specific menu still gives the planner different legal grasps and pushes. This is a comparison of scoring objectives within that controller design.

**Tail failure.** On layout 118, requesting the cube led to two looks and three pushes. The third push sent the box over the shelf edge. A physics replay verified that its center went from approximately 43 mm above shelf level to **22.52 m below it** as the simulated object kept falling. Its total action-boundary travel was **22.87 m**. This run is included in all primary results. Omitting that entire layout as a sensitivity check changes retrieval MPC's mean disturbance from 251.9 to 74.4 mm. Across all requests, ordinary MPC's *mean* disturbance exceeded the exact-command control by 88.0 mm (interval −106.1 to +451.9), despite its lower median. The planner's expected disturbance cost did not reliably prevent edge ejection.

These intervals use 10,000 family-stratified paired bootstrap samples, resampling whole shelves. Collateral motion sums center displacement between successive action endpoints. Wrist travel and planning latency are available in the logs; the latter depends on machine load. [Verified metrics and intervals](results/goal_swap_v1/metrics.json) · [Full episode and opening-score logs](results/goal_swap_v1/trials.jsonl)
