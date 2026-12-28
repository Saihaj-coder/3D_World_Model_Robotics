# Paired shelf retrieval experiment

## Population and fixed settings

Evaluate scene-generator seeds 64 through 127 inclusive, 16 per contact/separated/aligned/offset family. None belong to the 0–63 collection used for world-model training, validation or testing. Keep both object identities and their usual roles in the scene generator. This experiment tests new arrangements of these two known simulated shapes. The box starts in front of the cube. It does not estimate an intrinsic difference between object colors or generalize to role-reversed shelves.

On each shelf, request the blue box and then the orange cube. Keep physics, initial object poses, robot, camera, world-model weights, geometric priors, planning costs and six-action budget fixed. Verify a common reset digest across both goals and every intervention, covering initial RGB-D, calibration, wrist/jaw state, MuJoCo positions, velocities, controls and solver warm start. Verify distinct reference crops. Each episode starts with empty planner memory. Endpoint measurements and simulator labels are available to the evaluator. Only the separately labeled full-state diagnostic gets privileged geometry.

## Primary measurements

- Count how many paired first **primitive types** (look/push/grasp/stop) differ. Within same-type pairs, compare the entire station, grasp pose/opening or push segment to distinguish identical commands from re-aiming. Report all pairs, per-family counts and both goals' outcomes.
- For each run, measure correct extraction within budget, actions used, wrong-object extractions, and cumulative non-goal motion. For the last measure, sum the Euclidean center displacement between successive action boundaries in millimeters, including deliberate pushes and wrong-object extractions. This misses travel reversed within a primitive. Save the same measurement separately for both objects and the start-to-final displacement. Compare both successes and failures.
- Report success under a 115 mm disturbance limit as a secondary endpoint. This rounds the milestone 6 validation MPC's 75th percentile (113.96 mm) to the nearest 5 mm. Also show a curve of joint success versus disturbance limit.

## Interventions

1. **Change the query only.** Run the frozen milestone 6 retrieval objective to completion for each goal. Describe associations with visibility, family and first-action type.
2. **Change the first command only.** Hold the real goal fixed, reset, execute the exact first command from the opposite query, then replan for the real goal if still active. Include identical openings. A wrong-object extraction ends the episode under the existing task rules. Thus this intervention measures the combined importance of choosing the primitive and aiming it at the correct object.
3. **Transfer only the primitive.** When the two native primitives differ and the recipient planner has a feasible candidate of the donor type, force its highest-scored **recipient-goal** command of that type. Continue with ordinary MPC. Report the eligible denominator and exclusions, especially hidden targets lacking a grasp command. This conditional comparison addresses strategy independently of blindly grasping the donor's object.
4. **Change the objective.** Compare the retrieval objective with target-location information gain and mean scene-location information gain. Use identical model, observations, per-state candidate menu, hypotheses, planning horizon, costs and number of forecasts for all three. Each candidate gets all three benefit calculations; only the benefit used for ranking changes. Menus are identical across objectives at a fixed state and goal. The goal still determines which grasps or pushes are available.

For an object's particle locations, a successful detection exactly identifies its discrete location; a miss reweights the prior by the per-particle miss probability. An instrumented preparatory action scores normalized gain (prior entropy minus expected posterior entropy, divided by prior entropy), using the frozen model's visibility estimate and the existing sight-line gate. A known object or a terminal grasp has zero information gain. The scene objective averages both objects' fractional gains. All three optimizations use the milestone 6 action/disturbance penalties and attempt feasible actions even when every score is negative. Information objectives are specific approximations for this two-object task.

Also run the milestone 3 geometric policy and a diagnostic that uses true centers and sizes to grasp or clear the approach. The latter is a heuristic with privileged state, not an optimality bound. Summarize differences by resampling complete paired layouts within families, retaining both goals and interventions. Use a fixed seed and 10,000 paired bootstrap resamples for 95% percentile intervals. Observational differences between goal requests alone do not identify the effect of their first move; the forced-first replays do.

## Reproduce the experiment

Use the milestone 5 environment and pretrained encoder in `data/dinov2-small.onnx`. The checked-in predictor weights and training grasp table inputs are sufficient. From the repository root run these commands to reproduce the study in an independent directory.

```sh
python -m shelf_push.goal_swap --start 64 --count 64 --workers 3 --output data/goal-swap-reproduction
python -m shelf_push.analyze_goal_swap --directory data/goal-swap-reproduction
python -m shelf_push.draw_goal_swap --directory data/goal-swap-reproduction
```

The runner records one JSON line per episode. `first_menu` contains the candidate commands, their three benefit terms and the selected objective's score. `first` records the executed opening or a stop. For a forced-command run this can differ from the winner of its native menu. `steps[].motion_mm` always uses blue-box then orange-cube order, regardless of which object was requested. Planning time is wall-clock time on the evaluation machine and varies with concurrency. Camera travel is the distance between observation poses accumulated over actions. It excludes intermediate wrist motion within a primitive.

The analysis checks the exact root candidate menus and predicted benefits across objectives, the common initial state within a layout, the eligibility and identity of forced commands, the physical reward, and the sum of per-action motion measurements. The layout-level CSV gives both retrieval requests on a single line. [Runner](shelf_push/goal_swap.py) · [Analysis](shelf_push/analyze_goal_swap.py) · [Figure generator](shelf_push/draw_goal_swap.py)
