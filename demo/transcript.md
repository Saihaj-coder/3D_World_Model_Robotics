# Shelf retrieval with a 3D world model

[Download the narrated film (MP4, 1:08)](https://raw.githubusercontent.com/Saihaj-coder/3D_World_Model_Robotics/main/demo/shelf-retrieval.mp4) · [English captions (WebVTT)](captions.vtt)

| Time | On screen |
| --- | --- |
| 0:00 | Two runs of shelf 76 from a fixed observer camera. Each panel names the requested object. |
| 0:08 | The grippers move on the same simulation clock. The blue request ends after one grasp. The orange request ends after a leftward push and a grasp. |
| 0:20 | The policy’s initial wrist RGB, a color map of its depth measurements, and the two object nodes used for prediction. |
| 0:34 | For the cube request, the best push-first plan scores +0.550, direct grasp −0.005 and the best look-first plan −0.045. Higher scores rank first. |
| 0:42 | First-action counts for the 64 paired shelves. |
| 0:53 | Successful extractions under three planning objectives and median travel of the unrequested object. |

## Narration

**0:00** Here are two runs on the exact same simulated shelf. The gripper starts in the same place. All we change is the requested object.

**0:08** Watch the left run. Ask for the blue box, and the gripper takes it straight out. Ask for the orange cube, on the right, and it first pushes the box aside to make room.

**0:20** How does it decide? A wrist camera supplies color and depth. Frozen visual features describe each object, and depth places its visible surfaces in three dimensions. A graph network predicts how a proposed action changes object positions and visibility.

**0:34** The planner uses that forecast to check whether the fingers could reach the target. It executes one action, takes a fresh observation, and plans again.

**0:42** Across 64 new shelves, changing the target changed the first action type on 51. The blue box always prompted a grasp. For the cube, the most common opening was a look.

**0:53** The retrieval planner succeeded on 102 of 128 requests. Each information-seeking planner succeeded on 76. There was a cost to reaching behind the box. On cube requests, the other object moved a median of about 12 centimeters.

The animation replays logged MuJoCo commands. Action outcomes and endpoint displacement were checked against the trial records. The figures use the saved planning scores and paired evaluation measurements. Narration was synthesized with Sound. [Run the shelf replay](../README.md#reproduce-the-demo-shelf-on-cpu) · [See the trial data](../results/goal_swap_v1/trials.jsonl)
