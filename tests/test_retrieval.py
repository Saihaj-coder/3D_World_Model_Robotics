"""Exercise camera, physics, scoring, and the observation-only controller together."""

import unittest

import numpy as np

from shelf_push.localize import mask_for
from shelf_push.retrieval import Grasp, Look, Push, RetrievalTask
from shelf_push.run_retrieval import GeometricPolicy, episode


class RetrievalTests(unittest.TestCase):
    def test_peek_moves_the_camera_and_reveals_target(self):
        task = RetrievalTask(2)
        front = task.reset("peek", 3)
        self.assertEqual(0, mask_for(front.rgb, "target_cube").sum())
        positions = task.data.body("target").xpos.copy()
        side, reward, done, info = task.step(Look("left"))
        self.assertFalse(done)
        self.assertEqual(0, reward)
        self.assertEqual(1, side.remaining)
        self.assertGreater(info["elapsed_s"], 0)
        self.assertGreater(np.linalg.norm(side.wrist_xyz-front.wrist_xyz), .35)
        np.testing.assert_allclose(side.world_from_camera[:3, 3]-front.world_from_camera[:3, 3],
                                   side.wrist_xyz-front.wrist_xyz, atol=1e-8)
        np.testing.assert_allclose(task.data.body("target").xpos, positions, atol=.0002)
        self.assertGreaterEqual(mask_for(side.rgb, "target_cube").sum(), 12)

    def test_blocked_grasp_then_physical_clearance_and_retrieval(self):
        task = RetrievalTask()
        obs = task.reset("blocked", 0)
        premature = GeometricPolicy(grasp_only=True).decide(obs)
        self.assertIsInstance(premature, Grasp)
        obs, reward, _, info = task.step(premature)
        self.assertEqual((reward, info["status"]), (0, "approach_obstructed"))
        policy = GeometricPolicy()
        push = policy.decide(obs)
        self.assertIsInstance(push, Push)
        start = task.data.body("box").xpos.copy()
        obs, _, _, _ = task.step(push)
        self.assertGreater(abs(task.data.body("box").xpos[0]-start[0]), .09)
        obs, reward, done, info = task.step(policy.decide(obs))
        self.assertTrue(done)
        self.assertEqual((reward, info["status"]), (1, "retrieved"))
        self.assertLess(task.data.body("target").xpos[1], -.30)
        self.assertGreater(task.data.body("target").xpos[2], .08)
        self.assertEqual(obs.station, "extraction")

    def test_reference_swap_changes_action_on_identical_scene(self):
        task = RetrievalTask()
        orange = task.reset("peek", 1, goal="target_cube")
        blue = task.reset("peek", 1, goal="blocker")
        np.testing.assert_array_equal(orange.rgb, blue.rgb)
        np.testing.assert_array_equal(orange.depth_mm, blue.depth_mm)
        self.assertIsInstance(GeometricPolicy().decide(orange), Look)
        self.assertIsInstance(GeometricPolicy().decide(blue), Grasp)
        # Executing the orange-directed command with the blue goal scores a failure.
        task.reset("direct", goal="target_cube")
        command = GeometricPolicy().decide(task.observe())
        task.reset("direct", goal="blocker")
        _, reward, done, info = task.step(command)
        self.assertEqual((reward, done, info["status"]), (0, True, "wrong_object"))

    def test_empty_grasp_budget_and_invalid_actions(self):
        task = RetrievalTask(1)
        task.reset()
        for invalid in [Look("behind"), Push((0, 0, .025), (0, 0, .025)),
                        Grasp((.9, 0, .03)), Grasp((0, 0, .03), opening_m=.2)]:
            with self.assertRaises(ValueError):
                task.step(invalid)
        self.assertEqual(task.remaining, 1)
        _, reward, done, info = task.step(Grasp((.23, -.08, .03)))
        self.assertEqual((reward, done, info["status"]), (0, True, "empty_grasp"))
        with self.assertRaises(RuntimeError):
            task.step(Look("right"))
        run = episode(task, "direct", 1, "target_cube")
        self.assertTrue(run["success"])


if __name__ == "__main__":
    unittest.main()
