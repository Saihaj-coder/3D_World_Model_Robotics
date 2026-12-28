import unittest
from pathlib import Path

import numpy as np

from shelf_push.mpc import MPC, fit_grasp_table
from shelf_push.retrieval import Grasp, Look, Push, RetrievalTask


class Forecast:
    """Controlled motion prediction for comparing plans on the same real observation."""
    def __init__(self, moves=True):
        self.moves = moves
        self.calls = 0

    def forecast(self, encoder, obs, action):
        self.calls += 1
        delta = np.zeros((2, 3))
        if self.moves and isinstance(action, Push) and action.end[0] < action.start[0]:
            delta[0, 0] = -.20
        return {"delta_xyz_m": delta, "visible_probability": np.array([.97, .97])}


class PlanningTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.table = fit_grasp_table(Path("datasets/retrieval-v1/train.npz"))

    def test_action_dependent_model_changes_plan_without_stepping(self):
        task = RetrievalTask()
        obs = task.reset("blocked")
        positions = task.data.qpos.copy()
        time = task.data.time
        moved = MPC(Forecast(), None, self.table)
        self.assertIsInstance(moved.decide(obs), Push)
        stationary = MPC(Forecast(moves=False), None, self.table)
        self.assertIsInstance(stationary.decide(obs), Grasp)
        np.testing.assert_array_equal(task.data.qpos, positions)
        self.assertEqual(task.data.time, time)
        self.assertEqual(task.remaining, task.budget)

    def test_hidden_goal_has_no_executable_grasp_and_horizon_shrinks(self):
        policy = MPC(Forecast(), None, self.table)
        task = RetrievalTask(1)
        self.assertIsNone(policy.decide(task.reset("peek")))
        policy.reset()
        action = policy.decide(task.reset("blocked"))
        self.assertIsInstance(action, Grasp)
        self.assertEqual(policy.model.calls, 0)
        policy.reset()
        obs = RetrievalTask(2).reset("peek")
        policy.decide(obs)
        self.assertTrue(all(not c["known_goal"] and c["samples"] > 1 for c in policy.trace))
        self.assertNotIn("grasp", {c["first"] for c in policy.trace})
        self.assertIn("push", {c["first"] for c in policy.trace})
        self.assertIn("look", {c["first"] for c in policy.trace})

    def test_look_accumulates_views_and_execution_invalidates_them(self):
        task = RetrievalTask()
        policy = MPC(Forecast(), None, self.table)
        obs = task.reset("peek")
        policy.decide(obs)
        action = Look("left")
        obs, _, _, info = task.step(action)
        policy.record_execution(action, info)
        policy.decide(obs)
        self.assertEqual(set(policy.views), {"front", "left"})
        self.assertTrue(all(c["known_goal"] for c in policy.trace))
        grasp = Grasp((.2, -.2, .03))
        _, _, _, info = task.step(grasp)
        policy.record_execution(grasp, info)
        self.assertFalse(policy.views)
        self.assertEqual(len(policy.failed_grasps), 1)
