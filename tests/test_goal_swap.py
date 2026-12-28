import unittest

import numpy as np

from shelf_push.analyze_goal_swap import change
from shelf_push.goal_swap import episode, serialize, state_diagnostic
from shelf_push.localize import cuboid_half_sizes
from shelf_push.mpc import location_information
from shelf_push.retrieval import Grasp, Look, RetrievalTask


class GoalSwapTests(unittest.TestCase):
    def test_information_accounts_for_informative_misses_and_duplicate_particles(self):
        points = np.array([[0,0,0], [0,0,0], [1,0,0], [1,0,0]])
        self.assertAlmostEqual(location_information(points, np.full(4,.25)), .25)
        self.assertEqual(location_information(points, np.array([0,0,1,1])), 1.)
        self.assertEqual(location_information(points[:2], np.ones(2)), 0.)

    def test_distinguishes_reaiming_from_a_new_primitive(self):
        a, b = serialize(Grasp((.1,0,.03))), serialize(Grasp((-.1,0,.03)))
        self.assertEqual(change(a,b), "same primitive, different parameters")
        self.assertEqual(change(a,serialize(Look("left"))), "different primitive")
        self.assertEqual(change(a,a), "identical command")

    def test_forcing_other_querys_grasp_keeps_the_real_goal_and_scores_motion(self):
        from shelf_push.retrieval import LAYOUTS
        task = RetrievalTask()
        sizes = cuboid_half_sizes()
        xy = LAYOUTS["direct"]
        task.reset(seed=0, goal="blocker", layout_xy=xy)
        donor = state_diagnostic(task, sizes, "blocker")
        args = (task, 0, "direct", xy, sizes)
        native = episode(*args, "target_cube", None, "full_state", None)
        forced = episode(*args, "target_cube", None, "full_state", native["initial_digest"], serialize(donor))
        self.assertTrue(native["success"])
        self.assertEqual(forced["status"], "wrong_object")
        self.assertGreater(forced["other_mm"], 100)
        self.assertEqual(forced["other_mm"], forced["travel_mm"][0])
        self.assertEqual(forced["reference_digest"], native["reference_digest"])
