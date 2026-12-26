"""Regression checks for calibration, occlusion, and surface-to-center fitting."""

import unittest

import numpy as np

from shelf_push.localize import backproject, fit_center, object_views


class LocalizationTests(unittest.TestCase):
    def test_backprojection_uses_axial_depth_and_camera_to_world(self):
        K = np.array([[2., 0., 1.], [0., 4., 1.], [0., 0., 1.]])
        pose = np.array([[0., -1., 0., 1.], [1., 0., 0., 2.],
                         [0., 0., 1., 3.], [0., 0., 0., 1.]])
        depth = np.zeros((3, 3), np.uint16)
        depth[0, 2] = 2000
        cloud = backproject(np.ones_like(depth, dtype=bool), depth, K, pose)
        np.testing.assert_allclose(cloud, [[1.5, 3., 5.]])

    def test_hidden_object_is_unknown(self):
        rgb = np.zeros((2, 8, 8, 3), dtype=np.uint8)
        depth = np.full(rgb.shape[:-1], 500, dtype=np.uint16)
        rgb[0, 0, 0] = (240, 115, 46)
        depth[0, 0, 0] = 0  # Colored pixel with invalid depth.
        views = object_views(rgb, depth, np.eye(3), np.stack((np.eye(4), np.eye(4))), "target_cube")
        result = fit_center(views, np.array([.02, .02, .02]))
        self.assertEqual(result.pixels, 0)
        self.assertTrue(np.isnan(result.fitted_center).all())

    def test_fitted_center_lies_behind_visible_face(self):
        # One square face, seen head-on. Depth outside its silhouette is farther away.
        rgb = np.zeros((1, 51, 51, 3), dtype=np.uint8)
        depth = np.full((1, 51, 51), 900, dtype=np.uint16)
        rgb[:, 16:35, 16:35] = (240, 115, 46)
        depth[:, 16:35, 16:35] = 500
        K = np.array([[100., 0., 25.], [0., 100., 25.], [0., 0., 1.]])
        views = object_views(rgb, depth, K, np.eye(4)[None], "target_cube")
        result = fit_center(views, np.array([.0475, .0475, .025]))
        np.testing.assert_allclose(result.fitted_center, [0., 0., .525], atol=.002)
        self.assertAlmostEqual(result.bounds_center[2], .5)


if __name__ == "__main__":
    unittest.main()
