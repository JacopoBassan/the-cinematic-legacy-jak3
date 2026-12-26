"""Synthetic attachment and expression fixtures for the standard Jak 3 models."""
import unittest

import numpy as np

from retarget_glb import fit_goggle_band
from stages.daxter_expression_fit import compress_closed_caps


class ArmedFitTests(unittest.TestCase):
    def test_only_the_rear_band_follows_the_nape(self):
        names = ['neckA', 'neckB']
        points = np.zeros((30, 3))
        points[:, 1] = 2.5
        points[:, 2] = -.12
        points[:14, 1] = 2.43
        points[27, 0] = .3
        points[28, 1] = 1.8
        points[29, 2] = .1
        joints = np.tile([1, 0, 0, 0], (len(points), 1))
        weights = np.tile([.7, .3, 0., 0.], (len(points), 1))
        original = weights.copy()
        fit_goggle_band(points, joints, weights, names)
        np.testing.assert_array_equal(weights[27:], original[27:])
        np.testing.assert_array_equal(weights[14:27, 0], 1)
        self.assertTrue(np.all((weights[:14, 1] > 0) & (weights[:14, 1] < .2)))
        np.testing.assert_allclose(weights.sum(axis=1), 1)
        with self.assertRaises(ValueError):
            fit_goggle_band(points[1:], joints[1:], weights[1:], names)

    def test_cap_follows_the_local_rim_without_moving_the_pupil(self):
        # Two separated artificial disks with the same edge counts as the
        # supported topology, opposite lid travel, and a welded seam.
        def disk(n, sign):
            angles = np.arange(n) * (2 * np.pi / n)
            center = np.array([.12 * sign, 1.15, .12])
            edge = center + .06 * np.column_stack(
                (np.cos(angles), np.sin(angles), np.zeros(n)))
            faces = np.array([[n, i, (i+1) % n] for i in range(n)])
            faces[-1, 2] = n+1
            return np.vstack([edge, center, edge[:1]]), faces

        def primitive(points, indices):
            return dict(attributes=dict(POSITION=points), indices=indices.ravel())

        left, a = disk(22, -1)
        right, b = disk(22, 1)
        primitives = {6: primitive(np.vstack([left, right]), np.vstack([a, b+len(left)]))}
        for i, sign in [(13, -1), (14, 1)]:
            primitives[i] = primitive(*disk(24, sign))
        shapes = {i: (np.zeros((9, len(p['attributes']['POSITION']), 3)), None)
                  for i, p in primitives.items()}
        shapes[6][0][6, :len(left), 2] = .001
        shapes[6][0][6, len(left):, 2] = -.002
        # A descending fold over a stationary lower edge must still close
        # when the cap is seated. Its neutral position remains unchanged.
        upper = 5
        peak = 9280/8192
        shapes[6][0][6, upper, 1] = (1.102 - left[upper, 1]) / peak
        original = primitives[6]['attributes']['POSITION'].copy()
        for i in (13, 14):
            shapes[i][0][6, :, 2] = -.03
        compress_closed_caps(primitives, lambda x: x, shapes, 6, peak, .26)
        np.testing.assert_array_equal(primitives[6]['attributes']['POSITION'], original)
        self.assertLess(original[upper, 1] + peak*shapes[6][0][6, upper, 1], 1.094)
        self.assertEqual(shapes[6][0][6, 16, 1], 0)
        for i, motion in [(13, .001), (14, -.002)]:
            cap = shapes[i][0]
            np.testing.assert_allclose(cap[6, :24, 2], motion)
            np.testing.assert_allclose(cap[6, 0], cap[6, -1])
            self.assertAlmostEqual(cap[6, 24, 2], -.03)
            np.testing.assert_array_equal(np.delete(cap, 6, axis=0), 0)


if __name__ == '__main__':
    unittest.main()
