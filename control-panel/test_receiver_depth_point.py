from dataclasses import replace
from types import SimpleNamespace
import unittest

import numpy as np

from iphone_coil_geometry import depth_point, receiver_depth_point
from iphone_depth import DepthFrame


class ReceiverDepthPointTests(unittest.TestCase):
    def setUp(self):
        rgb = np.zeros((90, 90, 3), dtype=np.uint8)
        depth = np.full((90, 90), 0.24, dtype=np.float32)
        intrinsics = np.array([[120, 0, 45], [0, 120, 45], [0, 0, 1]], dtype=np.float64)
        self.frame = DepthFrame(rgb, depth, intrinsics)

    def test_recovers_a_central_hole_on_a_single_visible_board(self):
        depth = self.frame.depth_m.copy()
        depth[38:43, 48:53] = np.nan
        frame = replace(self.frame, depth_m=depth)
        self.assertIsNone(depth_point(frame, (50, 40, 1.)))
        np.testing.assert_allclose(receiver_depth_point(frame, (50, 40), 8), [10, -10, 240], atol=1e-3)

    def test_rejects_a_depth_jump_across_the_face(self):
        depth = self.frame.depth_m.copy()
        depth[:, 50:] += 0.025
        frame = replace(self.frame, depth_m=depth)
        self.assertIsNone(receiver_depth_point(frame, (50, 40), 8))

    def test_rejects_measurements_supported_on_only_one_side(self):
        depth = self.frame.depth_m.copy()
        depth[:, :50] = np.nan
        frame = replace(self.frame, depth_m=depth)
        self.assertIsNone(receiver_depth_point(frame, (50, 40), 8))

    def test_uses_native_depth_and_confidence_without_counting_upsampled_copies(self):
        native = np.full((30, 30), 0.24, dtype=np.float32)
        confidence = np.ones((30, 30), dtype=np.uint8)
        confidence[13, 16] = 0
        frame = SimpleNamespace(**(vars(self.frame) | {"native_depth_m": native, "native_confidence": confidence}))
        self.assertAlmostEqual(receiver_depth_point(frame, (49, 40), 8)[2], 240., places=3)
        confidence.fill(0)
        confidence[13, 16] = 1
        self.assertIsNone(receiver_depth_point(frame, (49, 40), 8))


if __name__ == "__main__":
    unittest.main()
