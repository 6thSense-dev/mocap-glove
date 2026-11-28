from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import cv2
import numpy as np

from glove_pose_depth_guidance import PoseDepthDetector
from glove_pose_profiles import HardwareProfile, REFERENCE_NAME
from iphone_depth import DepthFrame


class PoseDepthDetectorTests(unittest.TestCase):
    def setUp(self):
        self.directory = TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.folder = Path(self.directory.name)
        self.gray = np.full((240, 320), 150, dtype=np.uint8)
        self.points = {'0': (216, 62), '2': (117, 148), '5': (220, 184)}
        rng = np.random.default_rng(58)
        for x, y in self.points.values():
            self.gray[y - 15:y + 15, x - 15:x + 15] = rng.integers(30, 230, (30, 30), dtype=np.uint8)
        self.detector = self.make_detector()
        self.depth = np.full((60, 80), .3, dtype=np.float32)

    def make_detector(self):
        path = self.folder / REFERENCE_NAME
        cv2.imwrite(str(path), self.gray)
        self.gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        points = {key: [x / 319, y / 239] for key, (x, y) in self.points.items()}
        return PoseDepthDetector(HardwareProfile(self.folder, {'points': points, 'ports': [2, 5]}))

    def inspect(self):
        frame = DepthFrame(cv2.cvtColor(self.gray, cv2.COLOR_GRAY2RGB),
                           np.full(self.gray.shape, .3, dtype=np.float32), np.eye(3), native_depth_m=self.depth)
        return self.detector.inspect(frame)

    def hole(self, key, radius=3):
        x, y = (value // 4 for value in self.points[key])
        self.depth[y - radius:y + radius + 1, x - radius:x + radius + 1] = np.nan

    def test_visible_receiver_hole_still_warns_with_another_receiver_occluded(self):
        x, y = self.points['2']
        self.gray[y - 22:y + 22, x - 22:x + 22] = 150
        self.hole('5')
        hint = self.inspect()
        self.assertEqual(hint['kind'], 'lower')
        self.assertIn('pinky receiver', hint['message'])
        self.assertIn('Lower the glove', hint['message'])

    def test_prompt_clears_with_valid_depth_or_only_one_missing_cell(self):
        self.assertIsNone(self.inspect())
        self.hole('0', radius=0)
        self.assertIsNone(self.inspect())
        self.hole('0')
        self.assertEqual(self.inspect()['kind'], 'lower')
        self.depth.fill(.3)
        self.assertIsNone(self.inspect())

    def test_absent_glove_or_depth_stream_is_not_a_local_hole(self):
        self.depth.fill(np.nan)
        self.assertIsNone(self.inspect())
        self.depth.fill(.3)
        self.hole('5')
        self.gray.fill(150)
        self.assertIsNone(self.inspect())

    def test_verified_target_near_edge_requests_reframing(self):
        x, y = self.points['0']
        part = self.gray[y - 12:y + 12, x - 12:x + 12].copy()
        self.gray[y - 15:y + 15, x - 15:x + 15] = 150
        self.gray[1:25, x - 12:x + 12] = part
        self.points['0'] = (x, 13)
        self.detector = self.make_detector()
        self.depth[:8, 50:57] = np.nan
        hint = self.inspect()
        self.assertEqual(hint['kind'], 'reframe')
        self.assertIn('transmitter', hint['message'])


if __name__ == '__main__':
    unittest.main()
