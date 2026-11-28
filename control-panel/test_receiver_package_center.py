from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import cv2
import numpy as np

from iphone_depth import DepthFrame
from receiver_package_center import ReceiverPackageCenters, _diagonal_center, _fit_face


class ReceiverPackageTests(unittest.TestCase):
    def test_face_fit_recovers_perspective_center_from_an_offset_hint(self):
        gray = np.full((200, 240), 159, dtype=np.uint8)
        corners = np.array([[70, 80], [129, 62], [155, 105], [89, 126]], dtype=np.int32)
        cv2.fillConvexPoly(gray, corners, 70)
        fit = _fit_face(gray, np.array([122., 99.]), 68., 51.)
        self.assertIsNotNone(fit)
        np.testing.assert_allclose(fit[0], _diagonal_center(corners), atol=2)

    def test_does_not_report_the_coarse_track_without_package_evidence(self):
        with TemporaryDirectory() as folder:
            centers = ReceiverPackageCenters(Path(folder))
            rgb = np.full((140, 180, 3), 65, dtype=np.uint8)
            depth = np.full((140, 180), .25, dtype=np.float32)
            intrinsics = np.array([[500., 0., 90.], [0., 500., 70.], [0., 0., 1.]])
            frame = DepthFrame(rgb, depth, intrinsics, received_at=1.0)
            initial = {'0': [80., 70.], '1': [100., 90., .999]}
            self.assertEqual(centers.locate(frame, initial), {'0': [80., 70.]})


if __name__ == '__main__':
    unittest.main()
