from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import cv2
import numpy as np

from coil_visual_model import DEFAULT_WIDTH_MM, VisualModel
from iphone_coil_geometry import LANDMARK_PREFIX
from iphone_depth import DepthFrame


class VisualModelTests(unittest.TestCase):
    focal = 1510

    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "references.npz"
        self.model = VisualModel(self.path)
        rng = np.random.default_rng(442)
        self.patterns = []
        for port in range(6):
            image = np.full((128, 128), 34, np.uint8)
            for _ in range(36):
                x, y = map(int, rng.integers(8, 120, 2))
                cv2.circle(image, (x, y), int(rng.integers(1, 7)), int(rng.integers(75, 250)), -1)
            cv2.rectangle(image, (5, 11), (123, 116), 170, 2)
            cv2.putText(image, str(port), (36, 88), cv2.FONT_HERSHEY_SIMPLEX, 2, 242, 4)
            self.patterns.append(image)

    def frame(self, width=600, height=480, distance=0.15):
        rgb = np.full((height, width, 3), 155, np.uint8)
        depth = np.full((height, width), distance, np.float32)
        intrinsics = np.array([[self.focal, 0, width / 2], [0, self.focal, height / 2], [0, 0, 1]], float)
        return DepthFrame(rgb, depth, intrinsics)

    def draw(self, frame, port, point, angle=0):
        x, y = point
        side = round(self.focal * DEFAULT_WIDTH_MM[port] / (frame.depth_m[y, x] * 1000))
        image = self.patterns[port]
        if angle:
            transform = cv2.getRotationMatrix2D((64, 64), angle, 1)
            image = cv2.warpAffine(image, transform, (128, 128), borderValue=155)
        image = cv2.resize(image, (side, side), interpolation=cv2.INTER_AREA)
        left, top = x - side // 2, y - side // 2
        frame.rgb[top:top + side, left:left + side] = image[:, :, None]

    def teach(self, port):
        reference = self.frame()
        self.draw(reference, port, (300, 240))
        return self.model.teach(port, reference)

    def test_close_ups_reappear_at_the_live_scale_and_persist(self):
        for port in range(6):
            self.assertEqual(self.teach(port)[str(port)], 1)
        self.model = VisualModel(self.path)
        self.assertEqual(self.model.counts(), {str(port): 1 for port in range(6)})
        expected = [(980, 835), (328, 605), (580, 610), (804, 465), (1070, 525), (1430, 630)]
        live = self.frame(1920, 1440, 0.23)
        landmarks = {}
        for port, (x, y) in enumerate(expected):
            self.draw(live, port, (x, y), 7 if port % 2 else 0)
            if port:
                prefix = LANDMARK_PREFIX[port]
                landmarks[prefix + "Tip"] = (x, y - 28, 0.94)
                landmarks[prefix + ("IP" if port == 1 else "DIP")] = (x, y + 28, 0.94)
        found = self.model.track(live, landmarks)
        self.assertEqual(set(found), set(range(6)))
        for port, match in found.items():
            x, y = expected[port]
            np.testing.assert_allclose([match.x * 1919, match.y * 1439], (x, y), atol=3)
            self.assertAlmostEqual(match.point_mm[2], 230, places=3)
        self.assertEqual(self.model.track(self.frame(1920, 1440, 0.23), landmarks), {})
        self.assertEqual(self.model.clear(3)["3"], 0)
        self.assertEqual(VisualModel(self.path).counts()["3"], 0)

    def test_matching_patch_does_not_replace_missing_depth_or_identity(self):
        self.teach(1)
        live = self.frame()
        self.draw(live, 1, (300, 240))
        self.assertEqual(self.model.track(live, {}), {})
        ambiguous = {"thumbTip": (300, 222, 0.95), "indexTip": (302, 222, 0.96)}
        self.assertNotIn(1, self.model.track(live, ambiguous))
        live.depth_m[218:263, 276:325] = np.nan
        self.assertEqual(self.model.track(live, {"thumbTip": (300, 211, 0.95)}), {})
        with self.assertRaisesRegex(ValueError, "lacks visible detail"):
            self.model.teach(2, self.frame())


if __name__ == "__main__":
    unittest.main()
