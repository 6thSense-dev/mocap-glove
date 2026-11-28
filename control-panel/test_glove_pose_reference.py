import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import cv2
import numpy as np

from glove_pose_profiles import PROFILE_NAME
from glove_pose_reference import MarkedGloveReference, load_hardware_profile


class MarkedGloveReferenceTests(unittest.TestCase):
    def setUp(self):
        self.size = np.array([640, 480])
        self.points = np.array([[403., 342.], [155., 321.], [134., 229.],
                                [186., 149.], [261., 92.], [347., 105.]])
        self.scene = np.full(tuple(self.size[::-1]), 185, dtype=np.uint8)
        rng = np.random.default_rng(3)
        for x, y in self.points.astype(int):
            region = rng.integers(20, 205, (25, 29), dtype=np.uint8)
            self.scene[y-25:y+25, x-29:x+29] = cv2.resize(region, (58, 50), interpolation=cv2.INTER_LINEAR)
        self.reference = MarkedGloveReference(self.scene, self.points / (self.size - 1))

    def moved(self, angle, scale, shift):
        matrix = cv2.getRotationMatrix2D(tuple(self.size / 2), angle, scale)
        matrix[:, 2] += shift
        image = cv2.warpAffine(self.scene, matrix, tuple(self.size), borderValue=185)
        expected = cv2.transform(self.points[None], matrix)[0]
        return cv2.cvtColor(image, cv2.COLOR_GRAY2RGB), expected

    def test_relocates_marks_after_camera_reposition(self):
        image, expected = self.moved(12., .83, [49., 27.])
        found = self.reference.locate(image)
        self.assertIsNotNone(found)
        np.testing.assert_allclose(found, expected, atol=1.2)

    def test_rejects_missing_part_and_refines_visible_track(self):
        image, expected = self.moved(0., 1., [4., -3.])
        x, y = expected[3].astype(int)
        image[y-30:y+30, x-35:x+35] = 185
        self.assertIsNone(self.reference.locate(image))
        coarse = {str(index): [point[0] + 2, point[1] - 2, .95] for index, point in enumerate(expected)}
        confirmed = self.reference.confirm(image, coarse)
        self.assertEqual(set(confirmed), {'0', '1', '2', '4', '5'})
        for key, point in confirmed.items():
            np.testing.assert_allclose(point[:2], expected[int(key)], atol=.6)

    def test_locates_smooth_center_using_package_surround(self):
        x, y = self.points[0].astype(int)
        self.scene[y - 25:y + 25, x - 25:x + 25] = 92
        self.reference = MarkedGloveReference(self.scene, self.points / (self.size - 1))
        image, expected = self.moved(0., 1., [3., -2.])
        located = self.reference.locate(image)
        self.assertIsNotNone(located)
        np.testing.assert_allclose(located, expected, atol=.6)

    def test_locates_and_keeps_sparse_hardware_ids(self):
        image, expected = self.moved(12., .83, [8., -12.])
        coarse = {str(index): [point[0] + 2, point[1] - 2, .95] for index, point in enumerate(expected)}
        for indices in ([0, 5], [0, 2, 5]):
            with self.subTest(indices=indices):
                ids = tuple(map(str, indices))
                reference = MarkedGloveReference(self.scene, self.points[indices] / (self.size - 1), target_ids=ids)
                found = reference.locate(image)
                self.assertIsNotNone(found)
                np.testing.assert_allclose(found, expected[indices], atol=1.2)
                confirmed = reference.confirm(image, coarse)
                self.assertEqual(set(confirmed), set(ids))
                for key, point in confirmed.items():
                    np.testing.assert_allclose(point[:2], expected[int(key)], atol=1.2)

    def test_recording_requires_the_profile_it_declares(self):
        with TemporaryDirectory() as temporary:
            folder = Path(temporary)
            self.assertIsNone(load_hardware_profile(folder, {'hand': 'right'}))
            identity = {'id': 'sample', 'name': 'Other receiver', 'hand': 'right'}
            metadata = {'hand': 'right', 'hardware_profile': identity}
            with self.assertRaisesRegex(ValueError, 'missing or invalid'):
                load_hardware_profile(folder, metadata)
            points = (self.points / (self.size - 1)).tolist()
            (folder / PROFILE_NAME).write_text(json.dumps(dict(identity, format_version=1,
                points={str(i): point for i, point in enumerate(points)})))
            self.assertEqual(load_hardware_profile(folder, metadata), (identity, points))

    def test_recording_profile_must_match_the_selected_receiver_ports(self):
        with TemporaryDirectory() as temporary:
            folder = Path(temporary)
            identity = {'id': 'sample', 'name': 'Sparse receivers', 'hand': 'right', 'ports': [2, 5]}
            points = (self.points[[0, 2, 5]] / (self.size - 1)).tolist()
            (folder / PROFILE_NAME).write_text(json.dumps(dict(identity, format_version=1,
                points=dict(zip(('0', '2', '5'), points)))))
            metadata = {'hand': 'right', 'hardware_profile': identity}
            self.assertEqual(load_hardware_profile(folder, metadata), (identity, points))
            metadata['hardware_profile'] = dict(identity, ports=[5])
            with self.assertRaisesRegex(ValueError, 'missing or invalid'):
                load_hardware_profile(folder, metadata)


if __name__ == '__main__':
    unittest.main()
