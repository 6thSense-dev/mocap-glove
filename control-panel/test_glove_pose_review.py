from pathlib import Path
import json
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import cv2
import numpy as np

from glove_pose_recording import PoseRecording
from glove_pose_review import frame_review, recordings, review_report, saved_recording
from iphone_coil_geometry import rectify_pixels
from iphone_depth import DepthFrame


class PoseReviewTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.old_id = '20261124-120000-abcdef12'
        self.new_id = '20261124-120030-abcdef34'
        rgb = np.zeros((240, 320, 3), dtype=np.uint8)
        _, jpeg = cv2.imencode('.jpg', rgb)
        self.jpeg = jpeg.tobytes()
        K = np.array([[500., 0, 160], [0, 500., 120], [0, 0, 1]])
        depth = np.full((240, 320), .25, dtype=np.float32)
        self.lens = dict(center=(160, 120), reference_width=320, reference_height=240, table=[0., .02])
        for run_id in (self.old_id, self.new_id):
            recording = PoseRecording(self.root / run_id, hand='right', config={}, pose='Open hand', started_at=10.)
            for stamp in (10.1, 10.2):
                frame = DepthFrame(rgb, depth, K, received_at=stamp, lens_correction=self.lens,
                                   color_jpeg=self.jpeg, capture_window=(stamp - .02, stamp - .01))
                self.assertTrue(recording.offer_frame(frame))
            recording.finish(ended_at=11.)

    def test_keeps_earlier_jpeg_timeline_accessible(self):
        older, _ = saved_recording(self.root, self.old_id)
        catalog = recordings(self.root)
        self.assertEqual([item['id'] for item in catalog], [self.new_id, self.old_id])
        self.assertEqual(saved_recording(self.root, '../' + self.old_id), (None, None))
        report = review_report(older)
        self.assertIsNone(report['summary'])
        self.assertEqual(report['frames'][1]['pose_label'], 'Open hand')
        self.assertAlmostEqual(report['frames'][1]['seconds'], .1)
        image, overlay = frame_review(older, 1)
        self.assertEqual(image, self.jpeg)
        self.assertFalse(any(point['vision'] or point['inductor'] for point in overlay['points']))
        self.assertIsNone(overlay['grid'])

    def test_paired_range_uses_camera_ray_and_keeps_exact_vision_point(self):
        folder, _ = saved_recording(self.root, self.new_id)
        (folder / 'tracks.json').write_text(json.dumps({'frames': {'0': {'0': [160, 120], '1': [200, 120]}}}))
        (folder / 'report.json').write_text(json.dumps({'frames': [{'frame': 0, 'fingers': [
            {'port': 1, 'inductor_mm': 30, 'error_mm': 9.92}]}]}))
        _, overlay = frame_review(folder, 0)
        premo, thumb = overlay['points'][:2]
        self.assertEqual(premo['vision'], [.5, .5])
        self.assertEqual(thumb['vision'], [.625, .5])
        # 30 mm at Z=250 is 60 px along +X after rectification.
        # The original image has a small radial magnification.
        self.assertAlmostEqual(thumb['inductor'][0] * 320, 219.64, places=2)
        self.assertAlmostEqual(thumb['inductor'][1], .5)
        self.assertEqual(overlay['inductor_basis'], 'camera_direction')
        self.assertEqual(overlay['grid']['label'], '20 mm grid at PREMO depth')
        self.assertIsNone(overlay['points'][2]['inductor'])

    def test_package_analysis_uses_its_own_tracks_and_score(self):
        folder, _ = saved_recording(self.root, self.new_id)
        (folder / 'tracks.json').write_text(json.dumps({'frames': {'0': {'0': [160, 120], '1': [200, 120]}}}))
        (folder / 'report.json').write_text(json.dumps({'frames': []}))
        tracks = {'frames': {'0': {'0': [160, 120], '1': [208, 120]}}}
        report = {'receiver_target': 'tdk_package_center', 'frames': [{'frame': 0, 'fingers': []}]}
        (folder / 'package-analysis.json').write_text(json.dumps({'report': report, 'tracks': tracks}))
        self.assertEqual(review_report(folder), report)
        self.assertTrue(recordings(self.root)[0]['report_ready'])
        _, overlay = frame_review(folder, 0)
        self.assertEqual(overlay['points'][1]['vision'], [.65, .5])
        self.assertEqual(overlay['receiver_target'], 'tdk_package_center')

    def test_partial_review_shows_only_selected_centers_and_ranges(self):
        folder, metadata = saved_recording(self.root, self.new_id)
        profile = {'id': 'setup', 'name': 'Pinky only', 'hand': 'right', 'ports': [5]}
        (folder / 'recording.json').write_text(json.dumps(dict(metadata, hardware_profile=profile)))
        self.assertEqual(review_report(folder)['receiver_ports'], [5])
        analysis = {
            'report': {'receiver_ports': [5], 'receiver_target': 'marked_receiver_center', 'frames': [
                {'frame': 0, 'fingers': [{'port': 1, 'inductor_mm': 30}, {'port': 5, 'inductor_mm': 35}]}]},
            'tracks': {'frames': {'0': {'0': [160, 120], '1': [175, 120], '5': [200, 120]}}},
        }
        (folder / 'package-analysis.json').write_text(json.dumps(analysis))
        _, overlay = frame_review(folder, 0)
        self.assertEqual(overlay['receiver_ports'], [5])
        self.assertEqual([point['port'] for point in overlay['points']], [0, 5])
        self.assertEqual([bounds['port'] for bounds in overlay['inductor_ranges']], [5])
        self.assertEqual(overlay['grid']['label'], '20 mm grid at Transmitter depth')

    def test_occluded_frame_still_shows_inductor_range_and_separate_camera_estimate(self):
        folder, metadata = saved_recording(self.root, self.new_id)
        metadata = {**metadata, 'glove_cycle_count': 1}
        (folder / 'recording.json').write_text(json.dumps(metadata))
        magnetic = {'window': [10.07, 10.11], 'identity': {},
                    'readings': {
                        '1': {'range_mm': 50., 'native_range': .05,
                              'transmitter_xyz_native': [-.03, .04, 0.]},
                        '2': {'range_mm': 52., 'native_range': None},
                    }}
        (folder / 'magnetic.jsonl').write_text(json.dumps(magnetic) + '\n')
        analysis = {
            'report': {'frames': [{'frame': 0, 'fingers': [], 'compared_pairs': 0}]},
            'tracks': {'frames': {'0': {'0': [160, 120]}}},
            'estimates': {'0': {'1': {'xy': [202, 120], 'basis': 'board_geometry'}}},
        }
        (folder / 'package-analysis.json').write_text(json.dumps(analysis))

        _, overlay = frame_review(folder, 0)
        thumb = overlay['points'][1]
        self.assertIsNone(thumb['vision'])
        self.assertEqual(thumb['vision_estimate'], [202 / 320, .5])
        self.assertEqual(thumb['vision_basis'], 'board_geometry')
        self.assertIsNone(thumb['inductor'])
        range_bound, legacy_range = overlay['inductor_ranges']
        self.assertEqual(range_bound['distance_mm'], 50.)
        self.assertEqual(range_bound['transmitter_xyz_mm'], [-30., 40., 0.])
        self.assertEqual(range_bound['range_state'], 'projected')
        self.assertIsNone(legacy_range['transmitter_xyz_mm'])
        self.assertEqual(review_report(folder)['frames'][0]['compared_pairs'], 0)

        width, height = overlay['width'], overlay['height']
        raw_outline = np.asarray(range_bound['contour']) * [width, height]
        # Convert the distorted RGB outline back to the pinhole plane. Every
        # outline pixel should define a ray 50 mm from the 250 mm deep PREMO.
        frame = SimpleNamespace(rgb=np.empty((height, width, 3)), lens_correction=self.lens)
        rectified = rectify_pixels(frame, raw_outline)
        R = np.column_stack(((rectified - [160, 120]) / 500, np.ones(len(rectified))))
        rays = R / np.linalg.norm(R, axis=1, keepdims=True)
        distance = np.linalg.norm(np.cross(rays, [0, 0, 250]), axis=1)
        np.testing.assert_allclose(distance, 50, atol=.01)


if __name__ == '__main__':
    unittest.main()
