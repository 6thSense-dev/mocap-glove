import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from zipfile import ZipFile

import cv2
import numpy as np

from glove_pose_scoring import score_pose_recording


IDENTITY = {'port': 'test-glove'}
OPEN = dict(id=1, label='Open hand', started_at=10., ended_at=11.)
CURL = dict(id=2, label='Curl', started_at=11., ended_at=12.)
POINTS = {'0': [40, 40], **{str(port): [50 + 10 * port, 40, .95] for port in range(1, 6)}}
DISTANCES = {str(port): 10 + 10 * port for port in range(1, 6)}


def cycle(window, ranges=DISTANCES, *, identity=IDENTITY):
    return dict(window=window, identity=identity,
                readings={port: dict(range_mm=value) if not isinstance(value, dict) else value
                          for port, value in ranges.items()})


class PoseScoreTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)

    def recording(self, windows, cycles, *, calibration=None, holes=None, tracks=None, ports=None):
        ok, encoded = cv2.imencode('.jpg', np.zeros((144, 192, 3), np.uint8))
        self.assertTrue(ok)
        holes = holes or {}
        with ZipFile(self.folder / 'frames.zip', 'w') as archive:
            for index, (stamp, window) in enumerate(windows):
                depth = np.full((144, 192), .20, dtype=np.float32)
                for x, y in holes.get(index, ()):
                    depth[y - 3:y + 4, x - 3:x + 4] = np.nan
                packet = io.BytesIO()
                K = np.array([[200., 0, 96.], [0, 200., 72.], [0, 0, 1.]])
                np.savez(packet, K=K, depth_m=depth, received_at=stamp, capture_window=window or ())
                archive.writestr(f'{index:05d}.jpg', encoded.tobytes())
                archive.writestr(f'{index:05d}.npz', packet.getvalue())
        metadata = dict(format_version=1, frame_count=len(windows), poses=[OPEN, CURL],
                        glove_cycle_count=len(cycles), calibration=calibration)
        if ports is not None:
            metadata['hardware_profile'] = {'ports': ports}
        (self.folder / 'recording.json').write_text(json.dumps(metadata))
        (self.folder / 'magnetic.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in cycles))
        return score_pose_recording(self.folder, dict(frames=tracks or {str(idx): POINTS for idx in range(len(windows))}))

    def test_pooled_accuracy_and_unique_cycle_count_when_frames_share_a_cycle(self):
        report = self.recording(
            [(10.11, (10.05, 10.10)), (10.20, (10.15, 10.19)), (11.15, (11.10, 11.13))],
            [cycle((10.12, 10.16)), cycle((11.11, 11.17), {'1': 27})],
        )
        summary = report['summary']
        self.assertEqual(summary['within_pairs'], 10)
        self.assertEqual(summary['compared_pairs'], 11)
        self.assertEqual(summary['possible_pairs'], 15)
        self.assertAlmostEqual(summary['accuracy_pct'], 1000 / 11)
        self.assertAlmostEqual(summary['coverage_pct'], 1100 / 15)
        self.assertEqual(summary['complete_frames'], 2)
        self.assertEqual(summary['all_five_within_frames'], 2)
        self.assertEqual(summary['all_selected_within_frames'], 2)
        self.assertEqual(summary['unique_inductor_cycles'], 2)
        self.assertAlmostEqual(summary['mean_absolute_error_mm'], 7 / 11, places=5)
        self.assertEqual(summary['excluded_pairs'], {'inductor_unavailable': 4})
        self.assertEqual(report['poses'][0]['unique_inductor_cycles'], 1)
        self.assertEqual(report['frames'][2]['pose_id'], 2)
        self.assertAlmostEqual(report['frames'][2]['fingers'][0]['error_mm'], 7., places=5)
        self.assertFalse(report['frames'][2]['fingers'][0]['within_tolerance'])

    def test_pose_boundaries_and_stale_cycles_are_excluded(self):
        report = self.recording(
            [(10.52, (10.48, 10.51)), (11.02, (10.95, 11.01)), (11.10, (11.04, 11.09)), (11.19, None)],
            [cycle((10.98, 10.99)), cycle((10.99, 11.11)), cycle((11.59, 11.65))],
        )
        self.assertEqual(report['summary']['compared_pairs'], 0)
        self.assertIsNone(report['summary']['accuracy_pct'])
        self.assertEqual(report['transition_frames'], 1)
        self.assertEqual(report['recorded_frames'], 4)
        self.assertEqual(report['summary']['total_frames'], 3)
        reasons = [row['fingers'][0]['reason'] for row in report['frames']]
        self.assertEqual(reasons, ['no_synchronous_sample', 'outside_pose',
                                  'no_synchronous_sample', 'camera_timing_missing'])
        self.assertEqual(report['poses'][1]['start_frame'], 2)

    def test_missing_depth_or_untracked_positions_never_become_matches(self):
        tracks = {str(i): dict(POINTS) for i in range(3)}
        tracks['1']['2'] = [70, 40, .25]
        report = self.recording(
            [(10.11, (10.05, 10.10)), (10.20, (10.16, 10.19)), (10.30, (10.24, 10.27))],
            [cycle((10.12, 10.16))], holes={0: [(40, 40)], 1: [(60, 40)]}, tracks=tracks,
        )
        first, second, third = report['frames']
        self.assertEqual(first['compared_pairs'], 0)
        self.assertEqual(first['fingers'][0]['reason'], 'premo_depth_unavailable')
        self.assertEqual(second['compared_pairs'], 3)
        self.assertEqual(second['fingers'][0]['reason'], 'receiver_depth_unavailable')
        self.assertEqual(second['fingers'][1]['reason'], 'receiver_not_tracked')
        self.assertIsNone(second['fingers'][1]['camera_mm'])
        self.assertEqual(third['within_pairs'], 5)

    def test_saved_scale_requires_matching_identity_and_direct_mm_takes_priority(self):
        scales = dict(tdk_identity=IDENTITY, tdk_scales={'1': [9., 10., 11.], '2': [100.]})
        values = {'1': dict(native_range=2.), '2': dict(native_range=3., range_mm=31.)}
        report = self.recording(
            [(10.11, (10.05, 10.10)), (11.11, (11.05, 11.10))],
            [cycle((10.12, 10.16), values), cycle((11.12, 11.16), values, identity={'port': 'other'})],
            calibration=scales,
        )
        first, second = report['frames']
        self.assertEqual(first['fingers'][0]['inductor_mm'], 20.)
        self.assertEqual(first['fingers'][1]['inductor_mm'], 31.)
        self.assertIsNone(second['fingers'][0]['inductor_mm'])
        self.assertEqual(second['fingers'][0]['reason'], 'inductor_unscaled')
        self.assertEqual(second['fingers'][1]['inductor_mm'], 31.)

    def test_empty_archive_has_no_accuracy_score(self):
        report = self.recording([], [])
        self.assertEqual(report['recorded_frames'], 0)
        self.assertIsNone(report['summary']['accuracy_pct'])
        self.assertIsNone(report['poses'][0]['start_frame'])

    def test_comparison_counts_only_selected_receivers(self):
        for ports in ([5], [2, 5]):
            with self.subTest(ports=ports):
                report = self.recording([(10.11, (10.05, 10.10))], [cycle((10.12, 10.16))], ports=ports)
                self.assertEqual(report['receiver_ports'], ports)
                self.assertEqual([row['port'] for row in report['frames'][0]['fingers']], ports)
                summary = report['summary']
                self.assertEqual(summary['possible_pairs'], len(ports))
                self.assertEqual(summary['compared_pairs'], len(ports))
                self.assertEqual(summary['complete_frames'], 1)
                self.assertEqual(summary['all_selected_within_frames'], 1)
                self.assertNotIn('all_five_within_frames', summary)

    def test_partial_capture_can_use_matching_saved_scales_by_receiver(self):
        setup = dict(port='test-glove', firmware='firmware', transmitter='transmitter')
        saved = dict(setup, capture_masks=[9, 18, 4],
                     profiles={str(port): f'profile-{port}' for port in range(1, 6)})
        current = dict(setup, capture_masks=[18], profiles={'2': 'profile-2', '5': 'another-profile'})
        calibration = {'tdk_identity': saved, 'tdk_scales': {'2': [10.], '5': [10.]}}
        report = self.recording(
            [(10.11, (10.05, 10.10)), (11.11, (11.05, 11.10))],
            [cycle((10.12, 10.16), {'2': {'native_range': 3.}, '5': {'native_range': 6.}}, identity=current),
             cycle((11.12, 11.16), {'2': {'native_range': 3.}}, identity=dict(current, firmware='another'))],
            ports=[2, 5], calibration=calibration,
        )
        first, second = report['frames']
        self.assertAlmostEqual(first['fingers'][0]['inductor_mm'], 30.)
        self.assertEqual(first['fingers'][1]['reason'], 'inductor_unscaled')
        self.assertEqual(second['fingers'][0]['reason'], 'inductor_unscaled')


if __name__ == '__main__':
    unittest.main()
