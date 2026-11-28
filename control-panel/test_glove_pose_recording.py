import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from glove_pose_recording import PoseRecording
from glove_pose_session import PoseAccuracySession, make_schedule
from iphone_depth import DepthFrame, _align_depth
from iphone_tdk import TdkReading, TimedTdkCapture
from live_coil_glove import LiveGloveReading
from replay_glove_benchmark import _frames


class GlovePoseRecordingTests(unittest.TestCase):
    def setUp(self):
        workspace = TemporaryDirectory()
        self.addCleanup(workspace.cleanup)
        self.folder = Path(workspace.name) / 'take'
        self.identity = {'firmware': 'test-hub', 'profiles': {'2': 'receiver-profile'}}
        self.config = {'tdk_identity': self.identity, 'tdk_scales': {'2': [700.]}}
        self.rgb = np.full((24, 32, 3), (203, 141, 28), dtype=np.uint8)
        _, jpeg = cv2.imencode('.jpg', cv2.cvtColor(self.rgb, cv2.COLOR_RGB2BGR))
        self.jpeg = jpeg.tobytes()
        self.depth = np.arange(12, dtype=np.float32).reshape(3, 4) / 100 + 0.35
        self.confidence = np.ones((3, 4), dtype=np.uint8)
        self.confidence[1, 1] = 0
        self.K = np.array(((40., 0., 15.5), (0., 40., 11.5), (0., 0., 1.)))
        self.lens = {'table': [0., 0.01, 0.02], 'center': (15.0, 11.0),
                     'reference_width': 32, 'reference_height': 24}

    def recording(self, **options):
        result = PoseRecording(self.folder, hand='right', config=self.config, started_at=20., **options)
        self.addCleanup(result.finish)
        return result

    def frame(self, stamp, window):
        return _align_depth(DepthFrame(self.rgb, self.depth, self.K, confidence=self.confidence,
                                       received_at=stamp, lens_correction=self.lens,
                                       color_jpeg=self.jpeg, capture_window=window))

    def cycle(self, window):
        readings = {1: TdkReading(82.0, .082), 2: TdkReading(None, .125), 3: TdkReading(None, None)}
        return LiveGloveReading(TimedTdkCapture(readings, window), self.identity)

    def test_round_trips_paired_samples_and_unlabelled_transitions(self):
        recording = self.recording(max_seconds=40)
        self.assertIsNone(recording.status()['pose'])
        self.assertFalse(recording.offer_frame(self.frame(20.2, (19.9, 20.1))))
        self.assertFalse(recording.offer_glove(self.cycle((19.9, 20.2))))
        self.assertTrue(recording.offer_frame(self.frame(20.3, (20.2, 20.25))))
        self.assertEqual(recording.mark_pose('Open hand', at=20.4)['pose']['id'], 1)
        held = self.frame(20.6, (20.54, 20.56))
        self.assertTrue(recording.offer_frame(held))
        self.assertFalse(recording.offer_frame(held))
        cycle = self.cycle((20.55, 20.57))
        self.assertTrue(recording.offer_glove(cycle))
        self.assertFalse(recording.offer_glove(cycle))
        self.config['tdk_scales']['2'][0] = 900.
        self.assertIsNone(recording.mark_pose(None, at=20.8)['pose'])
        self.assertTrue(recording.offer_frame(self.frame(21., (20.94, 20.97))))
        recording.mark_pose('Fist', at=21.25)
        self.assertTrue(recording.offer_glove(self.cycle((21.30, 21.32))))
        status = recording.finish(ended_at=21.5)
        self.assertEqual((status['state'], status['frame_count'], status['glove_cycle_count']), ('done', 3, 2))
        self.assertFalse(recording.offer_frame(self.frame(21.6, (21.55, 21.59))))
        self.assertFalse(recording.offer_glove(self.cycle((21.55, 21.59))))
        self.assertEqual(recording.finish(ended_at=22.), status)

        metadata = json.loads((self.folder / 'recording.json').read_text())
        self.assertEqual(metadata['poses'], [
            {'id': 1, 'label': 'Open hand', 'started_at': 20.4, 'ended_at': 20.8},
            {'id': 2, 'label': 'Fist', 'started_at': 21.25, 'ended_at': 21.5},
        ])
        self.assertEqual(metadata['calibration']['tdk_scales'], {'2': [700.]})
        cycles = [json.loads(line) for line in (self.folder / 'magnetic.jsonl').read_text().splitlines()]
        self.assertEqual(cycles[0]['window'], [20.55, 20.57])
        self.assertEqual(cycles[0]['readings']['2'], {'range_mm': None, 'native_range': .125})
        self.assertEqual(cycles[0]['identity'], self.identity)

        stored = dict(_frames(self.folder, metadata['frame_count']))[1]
        self.assertEqual(stored.color_jpeg, self.jpeg)
        self.assertEqual(stored.capture_window, (20.54, 20.56))
        self.assertEqual(stored.lens_correction, self.lens)
        np.testing.assert_array_equal(stored.native_depth_m, self.depth)
        np.testing.assert_array_equal(stored.native_confidence, self.confidence)
        np.testing.assert_array_equal(stored.K, self.K)

    def test_pose_guide_status_uses_the_actual_hand_and_hold_window(self):
        session = PoseAccuracySession(self.folder.parent / 'recordings', Lock(), lambda: True)
        self.assertIsNone(session.status()[0]['hold_progress'])
        recording = PoseRecording(self.folder, hand='left', config=self.config, started_at=20.)
        self.addCleanup(recording.finish)
        session._recording = recording
        session._pose_total = 2
        session._schedule = make_schedule(('Open hand', 'Thumb out'), 20.)
        session._state = 'positioning'

        with patch('glove_pose_session.time.monotonic', return_value=21.7):
            run, _ = session.status()
        self.assertEqual((run['pose'], run['state'], run['hand']), ('Open hand', 'positioning', 'left'))
        self.assertIsNone(run['hold_progress'])

        with patch('glove_pose_session.time.monotonic', return_value=24.):
            run, _ = session.status()
        self.assertEqual((run['state'], run['seconds_left'], run['hold_progress']), ('holding', 2, .5))

        with patch('glove_pose_session.time.monotonic', return_value=26.):
            run, _ = session.status()
        self.assertEqual((run['pose_index'], run['pose'], run['hold_progress']), (2, 'Thumb out', None))

    def test_time_limit_finalizes_an_interrupted_replay(self):
        recording = self.recording(pose='Open hand', max_seconds=2)
        self.assertTrue(recording.offer_frame(self.frame(20.6, (20.54, 20.56))))
        self.assertTrue(recording.offer_glove(self.cycle((21.50, 21.52))))
        self.assertEqual(recording.finish_if_elapsed(now=21.8)['state'], 'recording')
        self.assertEqual(recording.finish_if_elapsed(now=24.)['state'], 'done')
        metadata = json.loads((self.folder / 'recording.json').read_text())
        self.assertEqual(metadata['poses'][0]['ended_at'], 22.)
        self.assertEqual(metadata['ended_at'], 22.)
        self.assertEqual(len(list(_frames(self.folder, 1))), 1)
        self.assertEqual(metadata['glove_cycle_count'], 1)

    def test_explicit_stop_persists_partial_pose_and_reason(self):
        recording = self.recording()
        recording.mark_pose('Open hand', at=20.3)
        recording.offer_frame(self.frame(20.6, (20.54, 20.56)))
        recording.finish('iPhone disconnected', ended_at=20.7)
        metadata = json.loads((self.folder / 'recording.json').read_text())
        self.assertEqual(metadata['stop_reason'], 'iPhone disconnected')
        self.assertEqual(metadata['poses'][0]['ended_at'], 20.7)
        self.assertEqual(metadata['frame_count'], 1)
        self.assertEqual(metadata['glove_cycle_count'], 0)

    def test_retry_can_publish_a_finalized_archive_after_manifest_io_failure(self):
        recording = self.recording(pose='Open hand')
        recording.offer_frame(self.frame(20.6, (20.54, 20.56)))
        with patch.object(Path, 'replace', side_effect=OSError('Cannot publish manifest')):
            with self.assertRaisesRegex(OSError, 'Cannot publish manifest'):
                recording.finish(ended_at=20.7)
        self.assertEqual(recording.status()['state'], 'error')
        self.assertFalse(recording.offer_frame(self.frame(20.8, (20.74, 20.76))))
        self.assertEqual(recording.finish()['state'], 'done')
        metadata = json.loads((self.folder / 'recording.json').read_text())
        self.assertEqual(metadata['ended_at'], 20.7)
        self.assertEqual(len(list(_frames(self.folder, 1))), 1)


if __name__ == '__main__':
    unittest.main()
