from dataclasses import replace
import json
from pathlib import Path
import tempfile
from threading import Event
import time
import unittest
from unittest.mock import patch

import numpy as np

from apple_hand_pose import HandCandidate
from coil_live_compare import PreviewPoints
from coil_visual_model import VisualMatch
from glove_pose_depth_preview import PoseDepthPreview
from glove_pose_recording import PoseRecording
from glove_video_assist import VideoReceiverAssist
from iphone_coil_check import (CameraSample, CameraSnapshot, Session, default_config,
                              glove_landmarks, match_camera_sample, paired_glove)
from iphone_depth import DepthFrame, PhoneShutter
from iphone_tdk import TdkReading, TimedTdkCapture
from native_iphone_depth import _shutter


class CameraSnapshotTests(unittest.TestCase):
    def setUp(self):
        self.left = HandCandidate({"thumbTip": (30, 50, 0.9)}, "left")
        self.right = HandCandidate({"middleTip": (70, 50, 0.99)}, "right")
        rgb = np.zeros((100, 100, 3), dtype=np.uint8)
        depth = np.full((100, 100), 0.25, dtype=np.float32)
        depth[:12, :12] = np.nan
        intrinsics = np.array([[125, 0, 50], [0, 125, 50], [0, 0, 1]], dtype=np.float64)
        self.frame = DepthFrame(rgb, depth, intrinsics, received_at=time.monotonic())

    def snapshot(self, candidates):
        return CameraSnapshot(CameraSample(self.frame, candidates), "left", False, default_config()["tags"])

    def test_preview_continuity_does_not_create_a_measurement(self):
        display = PreviewPoints()
        first = VisualMatch(.18, .3, np.array([0., 15., 250.]), .96)
        second = replace(first, x=.20)
        display.draw({1: first}, 1.)
        self.assertLess(display.draw({1: second}, 1.10)[1].x, second.x)
        self.assertEqual(second.x, .20)
        self.assertIsNone(display.draw({}, 1.21)[1].point_mm)
        self.assertEqual(display.draw({}, 1.4), {})

    def test_a_slow_video_model_start_does_not_drop_an_invisible_receiver_id(self):
        class FakeVideo:
            def available(self):
                return True

            def reset(self, rgb, points):
                self.points = points

            def step(self, rgb):
                return self.points, np.ones(len(self.points))

        assist = VideoReceiverAssist(FakeVideo())
        self.addCleanup(assist._worker.shutdown)
        observed = {1: VisualMatch(.25, .3, np.array([0., 0., 250.]), .96),
                    2: VisualMatch(.45, .3, np.array([25., 0., 250.]), .96)}
        assist.observe(replace(self.frame, received_at=1.), observed)
        assist._job.result(timeout=2.)
        missing_thumb = {2: observed[2]}
        assist.observe(replace(self.frame, received_at=3.5), missing_thumb)
        _, keyframe = assist._job.result(timeout=2.)
        self.assertEqual(keyframe.ports, (1, 2))

    def test_selected_hand_does_not_change_when_detection_order_changes(self):
        self.assertEqual(glove_landmarks([self.right, self.left], "left"), self.left.landmarks)
        self.assertEqual(glove_landmarks([self.left, self.right], "left"), self.left.landmarks)
        self.assertEqual(glove_landmarks([self.right], "left"), {})
        ambiguous = HandCandidate(self.right.landmarks, "left")
        self.assertEqual(glove_landmarks([self.left, ambiguous], "left"), {})

    def test_snapshot_measures_with_no_tags(self):
        with patch("iphone_coil_check.visible_markers") as detect:
            photo = self.snapshot([self.right, self.left])
        detect.assert_not_called()
        self.assertTrue(photo.result()["tracked"])
        self.assertIsNone(photo.result()["fingers"][2]["camera_mm"])
        photo.mark(0, 50 / 99, 50 / 99)
        self.assertAlmostEqual(photo.result()["fingers"][0]["transmitter_mm"], 40)
        photo.mark(3, 70 / 99, 50 / 99)
        self.assertAlmostEqual(photo.result()["fingers"][2]["transmitter_mm"], 40)
        with self.assertRaisesRegex(ValueError, "No clear depth"):
            photo.mark(3, 5 / 99, 5 / 99)
        self.assertAlmostEqual(photo.result()["fingers"][2]["transmitter_mm"], 40)

    def test_camera_pairing_requires_a_nearby_timestamped_frame(self):
        early = CameraSample(replace(self.frame, capture_window=(9.50, 9.64)), [self.left])
        close = CameraSample(replace(self.frame, capture_window=(10.03, 10.09)), [self.left])
        late = CameraSample(replace(self.frame, capture_window=(10.20, 10.29)), [self.left])
        chosen, span_ms = match_camera_sample([late, early, close], (10.00, 10.07))
        self.assertIs(chosen, close)
        self.assertAlmostEqual(span_ms, 90)
        missing_times = CameraSample(self.frame, [self.left])
        self.assertEqual(match_camera_sample([early, missing_times], (10.00, 10.07)), (None, None))

    def test_saved_reference_scale_only_changes_later_matching_captures(self):
        identity = {"firmware": "simulated", "profiles": {"1": "sample"}}
        capture = TimedTdkCapture({1: TdkReading(None, 2), 3: TdkReading(43, 0.043)}, (10.00, 10.05))
        with tempfile.TemporaryDirectory() as directory:
            session = Session(Path(directory) / "settings.json")
            sample = CameraSample(self.frame, [self.left])
            glove = paired_glove(capture, identity, session.config, 80)
            first = CameraSnapshot(sample, "left", False, session.config["tags"], glove)
            session.frozen = first
            first.mark(0, 50 / 99, 50 / 99)
            self.assertFalse(first.reference_scales(), "Calibration needs a marked receiver housing")
            first.mark(1, 30 / 99, 50 / 99)
            first.mark(3, 70 / 99, 50 / 99)
            self.assertEqual(first.result()["fingers"][2]["tdk_difference_mm"], 3)
            self.assertEqual(session.scale_snapshot({"id": first.id})["ports"], [1])
            self.assertIsNone(first.result()["fingers"][0]["tdk_mm"])
            new_capture = TimedTdkCapture({1: TdkReading(None, 2.5)}, (20.00, 20.05))
            self.assertEqual(paired_glove(new_capture, identity, session.config, 80).metric, {1: 50})
            self.assertEqual(paired_glove(new_capture, {"profiles": {}}, session.config, 80).metric, {})

    def test_manual_coil_measurement_works_when_glove_is_not_detected(self):
        photo = self.snapshot([self.right])
        self.assertFalse(photo.result()["tracked"])
        self.assertTrue(all(finger["camera_mm"] is None for finger in photo.result()["fingers"]))
        photo.mark(1, 30 / 99, 50 / 99)
        self.assertIsNone(photo.result()["fingers"][0]["transmitter_mm"])
        photo.mark(0, 50 / 99, 50 / 99)
        self.assertAlmostEqual(photo.result()["fingers"][0]["transmitter_mm"], 40)


class PoseHardwareSetupTests(unittest.TestCase):
    def test_capture_save_and_record_use_the_same_reference(self):
        with tempfile.TemporaryDirectory() as directory:
            settings = Path(directory) / 'settings.json'
            session = Session(settings)
            session.phase = 'live'
            frame = DepthFrame(np.zeros((20, 30, 3), np.uint8), None, None,
                               received_at=time.monotonic(), color_jpeg=b'first camera frame')
            session.camera_sample = CameraSample(frame, [])
            hints = {'3': [.5, .2]}
            with patch('iphone_coil_check.setup_suggestions', return_value=hints):
                setup = session.capture_pose_setup({'hand': 'right'})['setup']
            self.assertEqual((setup['width'], setup['height'], setup['suggestions']), (30, 20, hints))
            session.camera_sample = CameraSample(replace(frame, color_jpeg=b'next camera frame'), [])
            marks = {str(port): [(port + 1) / 7, .4] for port in range(6)}
            payload = {'id': setup['id'], 'name': 'Prototype receiver', 'points': marks}
            with self.assertRaisesRegex(ValueError, 'each selected receiver'):
                session.save_pose_setup({**payload, 'points': hints})
            profile = session.save_pose_setup(payload)['profile']
            self.assertEqual(session.save_pose_setup(payload)['profile'], profile)

            reopened = Session(settings)
            with self.assertRaisesRegex(ValueError, 'selected glove hand'):
                reopened._pose_hardware_profile(profile['id'], 'left')
            loaded = reopened._pose_hardware_profile(profile['id'], 'right')
            self.assertEqual(loaded.summary, profile)
            self.assertEqual(loaded.data['points'], marks)
            start = {'hand': 'right', 'profile_id': profile['id']}
            ready = {'state': 'idle'}
            phone = {'state': 'live', 'shutter_origin': 'phone'}
            glove = {'state': 'connected'}
            armed = session.update_pose_phone_control({'phone_control': start}, ready, phone, glove)
            self.assertEqual(armed['state'], 'armed')
            with patch.object(session.pose_accuracy, 'start') as begin:
                session.start_phone_pose(session.pose_phone_arm)
                self.assertEqual(begin.call_args.kwargs['hardware_profile'], loaded)

            take = Path(directory) / 'take'
            recording = PoseRecording(take, hand='right', config={}, hardware_profile=loaded)
            recording.finish()
            self.assertEqual((take / 'hardware-reference.jpg').read_bytes(), frame.color_jpeg)
            self.assertEqual(json.loads((take / 'hardware-profile.json').read_text())['points'], marks)
            self.assertEqual(json.loads((take / 'recording.json').read_text())['hardware_profile'], profile)

    def test_one_receiver_setup_keeps_the_port_selected_at_capture(self):
        with tempfile.TemporaryDirectory() as directory:
            session = Session(Path(directory) / 'settings.json')
            session.phase = 'live'
            frame = DepthFrame(np.zeros((20, 30, 3), np.uint8), None, None,
                               received_at=time.monotonic(), color_jpeg=b'glove photo')
            session.camera_sample = CameraSample(frame, [])
            with self.assertRaisesRegex(ValueError, 'Select one to five'):
                session.capture_pose_setup({'hand': 'right', 'ports': []})
            with patch('iphone_coil_check.setup_suggestions', return_value={'1': [.1, .2], '5': [.7, .2]}):
                setup = session.capture_pose_setup({'hand': 'right', 'ports': [5]})['setup']
            self.assertEqual(setup['ports'], [5])
            self.assertEqual(setup['suggestions'], {'5': [.7, .2]})

            marks = {'0': [.5, .8], '5': [.7, .2]}
            with self.assertRaisesRegex(ValueError, 'each selected receiver'):
                session.save_pose_setup({'id': setup['id'], 'points': {**marks, '1': [.1, .2]}})
            profile = session.save_pose_setup({'id': setup['id'], 'points': marks})['profile']
            self.assertEqual(profile['ports'], [5])
            loaded = session._pose_hardware_profile(profile['id'], 'right')
            self.assertEqual(loaded.ports, (5,))
            self.assertEqual(loaded.data['points'], marks)
            with patch.object(session.pose_accuracy, 'start') as start:
                self.assertTrue(session.start_pose_accuracy({'hand': 'right', 'profile_id': profile['id']})['ok'])
                self.assertEqual(start.call_args.kwargs['hardware_profile'].ports, (5,))


class PoseDepthPreviewTests(unittest.TestCase):
    def test_hint_needs_two_fresh_frames_and_clears_on_good_depth(self):
        preview = PoseDepthPreview(Path('/unused'))
        self.addCleanup(preview._worker.shutdown)
        hint = {'kind': 'lower', 'message': 'Lower your hand a little.'}
        frame = DepthFrame(None, None, None, received_at=10.)
        results = [(1, 10., hint), (1, 10.5, hint), (1, 11., None)]
        with patch.object(preview, '_inspect', side_effect=results) as inspect:
            self.assertIsNone(preview.update('setup', frame, 10.))
            preview._job.result(timeout=2.)
            self.assertIsNone(preview.update('setup', frame, 10.2))
            self.assertEqual(inspect.call_count, 1)

            next_frame = replace(frame, received_at=10.5)
            self.assertIsNone(preview.update('setup', next_frame, 10.5))
            preview._job.result(timeout=2.)
            self.assertEqual(preview.update('setup', next_frame, 10.7), hint)

            recovered = replace(frame, received_at=11.)
            self.assertEqual(preview.update('setup', recovered, 11.), hint)
            preview._job.result(timeout=2.)
            self.assertIsNone(preview.update('setup', recovered, 11.2))

    def test_previous_setup_and_stale_stream_cannot_publish_a_hint(self):
        preview = PoseDepthPreview(Path('/unused'))
        self.addCleanup(preview._worker.shutdown)
        hint = {'kind': 'reframe', 'message': 'Move the transmitter toward the center.'}
        frame = DepthFrame(None, None, None, received_at=10.)
        with patch.object(preview, '_inspect', side_effect=lambda generation, _, frame:
                          (generation, frame.received_at, hint)):
            preview.update('first', frame, 10.)
            preview._job.result(timeout=2.)
            frame = replace(frame, received_at=10.5)
            preview.update('first', frame, 10.5)
            preview._job.result(timeout=2.)
            self.assertIsNone(preview.update('second', frame, 10.7))
            preview._job.result(timeout=2.)
            next_frame = replace(frame, received_at=11.)
            self.assertIsNone(preview.update('second', next_frame, 11.))
            preview._job.result(timeout=2.)
            self.assertEqual(preview.update('second', next_frame, 11.1), hint)
            self.assertIsNone(preview.update('second', next_frame, 12.7))

    def test_live_state_uses_the_recording_setup_and_keeps_shutter_feedback(self):
        with tempfile.TemporaryDirectory() as directory:
            session = Session(Path(directory) / 'settings.json')
            session.worker = object()
            session.phase = 'live'
            frame = DepthFrame(None, None, None, received_at=time.monotonic())
            session.camera_sample = CameraSample(frame, raw_preview='live photo')
            hint = {'kind': 'lower', 'message': 'Lower your hand a little.'}
            run = {'state': 'holding', 'profile_id': 'recorded-setup'}
            with (patch.object(session.pose_accuracy, 'status', return_value=(run, None)),
                  patch('iphone_coil_check.glove_usb_status', return_value={'state': 'connected'}),
                  patch.object(session.pose_depth_preview, 'update', return_value=hint) as update):
                result = session.pose_state({'preview_profile': 'different-setup'})
                self.assertEqual(update.call_args.args[:2], ('recorded-setup', frame))
                self.assertEqual(result['camera']['preview'], 'live photo')
                self.assertEqual(result['camera']['depth_hint'], hint)
                self.assertEqual(result['phone_control']['state'], 'off')
                self.assertNotIn('depth_hint', session.pose_state({})['camera'])
                self.assertEqual(update.call_count, 1)


class PhoneShutterTests(unittest.TestCase):
    origin = "c6c23870-9b7e-4fb7-9caa-7e34dfa3b551"

    def test_old_and_invalid_metadata_does_not_block_the_camera(self):
        self.assertIsNone(_shutter({}))
        self.assertIsNone(_shutter({"shutter_origin": self.origin, "shutter_sequence": True}))
        self.assertEqual(_shutter({"shutter_origin": self.origin.upper(), "shutter_sequence": 1,
                                   "shutter_age_ms": 15}), PhoneShutter(self.origin, 1, 15))

    def test_a_fresh_press_is_sent_once_and_an_old_press_is_ignored(self):
        with tempfile.TemporaryDirectory() as directory, patch("iphone_coil_check.time.monotonic", return_value=100):
            session = Session(Path(directory) / "settings.json")
            session.worker = object()
            session.phase = "live"
            session.latest = (100, None, {}, "preview", False)

            def receive(origin, sequence, age_ms):
                frame = DepthFrame(None, None, None, received_at=100, shutter=PhoneShutter(origin, sequence, age_ms))
                session.record_shutter(frame)
                session.camera_sample = CameraSample(frame, [])

            receive(self.origin, 1, 2500)
            self.assertFalse(session.requested({"shutter": True})["shutter_recent"])
            receive(self.origin, 2, 100)
            self.assertFalse(session.requested()["shutter_recent"])
            self.assertTrue(session.requested({"shutter": True})["shutter_recent"])
            receive(self.origin, 2, 125)
            self.assertFalse(session.requested({"shutter": True})["shutter_recent"])
            receive("0c621c4b-8bca-485e-bc79-f26d905f1855", 1, 80)
            self.assertTrue(session.requested({"shutter": True})["shutter_recent"])


    def test_first_press_on_a_new_phone_stream_starts_an_armed_pose_once(self):
        with (
            tempfile.TemporaryDirectory() as directory,
            patch("iphone_coil_check.time.monotonic") as clock,
            patch("iphone_coil_check.glove_usb_status", return_value={"state": "connected"}),
        ):
            clock.return_value = 100.
            session = Session(Path(directory) / "settings.json")
            session.worker = object()
            existing = DepthFrame(None, None, None, received_at=100., color_jpeg=b"frame",
                                  shutter=PhoneShutter(self.origin, 0, None))
            session.phase = "live"
            session.camera_sample = CameraSample(existing, raw_preview="camera")
            session.record_shutter(existing)
            armed = session.pose_state({"phone_control": {"hand": "left", "poses": ["Spread"]}})
            self.assertEqual(armed["phone_control"]["state"], "armed")

            # A reconnect can deliver a fresh press as its first nonzero
            # sequence. The camera reader must route it without a web poll.
            clock.return_value = 100.3
            fresh = replace(existing, received_at=100.3, shutter=PhoneShutter("new-phone", 1, 90))
            stop = Event()

            class FakePhone:
                frames = iter((fresh, fresh))

                def next_frame(self, *, timeout):
                    frame = next(self.frames, None)
                    if frame is None:
                        stop.set()
                    return frame

            def start(*args):
                self.assertFalse(session.requested({"shutter": True})["shutter_recent"])

            with patch.object(session.pose_accuracy, "start", side_effect=start) as capture:
                session.read_camera(FakePhone(), stop)
            capture.assert_called_once_with("left", ("Open hand", "Spread"), session.config)

    def test_expired_disarmed_and_prearm_presses_do_not_start_poses(self):
        with tempfile.TemporaryDirectory() as directory, patch("iphone_coil_check.time.monotonic") as clock:
            clock.return_value = 100.
            session = Session(Path(directory) / "settings.json")
            camera = {"state": "live", "shutter_origin": self.origin}
            glove = {"state": "connected"}
            ready = {"state": "done"}
            arm = {"phone_control": {"hand": "right"}}
            session.update_pose_phone_control(arm, ready, camera, glove)

            def receive(seq, stamp, age):
                clock.return_value = stamp
                frame = DepthFrame(None, None, None, received_at=stamp,
                                   shutter=PhoneShutter(self.origin, seq, age))
                return session.claim_pose_phone_press(frame) if session.record_shutter(frame) else None

            self.assertIsNone(receive(1, 100.2, 300), "Press predates current pose-page lease")
            self.assertIsNone(receive(2, 112.1, 50), "Lease expired while the browser was away")
            session.update_pose_phone_control(arm, ready, camera, glove)
            session.update_pose_phone_control({"phone_control": None}, ready, camera, glove)
            self.assertIsNone(receive(3, 112.2, 50), "Pose page closed")
            state = session.update_pose_phone_control(arm, ready, camera, {"state": "disconnected"})
            self.assertEqual(state["state"], "waiting")
            self.assertIsNone(receive(4, 112.3, 50))
            with session.operation:
                state = session.update_pose_phone_control(arm, ready, camera, glove)
                self.assertEqual(state["state"], "waiting")
            state = session.update_pose_phone_control({"phone_control": {"hand": "right", "poses": []}},
                                                       ready, camera, glove)
            self.assertEqual(state["state"], "error")
            self.assertIsNone(receive(5, 112.4, 50))


class LivePreviewTests(unittest.TestCase):
    def test_fresh_raw_preview_survives_slow_tracking_and_options_changes(self):
        with tempfile.TemporaryDirectory() as directory, patch("iphone_coil_check.time.monotonic", return_value=100):
            session = Session(Path(directory) / "settings.json")
            session.worker = object()
            session.phase = "live"
            session.latest = (98, None, {}, "old hand overlay", True)
            raw = DepthFrame(None, None, None, received_at=100)
            session.camera_sample = CameraSample(raw, raw_preview="fresh camera preview")

            for side in ("left", "right", "left"):
                result = session.requested({"hand": side})
                self.assertEqual(result["state"], "live")
                self.assertEqual(result["glove_hand"], side)
                self.assertEqual(result["preview"], "fresh camera preview")
                self.assertFalse(result["glove_tracked"])
            self.assertEqual(session.requested({"shutter": False})["glove_hand"], "left")


if __name__ == "__main__":
    unittest.main()
