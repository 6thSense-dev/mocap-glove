from dataclasses import replace
import time
import unittest
from unittest.mock import patch

import cv2

from coil_clip import ClipCoils
import test_coil_visual_model


class PhotoMatches:
    ready = True

    def __init__(self):
        self.points = {}

    def match(self, frame, *, premo=None):
        return self.points


class CoilScanTests(unittest.TestCase):
    def setUp(self):
        self.fixture = test_coil_visual_model.VisualModelTests()
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)
        self.photos = PhotoMatches()
        self.scan = ClipCoils(photos=self.photos)
        self.scan.start("right")

    def frame(self, timestamp, *, receiver=False, source=False, wrist=False):
        frame = replace(self.fixture.frame(1024, 768, 0.24), received_at=timestamp)
        joints = {}
        if receiver:
            self.fixture.draw(frame, 1, (200, 350))
            joints.update(thumbTip=(200, 325, .96), thumbIP=(200, 378, .93))
        if source:
            self.fixture.draw(frame, 0, (620, 490))
        if wrist:
            joints["wrist"] = (620, 490, .95)
        return frame, joints

    def test_landmarks_and_board_shaped_objects_are_not_glove_identity(self):
        for index in range(37):
            frame, joints = self.frame(30 + 0.8 * index, receiver=True, source=True, wrist=True)
            self.scan.process(frame, joints, "right")
            if index == 1:
                status = self.scan.status("right")
                self.assertEqual(status["visible_ports"], ())
                self.assertFalse(status["can_anchor_premo"])
                self.assertIn("coil housings", status["message"])
        self.assertEqual(self.scan.status("right")["state"], "retry")

    def test_starts_with_photo_verified_parts_without_apple_landmarks(self):
        self.photos.points = {0: (620, 490), 1: (200, 350)}
        for timestamp in (20., 20.38, 20.76, 21.14, 21.52):
            frame, _ = self.frame(timestamp, receiver=True, source=True)
            self.scan.process(frame, {}, "right")
        status = self.scan.status("right")
        self.assertEqual(status["state"], "recording")
        self.assertEqual(status["visible_ports"], (0, 1))

    def test_loose_tags_do_not_override_the_prototype_photo_match(self):
        self.photos.points = {1: (200, 350)}
        frame, _ = self.frame(20, receiver=True)
        with patch("coil_clip.verified_tag_centres", return_value={1: (550, 400), 4: (560, 410)}):
            self.assertEqual(self.scan._confirmed_hardware(frame), self.photos.points)

    def test_premo_rgb_reports_the_marker_without_creating_a_depth_reading(self):
        frame, _ = self.frame(20.)
        frame.rgb.fill(35)
        frame.rgb[440:540, 570:670] = (225, 216, 190)
        cv2.circle(frame.rgb, (620, 490), 5, (70, 125, 218), -1)
        frame.depth_m.fill(float('nan'))
        matches = {}
        self.scan._refresh_premo(self.scan._scan.tracker, frame, matches)
        self.assertAlmostEqual(matches[0].x * 1023, 620, delta=2)
        self.assertAlmostEqual(matches[0].y * 767, 490, delta=2)
        self.assertIsNone(matches[0].point_mm)

    def test_one_premo_click_starts_with_one_receiver_and_checks_view_token(self):
        self.photos.points = {1: (200, 350)}
        now = time.monotonic()
        for i in range(7):
            frame, joints = self.frame(now - 3.9 + 0.6 * i, receiver=True, source=True)
            self.scan.process(frame, joints, "right")
        self.assertTrue(self.scan.status("right")["can_anchor_premo"])
        with self.assertRaisesRegex(ValueError, "picture changed"):
            self.scan.anchor("right", now - 10, 620 / 1023, 490 / 767)
        self.scan.anchor("right", frame.received_at, 620 / 1023, 490 / 767)
        frame, joints = self.frame(now, receiver=True, source=True)
        self.scan.process(frame, joints, "right")
        self.assertEqual(self.scan.status("right")["state"], "recording")
