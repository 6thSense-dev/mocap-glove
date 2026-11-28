from dataclasses import replace
import unittest

import numpy as np

from hybrid_coil_tracking import HybridCoilTracker, _assign_detections
from independent_receiver_detection import ReceiverDetection
from iphone_coil_geometry import LANDMARK_PREFIX
import test_coil_visual_model


class HybridCoilTrackingTests(unittest.TestCase):
    centres = ((620, 490), (166, 350), (325, 281), (470, 243), (627, 275), (783, 324))

    def setUp(self):
        self.fixture = test_coil_visual_model.VisualModelTests()
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)
        self.tracker = HybridCoilTracker()

    def scene(self, time, shift=(0, 0), angle=0, distance=.24, hidden=()):
        frame = replace(self.fixture.frame(1024, 768, distance), received_at=time)
        landmarks, visible = {}, {}
        for port, (px, py) in enumerate(self.centres):
            x, y = px + shift[0], py + shift[1]
            if port not in hidden:
                self.fixture.draw(frame, port, (x, y), angle)
                visible[port] = (x, y)
            if port:
                prefix = LANDMARK_PREFIX[port]
                landmarks[prefix + 'Tip'] = (x, y - 25, .96)
                landmarks[prefix + ('IP' if port == 1 else 'DIP')] = (x, y + 28, .93)
        return frame, landmarks, visible

    def check_matches(self, found, expected):
        self.assertEqual(set(found), set(expected))
        for port, match in found.items():
            np.testing.assert_allclose((match.x * 1023, match.y * 767), expected[port], atol=4)

    def test_visible_parts_follow_motion_and_reappear_after_occlusion(self):
        frame, landmarks, expected = self.scene(1)
        self.check_matches(self.tracker.seed(frame, landmarks, expected), expected)
        for time, shift, angle, distance, hidden in (
            (1.1, (10, 8), 3, .24, ()),
            (1.2, (18, 17), 10, .24, ()),
            (1.3, (22, 28), 20, .24, ()),
            (1.4, (35, 37), 24, .25, (2,)),
            (1.5, (33, 33), 19, .25, ()),
        ):
            frame, landmarks, expected = self.scene(time, shift, angle, distance, hidden)
            self.check_matches(self.tracker.track(frame, landmarks, learn=True), expected)

    def test_accepts_new_ports_and_requires_current_depth_and_finger_identity(self):
        frame, landmarks, expected = self.scene(1)
        self.tracker.seed(frame, landmarks, {port: expected[port] for port in (0, 1, 2)})
        self.assertEqual(self.tracker.seeded_ports(), (0, 1, 2))
        frame, landmarks, expected = self.scene(1.2, (10, 0))
        found = self.tracker.track(frame, landmarks)
        found.update(self.tracker.add_seeds(frame, landmarks, expected))
        self.check_matches(found, expected)

        frame, landmarks, expected = self.scene(1.4, (18, 0))
        x, y = expected[3]
        frame.depth_m[y - 18:y + 18, x - 18:x + 18] = np.nan
        predictions = {3: (*expected[3], .97), 5: (*expected[1], .99)}
        self.tracker.set_detector(lambda *_: predictions)
        expected.pop(3)
        self.check_matches(self.tracker.track(frame, landmarks), expected)

    def test_known_receivers_survive_missing_and_misplaced_hand_landmarks(self):
        frame, _, expected = self.scene(1.)
        self.tracker.seed(frame, {}, expected, tagged_ports=expected)
        for index in range(1, 27):
            hidden = (2,) if 12 <= index <= 17 else ()
            frame, landmarks, expected = self.scene(1. + .10 * index, (index, index // 2), hidden=hidden)
            misleading = {key: (x + 80, y - 60, confidence) for key, (x, y, confidence) in landmarks.items()}
            found = self.tracker.track(frame, misleading if index > 15 else {})
            if index == 18:
                # A whole-glove match can re-anchor the missing board on its return.
                found.update(self.tracker.add_seeds(frame, {}, expected, tagged_ports=expected))
            self.check_matches(found, expected)

    def test_global_reseed_cannot_move_a_live_track_or_swap_a_recent_missing_receiver(self):
        frame, _, expected = self.scene(1.)
        self.tracker.seed(frame, {}, expected, tagged_ports=expected)
        frame, _, expected = self.scene(1.1, hidden=(2,))
        self.check_matches(self.tracker.track(frame, {}), expected)
        candidates = {1: (550., 590.), 2: expected[4]}
        self.assertEqual(self.tracker.add_seeds(frame, {}, candidates, tagged_ports=candidates), {})
        self.check_matches(self.tracker.track(frame, {}), expected)

    def test_visible_tracked_receiver_without_depth_stays_image_only_until_depth_returns(self):
        frame, _, expected = self.scene(1.)
        self.tracker.seed(frame, {}, expected, tagged_ports=expected)
        frame, _, expected = self.scene(1.1, (2, 3))
        x, y = expected[1]
        frame.depth_m[y - 36:y + 37, x - 36:x + 37] = np.nan
        found = self.tracker.track(frame, {})
        self.assertIsNone(found[1].point_mm)
        np.testing.assert_allclose((found[1].x * 1023, found[1].y * 767), (x, y), atol=3.)
        frame, _, expected = self.scene(1.2, (4, 4))
        self.assertIsNotNone(self.tracker.track(frame, {})[1].point_mm)

    def test_reacquires_an_independent_board_far_from_its_old_position_without_premo(self):
        frame, _, expected = self.scene(1.)
        self.tracker.seed(frame, {}, expected, tagged_ports=expected)
        frame, _, expected = self.scene(2.8, hidden=(0, 1))
        xy = (self.centres[1][0] + 93, self.centres[1][1] + 54)
        self.fixture.draw(frame, 1, xy, 29)
        found = self.tracker.track(frame, {})
        self.assertNotIn(0, found)
        self.assertNotIn(1, found)
        observed = self.tracker.apply_recognition(frame, (ReceiverDetection(*xy, 46, .97),))
        self.assertIsNotNone(observed[1].point_mm)
        np.testing.assert_allclose((observed[1].x * 1023, observed[1].y * 767), xy, atol=1.)

    def test_identity_uses_its_appearance_to_break_a_close_recovery_tie(self):
        hints = {5: ((600, 330), 40)}
        detections = (ReceiverDetection(570, 400, 40, .97), ReceiverDetection(635, 398, 40, .99))
        self.assertEqual(_assign_detections(hints, detections, {}, np.zeros((1, 2))), {})
        self.assertEqual(_assign_detections(hints, detections, {}, np.array([[.92, .26]])), {5: 0})

    def test_complete_hardware_match_can_correct_shifted_receiver_labels(self):
        frame, _, expected = self.scene(1.)
        shifted = {port: expected[port] for port in range(4)}
        shifted[4] = expected[5]
        self.tracker.seed(frame, {}, shifted, tagged_ports=shifted.keys())
        frame, _, expected = self.scene(1.1, (2, 3))
        self.tracker.track(frame, {})
        found = self.tracker.reidentify_receivers(frame, {p: xy for p, xy in expected.items() if p})
        self.check_matches(found, expected)


if __name__ == '__main__':
    unittest.main()
