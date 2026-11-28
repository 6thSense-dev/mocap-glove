from collections import defaultdict
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from guided_coil_setup import GuidedCoilSetup, TARGETS


class ReferenceBank:
    def __init__(self):
        self.views = defaultdict(list)

    def counts(self):
        return {str(port): len(self.views[port]) for port in TARGETS}

    def reference_images(self, port):
        return tuple(self.views[port])

    def teach_view(self, port, view):
        self.views[port].append(view.image)


class GuidedSetupTests(unittest.TestCase):
    def setUp(self):
        self.model = ReferenceBank()
        self.guide = GuidedCoilSetup(self.model)
        self.guide.start("left")
        self.now = 10.0
        random = np.random.default_rng(16)
        self.pattern = random.integers(25, 220, (144, 144), dtype=np.uint8)

    def feed(self, depth, *, count=7, finger=None):
        view = SimpleNamespace(image=self.pattern, depth_mm=depth)
        with patch("guided_coil_setup.reference_view", return_value=view) as extract, \
                patch("guided_coil_setup.finger_at_center", return_value=finger):
            if depth is None:
                extract.side_effect = ValueError("No depth")
            for _ in range(count):
                self.now += 0.1
                self.guide.advance(SimpleNamespace(received_at=self.now), {"landmark": True})

    def test_one_start_collects_all_targets_and_transitions_to_tracking(self):
        self.feed(260)
        self.assertEqual(self.model.counts()["0"], 0, "A stationary initial view should not start teaching")
        self.feed(220)
        self.assertEqual(self.model.counts()["0"], 1)
        self.feed(220, count=12)
        self.assertEqual(self.guide.status()["state"], "changing_angle")
        self.feed(245)
        self.assertEqual(self.model.counts()["0"], 2)

        for port in range(1, 6):
            self.feed(245)
            self.assertEqual(self.guide.status()["state"], "moving")
            self.feed(None, count=4)
            self.feed(220, finger=2 if port == 1 else 1)
            self.assertEqual(self.model.counts()[str(port)], 0, "A confident wrong fingertip must block a save")
            self.feed(220, finger=port)
            self.feed(245, finger=port)
            self.assertEqual(self.model.counts()[str(port)], 2)

        self.assertEqual(self.guide.status()["state"], "widening")
        self.assertEqual(self.guide.status()["progress"], 1)
        match = SimpleNamespace(point_mm=np.zeros(3))
        self.guide.observe_wide_view(SimpleNamespace(received_at=4, matches={0: match, 1: match}))
        self.assertEqual(self.guide.status()["state"], "widening")
        self.guide.observe_wide_view(SimpleNamespace(received_at=self.now + 1, matches={0: match, 1: match}))
        self.assertEqual(self.guide.status()["state"], "done")

    def test_cancel_and_camera_pause_keep_saved_views(self):
        self.feed(None, count=1)
        self.feed(205)
        self.assertEqual(self.guide.status(camera_live=False)["state"], "paused")
        self.guide.cancel()
        self.assertEqual(self.model.counts()["0"], 1)
        self.assertEqual(self.guide.start("left")["view"], 2)


if __name__ == "__main__":
    unittest.main()
