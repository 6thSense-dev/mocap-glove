import threading
import time
import unittest
from unittest.mock import patch

from iphone_tdk import TdkReading, TimedTdkCapture
from live_coil_glove import LiveGlove


class FakeGlove:
    identity = {"port": "test", "profiles": {"1": "receiver"}}

    def __init__(self):
        self.starts = []
        self.started = threading.Event()
        self.finish = threading.Event()
        self.finish.set()
        self.closed = threading.Event()
        self.failure = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.closed.set()

    def capture_timed(self):
        started = time.monotonic()
        self.starts.append(started)
        self.started.set()
        if not self.finish.wait(2):
            raise RuntimeError("Test capture did not finish.")
        if self.failure is not None:
            raise RuntimeError(self.failure)
        return TimedTdkCapture({1: TdkReading(62.5, 0.0625)}, (started, time.monotonic()))


class LiveGloveTests(unittest.TestCase):
    def setUp(self):
        self.operation = threading.Lock()
        self.live = LiveGlove(self.operation)
        self.glove = FakeGlove()
        factory = patch("live_coil_glove.GloveCapture", return_value=self.glove)
        self.factory = factory.start()
        self.addCleanup(factory.stop)
        self.addCleanup(self.stop)

    def stop(self):
        self.live.stop()
        self.glove.finish.set()
        self.wait_until(lambda: self.live.state()["state"] in ("off", "unavailable"))

    def wait_until(self, check):
        deadline = time.monotonic() + 2
        while not check():
            self.assertLess(time.monotonic(), deadline, "Live glove worker timed out.")
            time.sleep(0.005)

    def test_one_session_preserves_raw_capture_and_limits_cadence(self):
        self.assertEqual(self.live.heartbeat()["state"], "off")
        self.factory.assert_not_called()
        self.live.start()
        self.wait_until(lambda: len(self.glove.starts) >= 2 and self.live.reading() is not None)
        self.assertEqual(self.live.start()["state"], "live")
        self.factory.assert_called_once()
        self.assertTrue(self.operation.locked())
        recent = self.live.recent()
        self.assertGreaterEqual(len(recent), 2)
        reading = recent[-1]
        self.assertEqual(reading.identity, FakeGlove.identity)
        self.assertEqual(reading.capture.readings[1], TdkReading(62.5, 0.0625))
        self.assertGreaterEqual(self.glove.starts[1] - self.glove.starts[0], 0.19)
        self.stop()
        self.assertTrue(self.glove.closed.is_set())
        self.assertFalse(self.operation.locked())
        self.assertIsNone(self.live.reading())
        self.assertEqual(self.live.recent(), ())

    def test_stop_while_reading_prevents_a_second_cycle(self):
        self.glove.finish.clear()
        self.live.start()
        self.assertTrue(self.glove.started.wait(1))
        self.assertEqual(self.live.stop()["state"], "stopping")
        self.assertIsNone(self.live.reading())
        self.assertEqual(self.live.start()["state"], "stopping")
        self.assertTrue(self.operation.locked())
        self.stop()
        self.assertEqual(len(self.glove.starts), 1)
        self.factory.assert_called_once()

    def test_lost_viewer_closes_the_session(self):
        with patch("live_coil_glove.VIEWER_TIMEOUT_SECONDS", 0.045):
            self.live.start()
            self.assertTrue(self.glove.closed.wait(1))
            self.wait_until(lambda: self.live.state()["state"] == "off")
        self.assertIsNone(self.live.reading())
        self.assertFalse(self.operation.locked())
        self.assertEqual(self.live.heartbeat()["state"], "off")
        self.factory.assert_called_once()

    def test_active_capture_conflict_and_disconnection(self):
        with self.operation:
            self.assertEqual(self.live.start()["state"], "unavailable")
        self.factory.assert_not_called()
        self.glove.failure = "Hub disconnected."
        self.live.start()
        self.wait_until(lambda: self.live.state()["state"] == "unavailable")
        self.assertEqual(self.live.state()["message"], "Hub disconnected.")
        self.assertTrue(self.glove.closed.is_set())
        self.assertFalse(self.operation.locked())
        self.assertEqual(self.live.heartbeat()["state"], "unavailable")
        self.factory.assert_called_once()


if __name__ == "__main__":
    unittest.main()
