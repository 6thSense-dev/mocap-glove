"""Read fresh timed inductor cycles for an explicitly started live view."""

from collections import deque
from dataclasses import dataclass
import threading
import time

from iphone_tdk import GloveCapture, TimedTdkCapture


CAPTURE_INTERVAL_SECONDS = 0.20
VIEWER_TIMEOUT_SECONDS = 4.0
READING_MAX_AGE_SECONDS = 1.0

_OFF = "Live inductor readings are off."
_CAPTURE_ERRORS = (OSError, RuntimeError, ValueError, KeyError)


@dataclass(frozen=True)
class LiveGloveReading:
    capture: TimedTdkCapture
    identity: dict


class LiveGlove:
    """Keep one glove connection open only while the live viewer is active."""

    def __init__(self, operation=None):
        self._operation = operation if operation is not None else threading.Lock()
        self._lock = threading.Lock()
        self._worker = None
        self._stop = threading.Event()
        self._deadline = 0.0
        self._phase = "off"
        self._message = _OFF
        self._readings = deque(maxlen=6)

    def start(self):
        with self._lock:
            if self._worker is not None:
                self._active_locked(time.monotonic())
                return self._status_locked()
            if not self._operation.acquire(blocking=False):
                self._phase, self._message = "unavailable", "Another glove capture is in progress."
                return self._status_locked()

            self._deadline = time.monotonic() + VIEWER_TIMEOUT_SECONDS
            self._stop.clear()
            self._phase, self._message = "connecting", "Connecting to the glove and checking the receivers."
            self._worker = threading.Thread(target=self._run, name="live-inductors", daemon=True)
            try:
                self._worker.start()
            except RuntimeError:
                self._worker = None
                self._operation.release()
                self._phase, self._message = "unavailable", "Could not start live inductor readings."
            return self._status_locked()

    def stop(self):
        with self._lock:
            if self._worker is not None and not self._stop.is_set():
                self._stop_locked("Stopping live inductor readings.")
            return self._status_locked()

    def heartbeat(self):
        with self._lock:
            now = time.monotonic()
            if self._active_locked(now):
                self._deadline = now + VIEWER_TIMEOUT_SECONDS
            return self._status_locked()

    def state(self):
        with self._lock:
            self._active_locked(time.monotonic())
            return self._status_locked()

    def reading(self):
        readings = self.recent()
        return readings[-1] if readings else None

    def recent(self):
        with self._lock:
            now = time.monotonic()
            if not self._active_locked(now):
                return ()
            return tuple(reading for reading in self._readings
                         if now - reading.capture.window[1] < READING_MAX_AGE_SECONDS)

    def _status_locked(self):
        return {"state": self._phase, "message": self._message}

    def _active_locked(self, now):
        if self._worker is None or self._stop.is_set():
            return False
        if now >= self._deadline:
            self._stop_locked("Stopping live inductor readings after the viewer disconnected.")
            return False
        return True

    def _stop_locked(self, message):
        self._phase, self._message = "stopping", message
        self._readings.clear()
        self._stop.set()

    def _run(self):
        error = None
        try:
            with self._lock:
                if not self._active_locked(time.monotonic()):
                    return
            with GloveCapture() as glove:
                try:
                    self._capture_loop(glove)
                except _CAPTURE_ERRORS as exc:
                    error = exc
                # Exit normally so GloveCapture can report a failed shutdown.
        except _CAPTURE_ERRORS as exc:
            error = exc
        finally:
            with self._lock:
                self._readings.clear()
                if error is None:
                    self._phase, self._message = "off", _OFF
                else:
                    self._phase = "unavailable"
                    self._message = str(error) or "Live inductor readings stopped after a connection error."
                self._operation.release()
                self._worker = None

    def _capture_loop(self, glove):
        while True:
            with self._lock:
                started = time.monotonic()
                if not self._active_locked(started):
                    return
            capture = glove.capture_timed()
            with self._lock:
                now = time.monotonic()
                if not self._active_locked(now):
                    return
                self._readings.append(LiveGloveReading(capture, glove.identity))
                self._phase, self._message = "live", "Live inductor readings."
                wake_at = min(started + CAPTURE_INTERVAL_SECONDS, self._deadline)
            self._stop.wait(max(0.0, wake_at - now))
