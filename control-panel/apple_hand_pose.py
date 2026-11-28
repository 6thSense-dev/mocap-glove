"""Run Apple's built-in 2D hand model on RGB images received by the Mac."""

import base64
from dataclasses import dataclass
from functools import lru_cache
import json
import os
from pathlib import Path
import select
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Lock
import time

import cv2
import numpy as np


_SOURCE = Path(__file__).with_name("vision_hand_pose.swift")
_BUILD_LOCK = Lock()


@dataclass(frozen=True)
class HandCandidate:
    landmarks: dict[str, tuple[float, float, float]]
    chirality: str


@lru_cache(maxsize=1)
def _build_helper():
    # Keep the temporary directory alive for the lifetime of this process.
    directory = TemporaryDirectory(prefix="mocap-apple-vision-")
    executable = Path(directory.name) / "vision-hand-pose"
    try:
        subprocess.run(
            ["/usr/bin/xcrun", "swiftc", "-O", str(_SOURCE), "-o", str(executable)],
            check=True,
            capture_output=True,
            timeout=50,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        directory.cleanup()
        raise RuntimeError(
            "Could not start Apple Vision. Check that the Mac's Xcode Command Line Tools are installed."
        ) from exc
    return directory, executable


class AppleHandPose:
    """Persistent Apple Vision adapter. Results are (pixel x, pixel y, confidence)."""

    def __init__(self, response_timeout: float = 5.0):
        self._response_timeout = response_timeout
        self._lock = Lock()
        self._executable = None
        self._process = None

    def __enter__(self):
        if sys.platform != "darwin":
            raise RuntimeError("Apple Vision requires a Mac.")
        with _BUILD_LOCK:
            _, self._executable = _build_helper()
        return self

    def __exit__(self, *_):
        self.close()

    def close(self):
        with self._lock:
            self._shutdown()
            self._executable = None

    def _shutdown(self):
        process, self._process = self._process, None
        if process is None:
            return
        process.stdin.close()
        process.stdout.close()
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=0.75)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=0.75)

    def _start(self):
        if self._executable is None:
            raise RuntimeError("Start the Apple Vision preview before tracking a frame.")
        self._process = subprocess.Popen(
            [str(self._executable)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            bufsize=0,
        )
        os.set_blocking(self._process.stdin.fileno(), False)
        os.set_blocking(self._process.stdout.fileno(), False)

    def _exchange(self, payload: bytes):
        process = self._process
        source = process.stdin.fileno()
        result = process.stdout.fileno()
        deadline = time.monotonic() + self._response_timeout
        pending = memoryview(payload)
        while pending:
            _, writable, _ = select.select([], [source], [], max(0, deadline - time.monotonic()))
            if not writable:
                raise TimeoutError()
            try:
                pending = pending[os.write(source, pending):]
            except BlockingIOError:
                continue

        reply = bytearray()
        while True:
            readable, _, _ = select.select([result], [], [], max(0, deadline - time.monotonic()))
            if not readable:
                raise TimeoutError()
            try:
                piece = os.read(result, 4096)
            except BlockingIOError:
                continue
            if not piece or len(reply) + len(piece) > 65_536:
                raise ValueError("Incomplete Apple Vision response")
            reply.extend(piece)
            if piece.endswith(b"\n"):
                return json.loads(reply)

    def detect(self, rgb: np.ndarray, *, jpeg: bytes | None = None) -> dict[str, tuple[float, float, float]]:
        """Return the first detected hand's landmarks for single-hand callers."""
        candidates = self.detect_hands(rgb, jpeg=jpeg)
        return candidates[0].landmarks if candidates else {}

    def detect_hands(self, rgb: np.ndarray, *, jpeg: bytes | None = None) -> list[HandCandidate]:
        """Track up to two hands, reusing the original JPEG when available."""
        if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8 or rgb.size == 0:
            raise ValueError("Apple Vision needs an RGB camera image.")
        height, width, _ = rgb.shape
        encoded = jpeg
        if encoded is None:
            bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            ok, encoded = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 92])
            if not ok:
                raise RuntimeError("Could not prepare the iPhone frame for Apple Vision.")

        with self._lock:
            try:
                if self._process is None:
                    self._start()
                response = self._exchange(base64.b64encode(encoded) + b"\n")
            except TimeoutError as exc:
                self._shutdown()
                raise RuntimeError("Apple Vision took too long to track a frame. Trying the next frame may help.") from exc
            except (OSError, ValueError) as exc:
                self._shutdown()
                raise RuntimeError("Apple Vision stopped responding to the preview.") from exc

        if "error" in response:
            raise RuntimeError(response["error"])
        # Vision uses a lower-left normalized origin. Match the RGB and depth arrays.
        candidates = []
        for hand in response["hands"]:
            landmarks = {
                name: (x * width, (1.0 - y) * height, confidence)
                for name, (x, y, confidence) in hand["landmarks"].items()
                if 0 <= x < 1 and 0 < y <= 1 and 0 <= confidence <= 1
            }
            if landmarks:
                candidates.append(HandCandidate(landmarks, hand["chirality"]))
        return candidates
