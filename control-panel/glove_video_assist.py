"""Reidentify known receiver points in video without blocking the RGB-D loop."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np

from coil_visual_model import DEFAULT_WIDTH_MM
from hybrid_coil_tracking import _anchors, _flows, _tracking_image
from iphone_coil_geometry import depth_point


MAX_KEYFRAME_AGE = 0.75


@dataclass(frozen=True)
class _Keyframe:
    frame: object
    ports: tuple[int, ...]
    points: np.ndarray
    confidence: np.ndarray


class VideoReceiverAssist:
    """Use learned point tracks as search hints. The current frame verifies each hint."""

    def __init__(self, backend):
        self.backend = backend
        self._worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="receiver-video")
        self._job = None
        self._generation = 0
        self._failed = False
        self.reset()

    def reset(self):
        self._generation += 1
        self._ports = ()
        self._view = None
        self._latest = None
        self._done = set()
        self._camera_at = None

    def available(self):
        return not self._failed and self.backend.available()

    def observe(self, frame, matches):
        timestamp = frame.received_at
        if timestamp is None or timestamp == self._camera_at:
            return
        gap = self._camera_at is not None and timestamp - self._camera_at > 1.6
        self._camera_at = timestamp
        if self._job is not None:
            if not self._job.done():
                return
            try:
                generation, result = self._job.result()
                if generation == self._generation and result is not None:
                    self._latest = result
                    self._done.clear()
            except (ImportError, OSError, RuntimeError, ValueError) as error:
                print(f"Receiver video recovery unavailable: {error}", flush=True)
                self._failed = True
            finally:
                self._job = None
        if not self.available():
            return
        h, w = frame.rgb.shape[:2]
        anchors = {port: (found.x * (w - 1), found.y * (h - 1)) for port, found in matches.items()
                   if port and found.point_mm is not None}
        dimensions_changed = self._view is not None and self._view[4:] != (w, h)
        if dimensions_changed or gap and set(self._ports) <= anchors.keys():
            self.reset()
            self._camera_at = timestamp
        initial = not self._ports or self._should_reseed(anchors)
        if initial:
            if not anchors:
                return
            self._ports = tuple(sorted(anchors))
            points = np.asarray([anchors[port] for port in self._ports], dtype=np.float32)
            self._view = _crop_window(points, w, h)
            self._latest = None
        else:
            points = None
        self._job = self._worker.submit(self._run, self._generation, frame, self._ports, self._view, points)

    def _should_reseed(self, anchors):
        if not set(self._ports) <= anchors.keys():
            return False
        if len(anchors) > len(self._ports):
            return True
        x0, y0, x1, y1, w, h = self._view
        left, top = x0 + (15 if x0 else 0), y0 + (15 if y0 else 0)
        right, bottom = x1 - (15 if x1 < w else 0), y1 - (15 if y1 < h else 0)
        return any(not (left <= x < right and top <= y < bottom) for x, y in anchors.values())

    def _run(self, generation, frame, ports, view, points):
        x0, y0, x1, y1, _, _ = view
        rgb = np.ascontiguousarray(frame.rgb[y0:y1, x0:x1])
        offset = np.asarray((x0, y0), dtype=np.float32)
        if points is not None:
            self.backend.reset(rgb, points - offset)
            return generation, None
        predicted, confidence = self.backend.step(rgb)
        return generation, _Keyframe(frame, ports, np.asarray(predicted) + offset, np.asarray(confidence))

    def hints(self, frame, matches):
        result = self._latest
        stamp = frame.received_at
        if (result is None or stamp is None or frame.rgb.shape != result.frame.rgb.shape
                or not 0 <= stamp - result.frame.received_at <= MAX_KEYFRAME_AGE):
            return {}
        proposed = {}
        focal = np.sqrt(frame.K[0, 0] * frame.K[1, 1])
        for port, pixel, confidence in zip(result.ports, result.points, result.confidence):
            if port in matches or port in self._done or not confidence >= 0.88 or not np.isfinite(pixel).all():
                continue
            depth = depth_point(result.frame, (*pixel, 1.0))
            if depth is not None:
                proposed[port] = pixel, float(DEFAULT_WIDTH_MM[port] * focal / depth[2])
        if not proposed:
            return {}
        self._done.update(proposed)
        previous, scale = _tracking_image(result.frame.rgb)
        current, _ = _tracking_image(frame.rgb)
        points = {}
        for port, (pixel, width) in proposed.items():
            features = _anchors(previous, pixel * scale, width * scale.mean() * 1.32)
            if features is not None and len(features) >= 5:
                points[port] = features
        flow = _flows(previous, current, points)
        verified = {}
        for port, (pixel, width) in proposed.items():
            transform = flow.get(port)
            if transform is None:
                if stamp - result.frame.received_at <= 0.38:
                    verified[port] = (tuple(map(float, pixel)), width)
                continue
            projected = (transform[:, :2] @ (pixel * scale) + transform[:, 2]) / scale
            if np.linalg.norm(projected - pixel) <= 2.5 * width:
                verified[port] = (tuple(map(float, projected)), width)
        return verified


def _crop_window(points, width, height):
    low, high = points.min(axis=0), points.max(axis=0)
    pad = max(48.0, 0.30 * np.max(high - low), 0.18 * min(width, height))
    left, top = np.maximum(0, np.floor(low - pad)).astype(int)
    right, bottom = np.minimum((width, height), np.ceil(high + pad)).astype(int)
    return int(left), int(top), int(right), int(bottom), width, height
