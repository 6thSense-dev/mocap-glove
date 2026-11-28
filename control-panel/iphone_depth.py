"""Validate and align paired iPhone color and metric depth frames."""

from dataclasses import dataclass, replace

import cv2
import numpy as np


class IPhoneDepthError(RuntimeError):
    """A capture problem with a message suitable for the preview."""


@dataclass(frozen=True)
class PhoneShutter:
    origin: str
    sequence: int
    age_ms: int | None


@dataclass(frozen=True)
class DepthFrame:
    rgb: np.ndarray
    depth_m: np.ndarray
    K: np.ndarray
    confidence: np.ndarray | None = None
    received_at: float | None = None
    lens_correction: dict | None = None
    color_jpeg: bytes | None = None
    # Mac monotonic times of the request and the start of the phone response.
    capture_window: tuple[float, float] | None = None
    shutter: PhoneShutter | None = None
    native_depth_m: np.ndarray | None = None
    native_confidence: np.ndarray | None = None


def _align_depth(frame):
    if frame.rgb.ndim != 3 or frame.rgb.shape[2] != 3 or frame.rgb.dtype != np.uint8:
        raise IPhoneDepthError("The iPhone sent an unsupported color image.")
    height, width = frame.rgb.shape[:2]
    if not width or not height or frame.depth_m.ndim != 2 or not frame.depth_m.size:
        raise IPhoneDepthError("The iPhone did not send a color and depth pair.")
    depth_height, depth_width = frame.depth_m.shape
    if abs(width / height - depth_width / depth_height) > 0.02:
        raise IPhoneDepthError("The iPhone color and depth image sizes do not line up.")
    fx, fy = frame.K[0, 0], frame.K[1, 1]
    cx, cy = frame.K[:2, 2]
    if not np.all(np.isfinite(frame.K)) or not (
        fx > 0 and fy > 0 and 0 <= cx < width and 0 <= cy < height
    ):
        raise IPhoneDepthError("The iPhone did not provide valid camera calibration.")

    # TrueDepth registers the two images in the same field of view. Use
    # nearest-neighbor sampling to preserve values at depth discontinuities.
    depth = frame.depth_m.astype(np.float32, copy=False)
    depth = np.where(np.isfinite(depth) & (depth > 0), depth, np.float32(np.nan))
    native_depth = depth
    if depth.shape != (height, width):
        depth = cv2.resize(depth, (width, height), interpolation=cv2.INTER_NEAREST_EXACT)
    confidence = frame.confidence
    native_confidence = None
    if confidence is not None and confidence.size:
        if confidence.shape != (depth_height, depth_width):
            raise IPhoneDepthError("The iPhone depth confidence map does not match the depth image.")
        native_confidence = confidence
        if confidence.shape != (height, width):
            confidence = cv2.resize(confidence, (width, height), interpolation=cv2.INTER_NEAREST_EXACT)
    else:
        confidence = None
    return replace(frame, depth_m=depth, confidence=confidence,
                   native_depth_m=native_depth, native_confidence=native_confidence)
