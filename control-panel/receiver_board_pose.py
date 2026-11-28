"""Estimate a thumb coil image point from its rigid carrier for display only."""

from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np


_MIN_FEATURES = 7
_MAX_AGE_SECONDS = 1.4
_MAX_FRAME_GAP_SECONDS = .25
_PATCH_OFFSETS = np.stack(np.meshgrid(np.arange(-5, 6), np.arange(-5, 6)), axis=-1).astype(np.float32)
_METAL_KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))


def _patches(gray, points, offsets):
    patches = points[:, None, None, :] + offsets
    samples = cv2.remap(gray, patches[..., 0].reshape(-1, 11), patches[..., 1].reshape(-1, 11),
                        cv2.INTER_LINEAR)
    samples = samples.reshape(len(points), -1).astype(np.float32)
    samples -= samples.mean(axis=1, keepdims=True)
    strength = np.linalg.norm(samples, axis=1, keepdims=True)
    return samples / np.maximum(strength, 1), strength.ravel()


@dataclass
class _CarrierTrack:
    anchor: int
    stamp: float
    center: np.ndarray
    width: float
    reference: np.ndarray
    patches: np.ndarray
    previous: np.ndarray
    gray: np.ndarray
    last_stamp: float

    @classmethod
    def start(cls, index, stamp, gray, center, width):
        rows, cols = gray.shape
        reach = 1.60 * width
        left, top = np.maximum(0, np.floor(center - reach)).astype(int)
        right, bottom = np.minimum([cols, rows], np.ceil(center + reach)).astype(int)
        crop = gray[top:bottom, left:right]
        if min(crop.shape) <= 16:
            return None
        # Prefer distinct small bright features from the populated carrier, such
        # as solder contacts and component lands. A matte cloth seam has weak
        # evidence and the smooth table contributes very few such corners.
        highlights = cv2.morphologyEx(crop, cv2.MORPH_TOPHAT, _METAL_KERNEL)
        high_contrast = cv2.dilate(((highlights >= 30) & (crop >= 112)).astype(np.uint8),
                                  np.ones((5, 5), np.uint8))
        yy, xx = np.ogrid[top:bottom, left:right]
        distance = np.hypot(xx - center[0], yy - center[1])
        mask = high_contrast * (distance <= reach)
        corners = cv2.goodFeaturesToTrack(crop, maxCorners=100, qualityLevel=.017,
                                          minDistance=4, mask=mask.astype(np.uint8), blockSize=5)
        if corners is None or len(corners) < _MIN_FEATURES:
            return None
        points = corners.reshape(-1, 2) + np.float32([left, top])
        patches, strength = _patches(gray, points, _PATCH_OFFSETS)
        keep = strength >= 125
        if np.count_nonzero(keep) < _MIN_FEATURES:
            return None
        return cls(index, stamp, center, width, points[keep], patches[keep], points[keep], gray, stamp)

    def advance(self, gray, stamp):
        if (gray.shape != self.gray.shape or abs(stamp - self.stamp) > _MAX_AGE_SECONDS
                or not 0 < abs(stamp - self.last_stamp) <= _MAX_FRAME_GAP_SECONDS):
            return None
        options = dict(winSize=(21, 21), maxLevel=3,
                       criteria=(cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 24, .02))
        now, visible, _ = cv2.calcOpticalFlowPyrLK(self.gray, gray, self.previous, None, **options)
        if now is None:
            return None
        reverted, checked, _ = cv2.calcOpticalFlowPyrLK(gray, self.gray, now, None, **options)
        if reverted is None:
            return None
        rows, cols = gray.shape
        keep = (visible.ravel().astype(bool) & checked.ravel().astype(bool)
                & (np.linalg.norm(reverted - self.previous, axis=1) <= 1.25)
                & (now >= 7).all(axis=1) & (now <= np.array([cols - 8, rows - 8])).all(axis=1))
        reference, current, patches = self.reference[keep], now[keep], self.patches[keep]
        if len(current) < _MIN_FEATURES:
            return None
        threshold = float(np.clip(.034 * self.width, 1.5, 2.5))
        affine, supported = cv2.estimateAffine2D(reference, current, method=cv2.RANSAC,
                                                ransacReprojThreshold=threshold, maxIters=800)
        if affine is None or supported is None or not np.isfinite(affine).all():
            return None
        linear, shift = affine[:, :2], affine[:, 2]
        largest, smallest = np.linalg.svd(linear, compute_uv=False)
        if np.linalg.det(linear) <= 0 or smallest < .57 or largest > 1.56 or largest / smallest > 2.05:
            return None

        # The native feature patches must still agree with the original board
        # appearance. This prevents accepted flow from drifting indefinitely.
        samples, contrast = _patches(gray, current, _PATCH_OFFSETS @ linear.astype(np.float32).T)
        correlations = (samples * patches).sum(axis=1)
        valid = supported.ravel().astype(bool) & (correlations >= .77) & (contrast >= 100)
        if np.count_nonzero(valid) < _MIN_FEATURES:
            return None
        reference, current, patches = reference[valid], current[valid], patches[valid]
        distance = np.linalg.norm(reference - self.center, axis=1)
        close = distance <= .81 * self.width
        if np.count_nonzero(close) < 4 or float(np.median(correlations[valid])) < .87:
            return None
        # Refit with appearance-checked points and require spatial support
        # around the coil; a narrow row of pins cannot constrain the board.
        design = np.column_stack((reference - self.center, np.ones(len(reference))))
        transform = np.linalg.lstsq(design, current, rcond=None)[0]
        proposed = transform[2]
        errors = np.linalg.norm(design @ transform - current, axis=1)
        hull = cv2.convexHull(reference)
        margin = cv2.pointPolygonTest(hull, tuple(self.center.tolist()), True)
        if (cv2.contourArea(hull) < .085 * self.width ** 2 or margin < -.33 * self.width
                or np.max(errors) > 1.44 * threshold or not 0 <= proposed[0] < cols
                or not 0 <= proposed[1] < rows):
            return None

        self.reference, self.previous, self.patches = reference, current, patches
        self.gray, self.last_stamp = gray, stamp
        return {'xy': proposed.tolist(), 'source': 'rigid_thumb_board',
                'evidence': {'anchor_frame': self.anchor, 'features': len(current),
                             'median_correlation': float(np.median(correlations[valid])),
                             'rms_px': float(np.sqrt(np.mean(errors ** 2)))}}


def _frame(archive, index, center):
    with archive.open(f'{index:05d}.npz') as data, np.load(data, allow_pickle=False) as payload:
        stamp = float(payload['received_at'].item())
        if center is not None:
            depth, matrix = payload['depth_m'], payload['K']
    image = np.frombuffer(archive.read(f'{index:05d}.jpg'), np.uint8)
    gray = cv2.imdecode(image, cv2.IMREAD_GRAYSCALE | cv2.IMREAD_IGNORE_ORIENTATION)
    if gray is None or not np.isfinite(stamp):
        return None
    width = None
    if center is not None:
        rows, cols = gray.shape
        if not (0 <= center[0] < cols and 0 <= center[1] < rows):
            return None
        depth_rows, depth_cols = depth.shape
        col, row = np.floor(center * [depth_cols / cols, depth_rows / rows]).astype(int)
        area = depth[max(0, row - 2):row + 3, max(0, col - 2):col + 3]
        valid = area[np.isfinite(area) & (area >= .12) & (area <= 1.25)]
        projected = .0125 * matrix[0, 0] / np.median(valid) if len(valid) else .047 * rows
        width = float(np.clip(projected, 24., .13 * rows))
    return stamp, gray, width


def _normalize_anchors(anchors, total):
    accepted = {}
    for index, center in anchors.items():
        number = int(index)
        point = np.asarray(center, dtype=float)
        if 0 <= number < total and point.shape == (2,) and np.isfinite(point).all():
            accepted[number] = point
    return accepted


def _direction(archive, indices, anchors, on_frame):
    matches = {}
    tracker = None
    for index in indices:
        center = anchors.get(index)
        if center is None and tracker is None:
            continue
        frame = _frame(archive, index, center)
        if frame is None:
            tracker = None
            continue
        stamp, gray, width = frame
        if center is not None:
            tracker = _CarrierTrack.start(index, stamp, gray, center, width)
        else:
            result = tracker.advance(gray, stamp)
            if result is None:
                tracker = None
            else:
                matches[index] = result
        if on_frame is not None:
            on_frame(index)
    return matches


def track_thumb_board(folder, anchors, *, on_frame=None):
    """Fill short visible gaps from same-frame features on an anchored thumb board.

    Anchors map zero-based frame indices to verified native RGB coordinates
    [x, y]. Estimated points only support display, alongside direct observations.
    If supplied, on_frame receives each visited index in each direction.
    """
    with ZipFile(Path(folder) / 'frames.zip') as archive:
        total = sum(name.endswith('.jpg') for name in archive.namelist())
        verified = _normalize_anchors(anchors, total)
        if not verified:
            return {}
        forward = _direction(archive, range(min(verified), total), verified, on_frame)
        backward = _direction(archive, range(max(verified), -1, -1), verified, on_frame)
    matches = {}
    for index in sorted(forward.keys() | backward.keys()):
        first, second = forward.get(index), backward.get(index)
        if first is not None and second is not None:
            if np.linalg.norm(np.asarray(first['xy']) - second['xy']) > 6:
                continue
            match = min((first, second), key=lambda item: item['evidence']['rms_px'])
            match['evidence']['corroborating_anchor_frame'] = (
                second if match is first else first)['evidence']['anchor_frame']
        else:
            match = first or second
        matches[str(index)] = match
    return matches
