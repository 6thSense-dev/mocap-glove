"""Locate the PREMO mark in color, including blurred dots and clipped faces."""

import cv2
import numpy as np

from premo_photo_marker import _marker_center

_PITCH = np.linspace(-.9, .9, 25, dtype=np.float32)
_X, _Y = np.meshgrid(_PITCH, _PITCH)
_RADIUS = np.hypot(_X, _Y)
_CORE = (_RADIUS >= .11) & (_RADIUS <= .39)
_OUTSIDE = (_RADIUS >= .62) & (_RADIUS <= .86)
_KERNEL = np.ones((3, 3), np.uint8)
_ANGLES = np.arange(12) * (2 * np.pi / 12)
_CIRCLE_X = np.cos(_ANGLES)
_CIRCLE_Y = np.sin(_ANGLES)


def _blue_blobs(hsv, saturation, minimum_area):
    height, width = hsv.shape[:2]
    mask = cv2.inRange(hsv, (88, saturation, 70), (138, 255, 255))
    _, _, stats, centers = cv2.connectedComponentsWithStats(mask, connectivity=8)
    _, _, widths, heights, areas = stats.T
    compact = (areas >= minimum_area) & (areas <= .0007 * width * height)
    compact &= (widths >= .34 * heights) & (widths <= 3.0 * heights)
    compact &= areas >= .37 * widths * heights
    compact[0] = False
    return zip(centers[compact], areas[compact])


def _best_face(mark, area, gray_saturation, widths):
    height, width = gray_saturation.shape[:2]
    x, y = mark
    best = 0.0
    for side in widths:
        if not 4 <= side / np.sqrt(area) <= 32:
            continue
        cols = x + side * _X
        rows = y + side * _Y
        inside = (cols >= 0) & (cols < width - 1) & (rows >= 0) & (rows < height - 1)
        core = _CORE & inside
        outside = _OUTSIDE & inside
        # The blue witness point must remain in view even if one side of
        # the face is cropped. Still require evidence in the visible area.
        if core.sum() < .42 * _CORE.sum() or outside.sum() < .42 * _OUTSIDE.sum():
            continue
        samples = cv2.remap(gray_saturation, cols.astype(np.float32), rows.astype(np.float32),
                            cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        inner = samples[..., 0][core]
        if np.count_nonzero(inner >= 125) < .68 * len(inner):
            continue
        lower, median, upper = np.percentile(inner, (15, 50, 85))
        contrast = median - np.median(samples[..., 0][outside])
        if lower < 105 or upper - lower > 36 or contrast < 24 or np.median(samples[..., 1][core]) > 85:
            continue
        score = .28 * lower + .60 * min(contrast, 100) - .36 * (upper - lower)
        score += 11 * ((inner >= 125).sum() / len(inner))
        best = max(best, score)
    return best


def _score_blobs(gray_saturation, blobs, widths, penalty):
    if not blobs:
        return []
    marks = np.asarray([point for point, _ in blobs])
    areas = np.asarray([area for _, area in blobs])
    gray = gray_saturation[..., 0]
    h, w = gray.shape

    def ring(radius):
        side = radius * widths[None, :, None]
        x = np.rint(marks[:, 0, None, None] + side * _CIRCLE_X).astype(int)
        y = np.rint(marks[:, 1, None, None] + side * _CIRCLE_Y).astype(int)
        mask = (0 <= x) & (x < w) & (0 <= y) & (y < h)
        count = mask.sum(axis=-1)
        values = gray[np.clip(y, 0, h - 1), np.clip(x, 0, w - 1)]
        return (values * mask).sum(axis=-1) / np.maximum(count, 1), count

    inside, n_inside = ring(.29)
    outside, n_outside = ring(.73)
    ratio = widths[None, :] / np.sqrt(areas[:, None])
    viable = ((n_inside >= 6) & (n_outside >= 6) & (inside >= 163)
              & (inside - outside >= 42) & (ratio >= 4) & (ratio <= 32))
    ranks = np.where(viable, inside + .60 * (inside - outside), -1)
    scored = []
    promising = np.flatnonzero(np.any(viable, axis=1))
    ranks_best = ranks[promising].max(axis=1)
    order = np.argsort(ranks_best)[-24:]
    for k in promising[order]:
        order = np.argsort(ranks[k])[-6:]
        sides = widths[order[viable[k, order]]]
        score = _best_face(marks[k], areas[k], gray_saturation, sides) - penalty
        if score >= 120:
            scored.append((score, marks[k]))
    return sorted(scored, key=lambda row: -row[0])


def find_rgb_premo_marker(rgb):
    """Return the observed blue mark in native color pixels, without using depth."""
    scale = min(1.0, 1200 / max(rgb.shape[:2]))
    if scale < 1.0:
        rgb = cv2.resize(rgb, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    height, width = rgb.shape[:2]
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    pale = cv2.morphologyEx(cv2.inRange(hsv, (0, 0, 154), (179, 74, 255)), cv2.MORPH_OPEN, _KERNEL)
    blue = cv2.inRange(hsv, (98, 30, 99), (132, 255, 255))
    contours, _ = cv2.findContours(pale, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    strict = [center for contour in contours if (center := _marker_center(contour, hsv, blue)) is not None]
    if len(strict) == 1:
        return tuple(float(v / scale) for v in strict[0])
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    gray_saturation = np.stack((gray, hsv[:, :, 1]), axis=-1)
    widths = np.geomspace(.019 * width, .14 * width, 16, dtype=np.float32)
    strong = list(_blue_blobs(hsv, 20, 2))
    candidates = _score_blobs(gray_saturation, strong, widths, 0.)
    # Deliberately looser blue threshold for a single pale blur. Higher
    # surrounding board agreement is required to reject neutral surroundings.
    if not candidates:
        candidates = _score_blobs(gray_saturation, list(_blue_blobs(hsv, 8, 1)), widths, 6.)
    if not candidates:
        return None
    score, point = candidates[0]
    if any(other_score > score - 7 and np.linalg.norm(point - other) > 9 for other_score, other in candidates[1:]):
        return None
    x, y = point
    # A heavily clipped blue blob shifts its centroid inward even if the
    # physical center has escaped. Keep a narrow center margin at the edge.
    if min(x, y, width - 1 - x, height - 1 - y) < 2:
        return None
    return tuple(float(v / scale) for v in point)
