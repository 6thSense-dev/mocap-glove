"""Suggest where to zoom when marking an open glove's receiver centers."""

from subprocess import SubprocessError

import cv2
import numpy as np

from apple_hand_pose import AppleHandPose
from iphone_coil_geometry import LANDMARK_PREFIX


def _anatomical_tips(candidates, hand, width, height):
    matching = [candidate for candidate in candidates if candidate.chirality == hand]
    if len(matching) != 1:
        return {}
    landmarks = matching[0].landmarks
    hints = {}
    for port, name in LANDMARK_PREFIX.items():
        point = landmarks.get(name + 'Tip')
        if point is None:
            continue
        x, y, confidence = point
        if confidence >= .55 and 0 <= x < width and 0 <= y < height:
            hints[str(port)] = [min(1., x / (width - 1)), min(1., y / (height - 1))]
    return hints


def _foreground(depth):
    # A planar work surface has affine inverse depth in image coordinates.
    # Fit it robustly so raised fingertips are separated from the desk.
    shape = depth.shape
    valid = np.isfinite(depth) & (depth >= .10) & (depth <= 2.5)
    if np.count_nonzero(valid) < depth.size / 2:
        return None
    y, x = np.indices(shape, dtype=np.float64) / np.asarray(shape)[:, None, None]
    coordinates = np.column_stack((x[valid], y[valid], np.ones(np.count_nonzero(valid))))
    values = depth[valid].astype(np.float64)
    rng = np.random.default_rng(28)
    selected = rng.choice(len(values), min(2000, len(values)), replace=False)
    coordinates, values = coordinates[selected], values[selected]
    sample = rng.integers(len(values), size=(90, 3))
    sample = sample[np.abs(np.linalg.det(coordinates[sample])) > .01]
    if not len(sample):
        return None
    coefficients = np.linalg.solve(coordinates[sample], (1 / values[sample])[..., None])[..., 0]
    predictions = 1 / np.maximum(coordinates @ coefficients.T, 1e-6)
    inliers = np.abs(predictions - values[:, None]) < np.maximum(.004, values[:, None] * .02)
    best = inliers[:, np.argmax(inliers.sum(axis=0))]
    if best.mean() < .35:
        return None
    a, b, c = np.linalg.lstsq(coordinates[best], 1 / values[best], rcond=None)[0]
    background = 1 / np.maximum(a * x + b * y + c, 1e-6)
    mask = np.uint8(valid & (background - depth > np.maximum(.008, background * .033)))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    return cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)


def _wrist_at_border(mask):
    height, width = mask.shape
    band = max(2, round(min(mask.shape) * .055))
    contacts = []
    for strip, fixed, horizontal in ((mask[:band, :].T, band / 2, True),
                                     (mask[-band:, :].T, height - band / 2, True),
                                     (mask[:, :band], band / 2, False),
                                     (mask[:, -band:], width - band / 2, False)):
        along = np.flatnonzero(strip.mean(axis=1) > .30)
        if len(along) > .08 * min(mask.shape):
            center = float(np.median(along))
            contacts.append([center, fixed] if horizontal else [fixed, center])
    return np.asarray(contacts[0]) if len(contacts) == 1 else None


def _outline_tips(mask, wrist):
    from scipy.signal import find_peaks

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return None
    contour = max(contours, key=cv2.contourArea).reshape(-1, 2)
    if len(contour) < 30:
        return None
    forward = np.argwhere(mask).mean(axis=0)[::-1] - wrist
    forward /= max(1., np.linalg.norm(forward))
    radii = np.linalg.norm(contour - wrist, axis=1)
    reach = radii.max()
    # Radial peaks trace the finger tips. Smooth the contour to suppress pixel
    # steps and use a wrapped signal so a tip can span the start of the contour.
    radial = cv2.GaussianBlur(np.pad(radii, 16, mode='wrap')[None, :], (21, 1), 3.8)[0, 16:-16]
    peaks, _ = find_peaks(np.tile(radial, 3), distance=max(10, len(radial) * .038),
                         height=.61 * reach, prominence=.027 * reach)
    peaks = peaks[(peaks >= len(radial)) & (peaks < 2 * len(radial))] - len(radial)
    tips = contour[peaks]
    tips = tips[(tips - wrist) @ forward > .59 * reach]
    if len(tips) > 5:
        # Cables and straps can make radial peaks too. Reject thin branches.
        thickness = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
        radius = max(3, round(reach * .035))
        widths = np.array([thickness[max(0, y - radius):y + radius + 1,
                                     max(0, x - radius):x + radius + 1].max() for x, y in tips])
        tips = tips[widths >= max(.019 * reach, .71 * float(np.median(widths)))]
    if len(tips) != 5:
        return None
    relative = tips - wrist
    angles = np.arctan2(relative @ [-forward[1], forward[0]], relative @ forward)
    order = np.argsort(angles)
    gaps = np.diff(angles[order])
    reach_by_finger = np.linalg.norm(relative[order], axis=1)
    if reach_by_finger[0] > reach_by_finger[-1]:
        order, gaps, reach_by_finger = order[::-1], gaps[::-1], reach_by_finger[::-1]
    # The thumb is the shorter outlying branch. When the ends of the fan are
    # ambiguous, leave the frame unhinted instead of assigning the wrong hand.
    if (reach_by_finger[0] > .95 * reach_by_finger[-1] or gaps.min() < .065
            or gaps[0] < .95 * gaps[-1]):
        return None
    return tips[order]


def _depth_tips(depth):
    if depth is None or depth.ndim != 2 or min(depth.shape) < 16:
        return {}
    source_size = np.array(depth.shape[::-1])
    scale = min(1., 320 / max(depth.shape))
    depth = cv2.resize(depth, (round(depth.shape[1] * scale), round(depth.shape[0] * scale)),
                       interpolation=cv2.INTER_NEAREST_EXACT)
    mask = _foreground(depth)
    if mask is None:
        return {}
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    if count <= 1:
        return {}
    label = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
    area = stats[label, cv2.CC_STAT_AREA] / mask.size
    if not .04 <= area <= .56:
        return {}
    component = np.uint8(labels == label)
    wrist = _wrist_at_border(component)
    if wrist is None:
        return {}
    tips = _outline_tips(component, wrist)
    if tips is None:
        return {}
    source_pixels = (tips + .5) * source_size / np.array(mask.shape[::-1]) - .5
    normalized = source_pixels / (source_size - 1)
    return {str(port): coordinates.tolist() for port, coordinates in enumerate(normalized, 1)}


def setup_suggestions(frame, hand, *, candidates=None):
    """Return advisory normalized fingertip positions on this exact frame.

    Apple Vision can identify digits on a bare hand. A clear depth outline can
    also suggest digits on a glove that the RGB hand model does not recognize.
    The transmitter location and the final center of each receiver are marked
    by the user since their placements depend on the hardware.
    """
    height, width = frame.rgb.shape[:2]
    if min(height, width) < 2 or hand not in ('left', 'right'):
        return {}
    if candidates is None:
        try:
            with AppleHandPose() as model:
                candidates = model.detect_hands(frame.rgb, jpeg=frame.color_jpeg)
        except (OSError, RuntimeError, ValueError, KeyError, SubprocessError, cv2.error):
            candidates = []
    hints = _anatomical_tips(candidates, hand, width, height)
    if len(hints) >= 3:
        return hints
    try:
        return _depth_tips(frame.depth_m) or hints
    except (cv2.error, ValueError, ImportError, np.linalg.LinAlgError):
        return hints
