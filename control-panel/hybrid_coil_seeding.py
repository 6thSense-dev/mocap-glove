"""Find visible coil faces near proposed locations in a synchronized RGB-D image."""

from dataclasses import dataclass

import cv2
import numpy as np

from coil_visual_model import DEFAULT_WIDTH_MM, _Candidate, _finger_regions, _focal, _identify_finger
from iphone_coil_geometry import depth_point, detect_markers, visible_markers


@dataclass(frozen=True)
class Face:
    center: np.ndarray
    side: float
    depth: float
    score: float


def _location(proposal):
    if proposal is None:
        return None
    try:
        values = np.asarray(proposal, dtype=float)
    except (ValueError, TypeError):
        return None
    if not np.all(np.isfinite(values)):
        return None
    if values.shape == (4,) and np.all(values[2:] > values[:2]):
        return (values[:2] + values[2:]) * 0.5
    return values if values.shape == (2,) else None


def _depth(frame, center):
    point = depth_point(frame, (*center, 1.0))
    return float(point[2]) if point is not None else None


def _quad_center(quad):
    # The projected center of a planar square is the intersection of its diagonals.
    points = np.column_stack((quad, np.ones(4)))
    crossing = np.cross(np.cross(points[0], points[2]), np.cross(points[1], points[3]))
    return crossing[:2] / crossing[2] if abs(crossing[2]) > 1e-6 else np.mean(quad, axis=0)


def _face_candidates(frame, gray, around, radius, width_mm, expected_depth):
    height, width = gray.shape
    x, y = map(float, around)
    left, right = max(0, round(x - radius)), min(width, round(x + radius + 1))
    top, bottom = max(0, round(y - radius)), min(height, round(y + radius + 1))
    if right - left < 16 or bottom - top < 16:
        return []
    crop = gray[top:bottom, left:right]
    edges = cv2.Canny(cv2.GaussianBlur(crop, (3, 3), 0.65), 26, 75)
    edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    focal = _focal(frame)
    faces = []
    for contour in contours:
        perimeter = cv2.arcLength(contour, True)
        if perimeter < 42 or perimeter > 8 * radius:
            continue
        quad = cv2.approxPolyDP(contour, perimeter * 0.035, True)
        if len(quad) != 4 or not cv2.isContourConvex(quad):
            continue
        quad = quad.reshape(4, 2).astype(float) + [left, top]
        sides = np.roll(quad, -1, axis=0) - quad
        lengths = np.linalg.norm(sides, axis=1)
        if lengths.min() < 8 or lengths.min() / lengths.max() < 0.42:
            continue
        normalized = sides / lengths[:, None]
        skew = np.max(np.abs(np.sum(normalized * np.roll(normalized, 1, axis=0), axis=1)))
        if skew > 0.56:
            continue
        center = _quad_center(quad)
        depth = _depth(frame, center)
        if depth is None or abs(depth - expected_depth) > 65:
            continue
        expected_px = width_mm * focal / depth
        side = float(np.sqrt(cv2.contourArea(quad.astype(np.float32))))
        scale = side / expected_px
        if not 0.50 <= scale <= 1.58:
            continue
        # Ensure the polygon covers a visible surface, rather than bridging a board
        # edge and a distant background.
        corner_depths = [_depth(frame, (center + corner) * 0.5) for corner in quad]
        if sum(z is not None and abs(z - depth) < width_mm * 1.35 for z in corner_depths) < 3:
            continue
        distance = np.linalg.norm(center - around) / max(radius, 1)
        score = 1.0 - 0.40 * abs(np.log(scale)) - 0.33 * distance - 0.24 * skew
        faces.append(Face(center, side, depth, float(score)))
    return sorted(faces, key=lambda face: face.score, reverse=True)


def _unique_face(faces, minimum):
    if not faces or faces[0].score < minimum:
        return None
    best = faces[0]
    for rival in faces[1:]:
        if best.score - rival.score > 0.095:
            break
        if np.linalg.norm(best.center - rival.center) > min(best.side, rival.side) * 0.4:
            return None
    return best


def _anchor(frame, landmarks, port, regions):
    if port in regions:
        region = regions[port]
        origin = region.joint * 0.44 + region.tip * 0.56
        depth = _depth(frame, origin) or region.depth_mm
        return origin, depth
    if port == 0:
        wrist = landmarks.get("wrist")
        if wrist is not None and len(wrist) == 3 and wrist[2] >= 0.55:
            center = np.asarray(wrist[:2], dtype=float)
            if np.all(np.isfinite(center)):
                return center, _depth(frame, center)
    return None, None


def _belongs_to_finger(port, face, regions):
    if port == 0 or port not in regions:
        return True
    candidate = _Candidate(face.center, face.side, face.score, DEFAULT_WIDTH_MM[port])
    return _identify_finger(port, candidate, face.depth, regions)


def _already_seeded(center, found, minimum_distance):
    return any(np.linalg.norm(center - prior) < minimum_distance for prior in found.values())


def verified_tag_centres(frame):
    found = {}
    for port, quad in visible_markers(frame.rgb, detect_markers()).items():
        center = _quad_center(quad.reshape(4, 2))
        if _depth(frame, center) is not None:
            found[port] = tuple(map(float, center))
    return found


def seed_coil_observations(frame, landmarks, proposals=None):
    """Return visible housing centers in RGB pixels and the ports with verified tag IDs.

    Optional proposals are pixel centers (x, y) or xyxy rectangles from a model.
    AprilTag observations can initialize individual parts when available. Otherwise
    each position needs a bounded, depth-backed face near a model or hand landmark.
    """
    proposals = proposals or {}
    gray = cv2.cvtColor(frame.rgb, cv2.COLOR_RGB2GRAY)
    regions = _finger_regions(frame, landmarks, np.ones(2))
    focal = _focal(frame)
    found = verified_tag_centres(frame)
    tagged = set(found)

    for port, width_mm in DEFAULT_WIDTH_MM.items():
        if port in found:
            continue
        anchor, anchor_depth = _anchor(frame, landmarks, port, regions)
        proposal = _location(proposals.get(port))
        center = proposal if proposal is not None else anchor
        if center is None:
            continue
        depth = (_depth(frame, center) if proposal is not None else anchor_depth) or anchor_depth
        if depth is None:
            continue
        pixels = width_mm * focal / depth
        if pixels < 11:
            continue
        radius_scale = 1.65 if port == 0 and proposal is None else 1.22
        radius = np.clip(pixels * radius_scale, 17, 150)
        candidates = _face_candidates(frame, gray, center, radius, width_mm, depth)
        candidates = [face for face in candidates
                      if _belongs_to_finger(port, face, regions)
                      and not _already_seeded(face.center, found, pixels * 0.55)]
        minimum = 0.79 if port == 0 and proposal is None else 0.61
        face = _unique_face(candidates, minimum)
        if face is not None:
            found[port] = tuple(map(float, face.center))
    return found, tagged


def seed_coils(frame, landmarks, proposals=None):
    """Return visible housing centers by port in the original RGB pixel coordinates."""
    centres, _ = seed_coil_observations(frame, landmarks, proposals)
    return centres
