"""Recover coil centres from a depth-backed hand pose and from RGB tags."""

from dataclasses import dataclass

import cv2
import numpy as np


FINGERS = {1: "Thumb", 2: "Index", 3: "Middle", 4: "Ring", 5: "Pinky"}
LANDMARK_PREFIX = {1: "thumb", 2: "index", 3: "middle", 4: "ring", 5: "little"}
TAG_IDS = tuple(range(6))


@dataclass(frozen=True)
class FingerFrame:
    tip_mm: np.ndarray
    axes: np.ndarray

    def coil_at(self, offset_mm):
        return self.tip_mm + self.axes @ offset_mm

    def offset_to(self, coil_mm):
        return self.axes.T @ (coil_mm - self.tip_mm)


@dataclass(frozen=True)
class Observation:
    tags: dict
    hands: dict

    def tag_distance(self, port):
        return separation(self.tags.get(0), self.tags.get(port))

    def vision_distance(self, port, offset_mm):
        hand = self.hands.get(port)
        if hand is None or offset_mm is None:
            return None
        return separation(self.tags.get(0), hand.coil_at(offset_mm))


def separation(first, second):
    if first is None or second is None:
        return None
    return float(np.linalg.norm(first - second))


def unit(vector, minimum):
    length = np.linalg.norm(vector)
    return vector / length if length >= minimum else None


def rectify_pixels(frame, pixels):
    """Apply the phone's radial correction in its original calibration raster."""
    points = np.asarray(pixels, dtype=np.float64)
    correction = frame.lens_correction
    if correction is None:
        return points
    height, width = frame.rgb.shape[:2]
    reference = np.asarray([correction["reference_width"], correction["reference_height"]])
    scale = reference / [width, height]
    center = np.asarray(correction["center"])
    relative = points * scale - center
    maximum = np.linalg.norm(np.maximum(center, reference - center))
    scaled_radius = np.linalg.norm(relative, axis=-1) / maximum
    table = correction["table"]
    magnification = np.interp(scaled_radius, np.linspace(0, 1, len(table)), table)
    return (center + relative * (1 + np.expand_dims(magnification, axis=-1))) / scale


def depth_point(frame, point):
    """Sample the surface around a landmark, in millimetres in the RGB camera frame."""
    if point is None or point[2] < 0.55:
        return None
    u, v = point[:2]
    x, y = int(round(u)), int(round(v))
    depth = frame.depth_m
    h, w = depth.shape
    if not (2 <= x < w - 2 and 2 <= y < h - 2):
        return None
    neighbourhood = depth[y - 2:y + 3, x - 2:x + 3]
    acceptable = np.isfinite(neighbourhood) & (neighbourhood >= 0.10) & (neighbourhood <= 2.5)
    if frame.confidence is not None:
        acceptable &= frame.confidence[y - 2:y + 3, x - 2:x + 3] >= 1
    if not acceptable[2, 2] or int(acceptable.sum()) < 12:
        return None
    values = neighbourhood[acceptable]
    z = float(np.median(values)) * 1000
    if float(np.quantile(values, 0.9) - np.quantile(values, 0.1)) > 0.010:
        return None
    u, v = rectify_pixels(frame, [u, v])
    fx, fy = frame.K[0, 0], frame.K[1, 1]
    cx, cy = frame.K[0, 2], frame.K[1, 2]
    return np.array([(u - cx) * z / fx, (v - cy) * z / fy, z])


def receiver_depth_point(frame, xy, radius):
    """Measure a visible receiver using current depth within its confirmed face.

    The centre and inscribed radius are in RGB pixels. Depth samples must
    enclose the centre on one coherent surface, so a central depth hole can be
    recovered without reading one side of an edge or reporting a stale value.
    """
    u, v = xy
    if not np.isfinite([u, v, radius]).all() or radius < 2:
        return None
    height, width = frame.rgb.shape[:2]
    if not (0 <= u < width and 0 <= v < height):
        return None
    depth = getattr(frame, "native_depth_m", None)
    if depth is None:
        depth, confidence = frame.depth_m, frame.confidence
    else:
        confidence = getattr(frame, "native_confidence", None)
    rows, cols = depth.shape
    sx, sy = width / cols, height / rows
    # Undo the centre-to-centre mapping used to upsample the depth raster.
    # Counting native pixels keeps copies of one source value from voting.
    x0 = max(0, int(np.ceil((u - radius + 0.5) / sx - 0.5)))
    y0 = max(0, int(np.ceil((v - radius + 0.5) / sy - 0.5)))
    x1 = min(cols, int(np.floor((u + radius + 0.5) / sx - 0.5)) + 1)
    y1 = min(rows, int(np.floor((v + radius + 0.5) / sy - 0.5)) + 1)
    xx, yy = np.meshgrid((np.arange(x0, x1) + 0.5) * sx - 0.5 - u,
                         (np.arange(y0, y1) + 0.5) * sy - 0.5 - v)
    distance2 = xx ** 2 + yy ** 2
    inside = distance2 <= radius ** 2
    samples = depth[y0:y1, x0:x1]
    valid = inside & np.isfinite(samples) & (samples >= 0.10) & (samples <= 2.5)
    if confidence is not None:
        valid &= confidence[y0:y1, x0:x1] >= 1
    if valid.sum() < max(6, 0.40 * inside.sum()):
        return None
    depths = samples[valid]
    low, high = np.quantile(depths, (0.10, 0.90))
    if high - low > 0.010:
        return None

    median = np.median(depths)
    support = valid & (np.abs(samples - median) <= 0.005)
    if support.sum() < max(6, 0.75 * valid.sum()):
        return None
    if not np.any(support & (distance2 <= (0.65 * radius) ** 2)):
        return None
    hull = cv2.convexHull(np.column_stack((xx[support], yy[support])).astype(np.float32))
    if cv2.pointPolygonTest(hull, (0., 0.), True) < 0.10 * radius:
        return None

    z = float(np.median(samples[support])) * 1000
    u, v = rectify_pixels(frame, [u, v])
    fx, fy = frame.K[0, 0], frame.K[1, 1]
    cx, cy = frame.K[0, 2], frame.K[1, 2]
    return np.array([(u - cx) * z / fx, (v - cy) * z / fy, z])


def hand_frames(frame, landmarks):
    points = {name: depth_point(frame, point) for name, point in landmarks.items()}
    other_hand_points = [points.get(name) for name in ("indexMCP", "littleMCP", "wrist")]
    if any(point is None for point in other_hand_points):
        return {}
    index, little, wrist = other_hand_points
    palm_across = unit(index - little, 10)
    palm_forward = unit((index + little) / 2 - wrist, 12)
    if palm_across is None or palm_forward is None:
        return {}
    result = {}
    for port, prefix in LANDMARK_PREFIX.items():
        tip, hinge = (points.get(prefix + suffix) for suffix in ("Tip", "IP" if port == 1 else "DIP"))
        if tip is None or hinge is None:
            continue
        forward = unit(tip - hinge, 4)
        if forward is None:
            continue
        reference = palm_forward if port == 1 else palm_across
        across = unit(reference - forward * np.dot(reference, forward), 0.35)
        if across is not None:
            result[port] = FingerFrame(tip, np.column_stack((forward, across, np.cross(forward, across))))
    return result


def tag_coil_mm(corners, camera_matrix, mount):
    """Fit the printed square in RGB and apply its measured coil-centre offset."""
    if mount is None or mount.get("size_mm") is None or mount.get("offset_mm") is None:
        return None
    corners = np.asarray(corners, dtype=np.float64).reshape(4, 2)
    sides = np.linalg.norm(corners - np.roll(corners, 1, axis=0), axis=1)
    if sides.min() < 18 or sides.min() / sides.max() < 0.3:
        return None
    half = mount["size_mm"] / 2
    square = np.array([[-half, half, 0], [half, half, 0], [half, -half, 0], [-half, -half, 0]])
    _, rotations, translations, _ = cv2.solvePnPGeneric(
        square, corners, camera_matrix, None, flags=cv2.SOLVEPNP_IPPE_SQUARE)
    # IPPE may degenerate for a perfectly head-on square. Include a homography-seeded fit.
    poses = list(zip(rotations, translations))
    ok, rvec, tvec = cv2.solvePnP(square, corners, camera_matrix, None, flags=cv2.SOLVEPNP_ITERATIVE)
    if ok:
        poses.append((rvec, tvec))
    candidates = []
    for rvec, tvec in poses:
        calculated, _ = cv2.projectPoints(square, rvec, tvec, camera_matrix, None)
        error = np.sqrt(np.mean(np.sum((calculated.reshape(4, 2) - corners) ** 2, axis=1)))
        rotation, _ = cv2.Rodrigues(rvec)
        origin = tvec.reshape(3)
        if np.isfinite(error) and error <= 1.1 and 100 <= origin[2] <= 2500 and rotation[2, 2] < -0.2:
            candidates.append((error, rotation, origin))
    if not candidates:
        return None
    _, rotation, origin = min(candidates, key=lambda candidate: candidate[0])
    right, down, toward_coil = mount["offset_mm"]
    return origin + rotation @ np.array([right, -down, -toward_coil])


def detect_markers():
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
    parameters = cv2.aruco.DetectorParameters()
    parameters.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    return cv2.aruco.ArucoDetector(dictionary, parameters)


def visible_markers(rgb, detector):
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    corners, ids, _ = detector.detectMarkers(gray)
    if ids is None:
        return {}
    flat_ids = ids.flatten().tolist()
    return {tag: quad for tag, quad in zip(flat_ids, corners)
            if tag in TAG_IDS and flat_ids.count(tag) == 1}


def observe(frame, landmarks, mounts, visible):
    tags = {}
    for tag, quad in visible.items():
        point = tag_coil_mm(rectify_pixels(frame, quad), frame.K, mounts[str(tag)])
        if point is not None:
            tags[tag] = point
    return Observation(tags, hand_frames(frame, landmarks))


HAND_LINKS = [
    ("wrist", "thumbCMC", "thumbMCP", "thumbIP", "thumbTip"),
    ("wrist", "indexMCP", "indexPIP", "indexDIP", "indexTip"),
    ("wrist", "middleMCP", "middlePIP", "middleDIP", "middleTip"),
    ("wrist", "ringMCP", "ringPIP", "ringDIP", "ringTip"),
    ("wrist", "littleMCP", "littlePIP", "littleDIP", "littleTip"),
    ("indexMCP", "middleMCP", "ringMCP", "littleMCP"),
]


def overlay(rgb, landmarks, visible):
    h, w = rgb.shape[:2]
    ratio = min(1, 1000 / w, 720 / h)
    color = cv2.cvtColor(cv2.resize(rgb, (round(w * ratio), round(h * ratio)),
                                  interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2BGR)
    image_points = {name: (round(point[0] * ratio), round(point[1] * ratio))
                    for name, point in landmarks.items() if point[2] >= 0.55}
    for chain in HAND_LINKS:
        for first, second in zip(chain, chain[1:]):
            if first in image_points and second in image_points:
                cv2.line(color, image_points[first], image_points[second], (240, 225, 115), 2, cv2.LINE_AA)
    for point in image_points.values():
        cv2.circle(color, point, 3, (240, 225, 115), -1, cv2.LINE_AA)
    for tag, quad in visible.items():
        polygon = np.rint(quad.reshape(4, 2) * ratio).astype(np.int32)
        cv2.polylines(color, [polygon], True, (90, 240, 150), 2, cv2.LINE_AA)
        label = "PREMO" if tag == 0 else f"J{tag}"
        origin = tuple(polygon[0] - [0, 5])
        cv2.putText(color, label, origin, cv2.FONT_HERSHEY_SIMPLEX, 0.5, (20, 38, 25), 3, cv2.LINE_AA)
        cv2.putText(color, label, origin, cv2.FONT_HERSHEY_SIMPLEX, 0.5, (90, 240, 150), 1, cv2.LINE_AA)
    ok, jpeg = cv2.imencode(".jpg", color, [cv2.IMWRITE_JPEG_QUALITY, 77])
    if not ok:
        raise RuntimeError("Could not display the iPhone frame.")
    return jpeg.tobytes()
