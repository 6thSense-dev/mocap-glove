"""Learn the visible coil faces from a small collection of local RGB-D examples."""

from dataclasses import dataclass
from itertools import combinations
import math
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Lock

import cv2
import numpy as np

from iphone_coil_geometry import LANDMARK_PREFIX, depth_point


REFERENCE_SIDE = 144
MAX_REFERENCES = 8
MAX_SCENE_SIDE = 880
MIN_PATCH_PIXELS = 18
DEFAULT_WIDTH_MM = {0: 11.0, **{port: 12.0 for port in LANDMARK_PREFIX}}
TARGET_IDS = tuple(DEFAULT_WIDTH_MM)


@dataclass(frozen=True)
class VisualMatch:
    x: float
    y: float
    point_mm: np.ndarray | None
    confidence: float


@dataclass(frozen=True)
class ReferenceView:
    image: np.ndarray
    width_mm: float
    depth_mm: float
    pixel_side: int


@dataclass(frozen=True)
class _Reference:
    image: np.ndarray
    width_mm: float
    points: np.ndarray
    descriptors: np.ndarray | None


@dataclass(frozen=True)
class _Candidate:
    centre: np.ndarray
    side: float
    score: float
    width_mm: float


@dataclass(frozen=True)
class _Finger:
    tip: np.ndarray
    joint: np.ndarray
    depth_mm: float | None
    radius: float

    def distance(self, point):
        delta = self.tip - self.joint
        length2 = float(delta @ delta)
        fraction = np.clip((point - self.joint) @ delta / length2, 0, 1) if length2 else 0
        return float(np.linalg.norm(point - self.joint - fraction * delta))


def _features(image, limit):
    detector = cv2.SIFT_create(nfeatures=limit, contrastThreshold=0.018)
    keys, descriptors = detector.detectAndCompute(image, None)
    return np.array([point.pt for point in keys], dtype=np.float32).reshape(-1, 2), descriptors


def _make_reference(image, width_mm):
    image = image.copy()
    image.setflags(write=False)
    points, descriptors = _features(image, 108)
    return _Reference(image, width_mm, points, descriptors)


def _resize_gray(rgb):
    height, width = rgb.shape[:2]
    ratio = min(1, MAX_SCENE_SIDE / max(width, height))
    if ratio < 1:
        rgb = cv2.resize(rgb, (round(width * ratio), round(height * ratio)), interpolation=cv2.INTER_AREA)
    image = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    return image, np.array([image.shape[1] / width, image.shape[0] / height])


def _focal(frame):
    return math.sqrt(float(frame.K[0, 0]) * float(frame.K[1, 1]))


def _surface(frame, pixel):
    return depth_point(frame, (*pixel, 1.0))


def _landmark(landmarks, name):
    point = landmarks.get(name)
    if point is None or len(point) != 3 or not np.all(np.isfinite(point)) or point[2] < 0.55:
        return None
    return np.asarray(point[:2], dtype=np.float64)


def _finger_regions(frame, landmarks, scene_scale):
    result = {}
    focal = _focal(frame) * float(scene_scale.mean())
    for port, prefix in LANDMARK_PREFIX.items():
        tip = _landmark(landmarks, prefix + "Tip")
        if tip is None:
            continue
        joint = _landmark(landmarks, prefix + ("IP" if port == 1 else "DIP"))
        point = _surface(frame, tip)
        depth = float(point[2]) if point is not None else None
        if joint is None:
            joint = tip
        radius = max(9, focal * DEFAULT_WIDTH_MM[port] / (depth or 260) * 0.9)
        result[port] = _Finger(tip * scene_scale, joint * scene_scale, depth, radius)
    return result


def _identify_finger(port, candidate, depth, regions):
    own = regions[port]
    distance = own.distance(candidate.centre)
    if distance > own.radius or own.depth_mm is not None and abs(depth - own.depth_mm) > 45:
        return False
    for other_port, other in regions.items():
        if port == other_port or other.depth_mm is not None and abs(depth - other.depth_mm) > 28:
            continue
        if other.distance(candidate.centre) < distance + max(3, candidate.side * 0.14):
            return False
    return True


def finger_at_center(frame, landmarks):
    """Identify a fingertip at the reticle if the selected hand makes it unambiguous."""
    height, width = frame.rgb.shape[:2]
    centre = np.array([(width - 1) / 2, (height - 1) / 2])
    point = _surface(frame, centre)
    if point is None:
        return None
    depth = float(point[2])
    regions = _finger_regions(frame, landmarks, np.ones(2))
    for port in regions:
        if landmarks[LANDMARK_PREFIX[port] + "Tip"][2] < 0.7:
            continue
        width_mm = DEFAULT_WIDTH_MM[port]
        candidate = _Candidate(centre, width_mm * _focal(frame) / depth, 1, width_mm)
        if _identify_finger(port, candidate, depth, regions):
            return port
    return None


def reference_view(port: int, frame, *, x: float = 0.5, y: float = 0.5, width_mm: float | None = None) -> ReferenceView:
    """Extract and validate a centred RGB-D reference before saving it."""
    if type(port) is not int or port not in TARGET_IDS:
        raise ValueError("Choose which coil to teach.")
    width_mm = DEFAULT_WIDTH_MM[port] if width_mm is None else width_mm
    if not all(type(value) in (float, int) and math.isfinite(value) for value in (x, y, width_mm)):
        raise ValueError("Choose a valid reference centre and coil width.")
    if not 0 <= x <= 1 or not 0 <= y <= 1 or not 4 <= width_mm <= 42:
        raise ValueError("Choose a valid reference centre and coil width.")
    height, width = frame.rgb.shape[:2]
    pixel = (x * (width - 1), y * (height - 1))
    point = _surface(frame, pixel)
    if point is None:
        raise ValueError("Keep the coil centred and back up slightly until the camera sees its depth.")
    depth = float(point[2])
    half = 0.62 * width_mm * _focal(frame) / depth
    if half * 2 < MIN_PATCH_PIXELS or min(*pixel, width - 1 - pixel[0], height - 1 - pixel[1]) < half + 1:
        raise ValueError("Centre the whole coil and move it closer so its face is clear.")
    gray = cv2.cvtColor(frame.rgb, cv2.COLOR_RGB2GRAY)
    side = round(2 * half)
    crop = cv2.getRectSubPix(gray, (side, side), pixel)
    image = cv2.resize(crop, (REFERENCE_SIDE, REFERENCE_SIDE), interpolation=cv2.INTER_AREA)
    edges = cv2.Canny(image, 30, 90)
    if image.std() < 7 or np.count_nonzero(edges) < image.size * 0.007:
        raise ValueError("The coil face lacks visible detail. Adjust the light or take another angle.")
    if cv2.Laplacian(crop, cv2.CV_32F).var() < 8:
        raise ValueError("Hold steady and let the camera focus on the coil.")
    image.setflags(write=False)
    return ReferenceView(image, 1.24 * width_mm, depth, side)


def _feature_candidate(reference, points, descriptors):
    if reference.descriptors is None or len(points) < 6 or len(reference.points) < 6:
        return None
    matches = cv2.BFMatcher(cv2.NORM_L2).knnMatch(reference.descriptors, descriptors, k=2)
    unique = {}
    for pair in matches:
        if len(pair) != 2:
            continue
        match, rival = pair
        if match.distance < 0.76 * rival.distance:
            current = unique.get(match.trainIdx)
            if current is None or match.distance < current.distance:
                unique[match.trainIdx] = match
    if len(unique) < 6:
        return None
    source = reference.points[[match.queryIdx for match in unique.values()]]
    target = points[list(unique)]
    transform, inliers = cv2.findHomography(source, target, cv2.RANSAC, 2.6, maxIters=300)
    if transform is None or inliers is None:
        return None
    inliers = inliers[:, 0].astype(bool)
    count = int(inliers.sum())
    if count < 6 or count < len(unique) * 0.55 or np.any(np.ptp(source[inliers], axis=0) < REFERENCE_SIDE * 0.22):
        return None
    end = float(REFERENCE_SIDE - 1)
    coordinates = np.float32([[[0, 0], [end, 0], [end, end], [0, end], [end / 2, end / 2]]])
    projected = cv2.perspectiveTransform(coordinates, transform)[0]
    if not np.all(np.isfinite(projected)):
        return None
    corners, centre = projected[:4], projected[4]
    edges = np.linalg.norm(corners - np.roll(corners, 1, axis=0), axis=1)
    area = cv2.contourArea(corners, oriented=True)
    if area < 100 or not cv2.isContourConvex(corners) or edges.min() < edges.max() * 0.28:
        return None
    confidence = min(0.99, 0.78 + 0.12 * count / len(unique) + 0.01 * min(count, 9))
    return _Candidate(centre, math.sqrt(area), confidence, reference.width_mm)


def _patch_score(first, second):
    magnitudes = []
    for image in (first, second):
        gx = cv2.Sobel(image, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(image, cv2.CV_32F, 0, 1, ksize=3)
        magnitude = cv2.magnitude(gx, gy)
        magnitudes.append(magnitude - magnitude.mean())
    a, b = magnitudes
    product = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(np.sum(a * b) / product) if product > 0 else 0.0


def _template_candidates(gray, box, references, depths, focal, threshold):
    left, top, right, bottom = box
    region = gray[top:bottom, left:right]
    if region.size == 0:
        return []
    hits = []
    for reference in references:
        sizes = sorted({round(focal * reference.width_mm / depth) for depth in depths})
        for side in sizes:
            if not MIN_PATCH_PIXELS <= side <= min(230, region.shape[0] - 2, region.shape[1] - 2):
                continue
            template = cv2.resize(reference.image, (side, side), interpolation=cv2.INTER_AREA)
            scores = cv2.matchTemplate(region, template, cv2.TM_CCOEFF_NORMED)
            for _ in range(2):
                _, match, _, (x, y) = cv2.minMaxLoc(scores)
                if match < threshold:
                    break
                gradient_agreement = _patch_score(template, region[y:y + side, x:x + side])
                if gradient_agreement >= 0.49:
                    centre = np.array([left + x + (side - 1) / 2, top + y + (side - 1) / 2])
                    confidence = min(0.98, 0.8 * match + 0.2 * gradient_agreement)
                    hits.append(_Candidate(centre, side, confidence, reference.width_mm))
                margin = max(3, side // 2)
                scores[max(0, y - margin):y + margin + 1, max(0, x - margin):x + margin + 1] = -1
    return hits


def _bounds(shape, centre, radius):
    h, w = shape
    x, y = centre
    return max(0, int(x - radius)), max(0, int(y - radius)), min(w, math.ceil(x + radius)), min(h, math.ceil(y + radius))


def _local_features(gray, active, regions, hint, focal):
    if 0 in active and hint is None:
        return _features(gray, 900)
    boxes = []
    for port in active:
        if port == 0:
            height, width = gray.shape
            x, y, distance = hint
            centre = (x * (width - 1), y * (height - 1))
            radius = max(46, focal * 32 / distance)
        else:
            finger = regions[port]
            centre = (finger.tip + finger.joint) / 2
            radius = finger.radius * 1.8 + np.linalg.norm(finger.tip - finger.joint) / 2
        boxes.append(_bounds(gray.shape, centre, radius))
    left = min(box[0] for box in boxes)
    top = min(box[1] for box in boxes)
    right = max(box[2] for box in boxes)
    bottom = max(box[3] for box in boxes)
    if min(right - left, bottom - top) < MIN_PATCH_PIXELS:
        return np.empty((0, 2), np.float32), None
    points, descriptors = _features(gray[top:bottom, left:right], 900)
    return points + np.array([left, top], np.float32), descriptors


class VisualModel:
    """One reference bank per physical coil, with camera-only 3D estimates."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self._lock = Lock()
        self._track_lock = Lock()
        self._references = self._load()
        self._source_hint = None

    def _load(self):
        references = {port: () for port in TARGET_IDS}
        try:
            with np.load(self.path, allow_pickle=False) as data:
                for port in TARGET_IDS:
                    images = data[f"images_{port}"]
                    widths = data[f"widths_{port}"]
                    if (images.ndim != 3 or images.shape[1:] != (REFERENCE_SIDE, REFERENCE_SIDE)
                            or images.dtype != np.uint8 or len(images) > MAX_REFERENCES
                            or widths.shape != (len(images),) or not np.all(np.isfinite(widths))
                            or not np.all((widths >= 4) & (widths <= 60))):
                        continue
                    references[port] = tuple(_make_reference(image, float(width)) for image, width in zip(images, widths))
        except (KeyError, OSError, ValueError):
            pass
        return references

    def _save(self, references):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        arrays = {}
        for port, bank in references.items():
            arrays[f"images_{port}"] = np.stack([ref.image for ref in bank]) if bank else np.empty((0, REFERENCE_SIDE, REFERENCE_SIDE), np.uint8)
            arrays[f"widths_{port}"] = np.array([ref.width_mm for ref in bank])
        temporary = None
        try:
            with NamedTemporaryFile(dir=self.path.parent, prefix=f".{self.path.name}.", delete=False) as output:
                temporary = Path(output.name)
                np.savez_compressed(output, **arrays)
            temporary.replace(self.path)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)

    def counts(self):
        with self._lock:
            return self._counts()

    def _counts(self):
        return {str(port): len(bank) for port, bank in self._references.items()}

    def reference_images(self, port: int):
        if type(port) is not int or port not in TARGET_IDS:
            raise ValueError("Choose which coil to view.")
        with self._lock:
            return tuple(reference.image.view() for reference in self._references[port])

    def teach(self, port: int, frame, *, x: float = 0.5, y: float = 0.5, width_mm: float | None = None):
        return self.teach_view(port, reference_view(port, frame, x=x, y=y, width_mm=width_mm))

    def teach_view(self, port: int, view: ReferenceView):
        if type(port) is not int or port not in TARGET_IDS:
            raise ValueError("Choose which coil to teach.")
        if (not isinstance(view, ReferenceView) or view.image.shape != (REFERENCE_SIDE, REFERENCE_SIDE)
                or view.image.dtype != np.uint8 or not 4 <= view.width_mm <= 60):
            raise ValueError("The coil reference is invalid.")
        reference = _make_reference(view.image, view.width_mm)
        with self._lock:
            references = {**self._references, port: (*self._references[port], reference)[-MAX_REFERENCES:]}
            self._save(references)
            self._references = references
            if port == 0:
                self._source_hint = None
            return self._counts()

    def clear(self, port: int):
        if type(port) is not int or port not in TARGET_IDS:
            raise ValueError("Choose which coil to clear.")
        with self._lock:
            references = {**self._references, port: ()}
            self._save(references)
            self._references = references
            if port == 0:
                self._source_hint = None
            return self._counts()

    def track(self, frame, landmarks: dict):
        # A single latest-frame worker owns matching, so concurrent status and teaching requests stay responsive.
        with self._track_lock:
            with self._lock:
                references, hint = self._references, self._source_hint
            if not any(references.values()):
                return {}
            matches = self._track(frame, landmarks, references, hint)
            source = matches.get(0)
            with self._lock:
                if self._references is not references:
                    return {}
                self._source_hint = (source.x, source.y, float(source.point_mm[2])) if source else None
            return matches

    def _track(self, frame, landmarks, references, source_hint):
        gray, scene_scale = _resize_gray(frame.rgb)
        focal = _focal(frame) * float(scene_scale.mean())
        regions = _finger_regions(frame, landmarks, scene_scale)
        active = [port for port, bank in references.items() if bank and (port == 0 or port in regions)]
        if not active:
            return {}
        points, descriptors = _local_features(gray, active, regions, source_hint, focal) if any(
            any(ref.descriptors is not None for ref in references[port]) for port in active
        ) else (None, None)
        results = {}
        for port in active:
            bank = references[port]
            candidates = []
            if descriptors is not None:
                local_points, local_desc = points, descriptors
                if port != 0:
                    finger = regions[port]
                    centre = (finger.tip + finger.joint) / 2
                    radius = finger.radius * 1.6 + np.linalg.norm(finger.tip - finger.joint) / 2
                    nearby = np.max(np.abs(points - centre), axis=1) < radius
                    local_points, local_desc = points[nearby], descriptors[nearby]
                for reference in bank:
                    candidate = _feature_candidate(reference, local_points, local_desc)
                    if candidate is not None:
                        candidates.append(candidate)
            matched = self._choose(frame, candidates, regions, port, scene_scale, focal)
            if matched is None:
                candidates = self._template_search(gray, frame, bank, port, regions, source_hint, focal)
                matched = self._choose(frame, candidates, regions, port, scene_scale, focal)
            if matched is not None:
                results[port] = matched
        collisions = set()
        for (first_port, first), (second_port, second) in combinations(results.items(), 2):
            if np.linalg.norm(first.point_mm - second.point_mm) < 5:
                collisions.update((first_port, second_port))
        return {port: match for port, match in results.items() if port not in collisions}

    @staticmethod
    def _template_search(gray, frame, bank, port, regions, hint, focal):
        if port != 0:
            finger = regions[port]
            centre = (finger.tip + finger.joint) / 2
            radius = finger.radius * 2.0 + np.linalg.norm(finger.tip - finger.joint) / 2
            distances = [finger.depth_mm * factor for factor in (0.83, 0.93, 1.03, 1.14)] if finger.depth_mm else [170, 230, 320]
            return _template_candidates(gray, _bounds(gray.shape, centre, radius), bank, distances, focal, 0.80)
        h, w = gray.shape
        if hint is not None:
            x, y, distance = hint
            box = _bounds(gray.shape, (x * (w - 1), y * (h - 1)), max(46, focal * 32 / distance))
            hits = _template_candidates(gray, box, bank, [distance * scale for scale in (0.8, 0.92, 1.04, 1.2)], focal, 0.85)
            if hits:
                return hits
        sample = frame.depth_m[::16, ::16]
        nearby = sample[np.isfinite(sample) & (sample >= 0.10) & (sample <= 0.65)]
        distances = [140, 200, 290, 415]
        if len(nearby) >= 10:
            distances = np.quantile(nearby, [0.15, 0.35, 0.55, 0.8]) * 1000
        return _template_candidates(gray, (0, 0, w, h), bank, distances, focal, 0.89)

    @staticmethod
    def _choose(frame, candidates, regions, port, scene_scale, focal):
        evaluated = []
        for candidate in candidates:
            pixel = candidate.centre / scene_scale
            point = _surface(frame, pixel)
            if point is None:
                continue
            apparent_mm = candidate.side / focal * point[2]
            if not candidate.width_mm * 0.52 <= apparent_mm <= candidate.width_mm * 1.55:
                continue
            if port and not _identify_finger(port, candidate, point[2], regions):
                continue
            evaluated.append((candidate, pixel, point))
        if not evaluated:
            return None
        evaluated.sort(key=lambda hit: hit[0].score, reverse=True)
        candidate, pixel, point = evaluated[0]
        for rival, _, _ in evaluated[1:]:
            if (rival.score >= candidate.score - 0.065
                    and np.linalg.norm(rival.centre - candidate.centre) > min(candidate.side, rival.side) * 0.58):
                return None
        h, w = frame.rgb.shape[:2]
        x, y = pixel / [w - 1, h - 1]
        return VisualMatch(float(x), float(y), point, float(candidate.score))
