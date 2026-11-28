"""Identify individual receiver boards from photo evidence and glove geometry."""

from dataclasses import dataclass
import json
from pathlib import Path

import cv2
import numpy as np

from iphone_coil_geometry import depth_point
from receiver_photo_model import _visible_face


@dataclass(frozen=True)
class _View:
    points: dict
    radius: float
    features: np.ndarray
    descriptors: np.ndarray
    patch: np.ndarray


def _track_points(entry, width, height):
    labels = entry.get("points")
    if not isinstance(labels, dict):
        return {}
    points = {}
    for port in range(6):
        point = labels.get(str(port))
        if (isinstance(point, list) and len(point) == 2
                and all(type(value) in (int, float) for value in point)
                and 0 <= point[0] < width and 0 <= point[1] < height):
            points[port] = np.asarray(point, dtype=float)
    return points


def _crop(image, centre, radius):
    height, width = image.shape[:2]
    x, y = np.round(centre).astype(int)
    r = round(radius)
    left, top = max(0, x - r), max(0, y - r)
    return image[top:min(height, y + r), left:min(width, x + r)], np.asarray((left, top))


def _features(sift, image, mask=None):
    coordinates, descriptors = sift.detectAndCompute(image, mask)
    if descriptors is None:
        return np.empty((0, 2)), None
    return np.asarray([point.pt for point in coordinates]), descriptors


def _photo(folder, entry):
    name = entry.get("file")
    if not isinstance(name, str) or Path(name).name != name:
        return None
    path = folder / name
    if (path.suffix.lower() not in {".jpg", ".jpeg", ".png"} or path.is_symlink()
            or not path.is_file() or path.stat().st_size > 24_000_000):
        return None
    gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if gray is None or gray.size > 24_000_000:
        return None
    points = _track_points(entry, gray.shape[1], gray.shape[0])
    if 0 not in points or len(points) < 4:
        return None
    return gray, points, entry.get("radii")


def _view(photo, sift, port):
    gray, points, radii = photo
    center = points.get(port)
    if center is None:
        return None
    radius = radii.get(str(port)) if isinstance(radii, dict) else None
    if radius is None:
        radius = 0.045 * max(gray.shape)
    if type(radius) not in (int, float) or not 15 <= radius <= 0.12 * max(gray.shape):
        return None
    board_axis = points[0] - center
    length = np.linalg.norm(board_axis)
    if length < 2 * radius:
        return None
    board_axis /= length
    if port == 1:
        # The thumb PCB is mounted obliquely to its ray toward the wrist.
        x, y = board_axis
        board_axis = np.asarray((0.94 * x - 0.34 * y, 0.34 * x + 0.94 * y))
    crop, origin = _crop(gray, center, radius * 2.1)
    rows, cols = np.indices(crop.shape)
    x, y = center - origin
    along = (cols - x) * board_axis[0] + (rows - y) * board_axis[1]
    across = -(cols - x) * board_axis[1] + (rows - y) * board_axis[0]
    mask = np.uint8((along > -0.74 * radius) & (along < 1.86 * radius)
                    & (np.abs(across) < 0.68 * radius)) * 255
    features, descriptors = _features(sift, crop, mask)
    if descriptors is None or len(features) < 8:
        return None
    side = round(1.72 * radius)
    patch = cv2.getRectSubPix(gray, (side, side), tuple(map(float, center)))
    patch = cv2.resize(patch, (56, 56), interpolation=cv2.INTER_AREA)
    return _View(points, float(radius), features + origin - center, descriptors, patch)


def _project(view, premo, known, port):
    ports = sorted((view.points.keys() & known.keys()) - {0, 1, port})
    if len(ports) < 2:
        return None
    source = np.asarray([view.points[port] - view.points[0] for port in ports])
    target = np.asarray([known[port] - premo for port in ports])
    lengths = np.sum(source * source, axis=1)
    divisor = float(lengths.sum())
    if divisor == 0:
        return None
    a = float(np.sum(source * target) / divisor)
    b = float(np.sum(source[:, 0] * target[:, 1] - source[:, 1] * target[:, 0]) / divisor)
    scale = float(np.hypot(a, b))
    if not 0.19 <= scale <= 3.0:
        return None
    linear = np.asarray(((a, -b), (b, a)))
    residual = np.linalg.norm(source @ linear.T - target, axis=1)
    radius = view.radius * scale
    if np.median(residual) > 0.9 * radius or np.max(residual) > 1.7 * radius:
        return None
    floated = (view.points[port] - view.points[0]) @ linear.T + premo
    return floated, radius, scale, linear


def _dark_surface(gray, point, radius):
    crop, _ = _crop(gray, point, max(3, 0.19 * radius))
    if not crop.size:
        return False
    low, high = np.quantile(crop, (0.1, 0.9))
    return 28 <= low <= high <= 112 and high - low <= 26


class ReceiverPhotoAnchor:
    """Confirm a missing board without requiring the full glove layout."""

    def __init__(self, folder):
        self.folder = Path(folder).resolve()
        self._stamp = None
        self._photos = ()
        self._views = {}
        self._sift = cv2.SIFT_create(nfeatures=1200, contrastThreshold=0.009)
        self._matcher = cv2.BFMatcher(cv2.NORM_L2)

    def _refresh(self):
        manifest = self.folder / "manifest.json"
        try:
            stat = manifest.stat()
            if manifest.is_symlink() or stat.st_size > 16_384:
                raise ValueError("Invalid glove photo manifest.")
            if stat.st_mtime_ns == self._stamp:
                return
            entries = json.loads(manifest.read_text()).get("views", [])
            self._photos = tuple(photo for entry in entries[:8] if isinstance(entry, dict)
                                 if (photo := _photo(self.folder, entry)) is not None)
            self._views.clear()
            self._stamp = stat.st_mtime_ns
        except (OSError, AttributeError, TypeError, ValueError, cv2.error):
            self._photos = ()
            self._views.clear()
            self._stamp = None

    def match(self, frame, premo_xy, known_receivers, *, port):
        """Return native RGB coordinates only when the receiver is visible."""
        if premo_xy is None or not known_receivers or not 1 <= port <= 5:
            return None
        self._refresh()
        if not self._photos:
            return None
        if port not in self._views:
            self._views[port] = tuple(view for photo in self._photos
                                      if (view := _view(photo, self._sift, port)) is not None)
        premo = np.asarray(premo_xy, dtype=float)
        known = {other: np.asarray(point, dtype=float) for other, point in known_receivers.items()
                 if 1 <= other <= 5 and other != port}
        hypotheses = [(view, projected) for view in self._views[port]
                      if (projected := _project(view, premo, known, port)) is not None]
        if not hypotheses:
            return None
        gray = cv2.cvtColor(frame.rgb, cv2.COLOR_RGB2GRAY)
        hits = []
        for view, (centre, radius, scale, _) in hypotheses:
            hit = self._match_view(view, frame, gray, centre, radius, scale, known)
            if hit is not None:
                hits.append(hit)
        if not hits and port != 1:
            for view, (centre, radius, _, linear) in hypotheses:
                hit = _compare_board_patch(view, frame, gray, centre, radius, linear, known)
                if hit is not None:
                    hits.append(hit)
        if not hits:
            return None
        hits.sort(key=lambda hit: hit[0], reverse=True)
        score, point, width = hits[0]
        if any(other_score >= 0.81 * score and np.linalg.norm(other - point) > 0.5 * width
               for other_score, other, _ in hits[1:]):
            return None
        return tuple(map(float, point))

    def _match_view(self, view, frame, gray, centre, radius, scale, known):
        crop, origin = _crop(gray, centre, radius * 2.25)
        if min(crop.shape) < 18:
            return None
        # Upscaling the small search patch keeps the same SIFT feature scales
        # across the photo gallery and the lower-resolution camera stream.
        zoom = float(np.clip(0.95 / scale, 1, 2.1))
        query = cv2.resize(crop, None, fx=zoom, fy=zoom, interpolation=cv2.INTER_CUBIC)
        features, descriptors = _features(self._sift, query)
        if descriptors is None or len(features) < 6:
            return None
        pairs = self._matcher.knnMatch(view.descriptors, descriptors, k=2)
        good = sorted((row[0] for row in pairs if len(row) == 2 and row[0].distance < 0.82 * row[1].distance),
                      key=lambda hit: hit.distance)
        matches = {}
        for hit in good:
            matches.setdefault(hit.trainIdx, hit.queryIdx)
        if len(matches) < 5:
            return None
        reference = view.features[list(matches.values())]
        observed = features[list(matches)] / zoom + origin
        transform, inliers = cv2.estimateAffinePartial2D(reference, observed, method=cv2.RANSAC,
                                                         ransacReprojThreshold=max(1.9, 0.09 * radius),
                                                         maxIters=300, refineIters=8)
        if transform is None or inliers is None or not np.isfinite(transform).all():
            return None
        keep = inliers.ravel().astype(bool)
        inlier_points = reference[keep]
        local_scale = float(np.linalg.norm(transform[:, 0]))
        point = transform[:, 2]
        travel = float(np.linalg.norm(point - centre))
        if (keep.sum() < 5 or keep.mean() < 0.39 or min(np.ptp(inlier_points, axis=0)) < 0.25 * view.radius
                or min(np.linalg.norm(inlier_points, axis=1)) > 0.9 * view.radius
                or not 0.58 * scale <= local_scale <= 1.54 * scale or travel > 1.4 * radius
                or any(np.linalg.norm(point - other) < 1.3 * radius for other in known.values())):
            return None
        h, w = gray.shape
        margin = 0.28 * radius
        if not margin <= point[0] < w - margin or not margin <= point[1] < h - margin:
            return None
        # The local transform identifies the board. Resolve the coordinate
        # from the dark housing face observed in this frame.
        original = point
        point = next((face for proportion in (0.83, 0.66, 0.98)
                      if (face := _visible_face(gray, original, max(14, radius * proportion))) is not None
                      and np.linalg.norm(face - original) <= 0.35 * radius), None)
        if point is None:
            # An oblique face may leave no closed contour. In that case
            # require stronger correspondence around the package itself and
            # a directly visible, dark and uniform surface at the mapped point.
            core = np.linalg.norm(inlier_points, axis=1) < 0.73 * view.radius
            if keep.sum() < 8 or np.count_nonzero(core) < 3 or not _dark_surface(gray, original, radius):
                return None
            point = original
        if any(np.linalg.norm(point - other) < 1.3 * radius for other in known.values()):
            return None
        z = depth_point(frame, (*point, 1.0))
        if z is None:
            return None
        depths = [depth_point(frame, (*location, 1.0)) for location in observed[keep][:12]]
        if sum(depth is not None and abs(depth[2] - z[2]) < 27 for depth in depths) < 4:
            return None
        score = float(keep.sum()) + 0.5 * float(keep.mean()) - 1.9 * travel / radius
        return score, point, radius


def _compare_board_patch(view, frame, gray, centre, radius, linear, known):
    # Use the confirmed neighbouring boards to orient a small image search.
    # A prediction based only on the layout cannot supply a measurement.
    shape = 88
    half = (shape - 1) / 2
    step = linear * (1.72 * view.radius / view.patch.shape[0])
    transform = np.column_stack((step, centre - half * step.sum(axis=1)))
    window = cv2.warpAffine(gray, transform, (shape, shape),
                           flags=cv2.WARP_INVERSE_MAP | cv2.INTER_LINEAR)
    scores = cv2.matchTemplate(window, view.patch, cv2.TM_CCOEFF_NORMED)
    _, strength, _, (x, y) = cv2.minMaxLoc(scores)
    if strength < 0.91 or view.patch.std() < 13:
        return None
    delta = np.asarray((x, y)) - (shape - view.patch.shape[0]) / 2
    pixel = centre + step @ delta
    if any(np.linalg.norm(pixel - point) < 1.3 * radius for point in known.values()):
        return None
    if depth_point(frame, (*pixel, 1.0)) is None:
        return None
    return float(strength) * 10, pixel, radius
