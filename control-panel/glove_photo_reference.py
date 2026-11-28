"""Locate this glove using labelled ordinary photos and current camera depth."""

from dataclasses import dataclass
import json
from pathlib import Path

import cv2
import numpy as np

from iphone_coil_geometry import TAG_IDS, depth_point


@dataclass(frozen=True)
class _Photo:
    centers: dict
    radii: dict
    points: np.ndarray
    owners: np.ndarray
    descriptors: np.ndarray


def _reduced(gray, limit):
    scale = min(1., limit / max(gray.shape))
    if scale != 1.:
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return gray, scale


def _labels(view, shape):
    entries = view.get("points")
    if not isinstance(entries, dict) or len(entries) > len(TAG_IDS):
        return {}
    h, w = shape
    points = {}
    for port in TAG_IDS:
        point = entries.get(str(port))
        if (isinstance(point, list) and len(point) == 2
                and all(type(value) in (float, int) for value in point)
                and 0 <= point[0] < w and 0 <= point[1] < h):
            points[port] = np.asarray(point, dtype=np.float32)
    return points


def _load_view(view, directory):
    name = view.get("file") if isinstance(view, dict) else None
    if not isinstance(name, str) or not name or Path(name).name != name or "\0" in name:
        return None
    path = directory / name
    if path.suffix.lower() not in {".jpg", ".jpeg", ".png"} or path.is_symlink():
        return None
    if not path.is_file() or path.stat().st_size > 24_000_000:
        return None
    gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if gray is None or min(gray.shape) < 32 or gray.size > 24_000_000:
        return None
    centers = _labels(view, gray.shape)
    if len(centers) < 2:
        return None
    gray, scale = _reduced(gray, 1400)
    centers = {port: point * scale for port, point in centers.items()}
    supplied_radii = view.get("radii", {})
    supplied_radii = supplied_radii if isinstance(supplied_radii, dict) else {}
    radii = {}
    mask = np.zeros(gray.shape, np.uint8)
    for port, center in centers.items():
        nearest = min(np.linalg.norm(center - other) for key, other in centers.items() if key != port)
        radius = supplied_radii.get(str(port))
        if type(radius) not in (float, int) or not 8 <= radius <= max(gray.shape) / scale / 5:
            radius = 0.085 * max(gray.shape) / scale
        radius = min(radius * scale, 0.46 * nearest)
        if radius < 9:
            continue
        radii[port] = radius
        cv2.circle(mask, tuple(np.round(center).astype(int)), round(radius), 255, -1)
    feature = cv2.SIFT_create(nfeatures=750, contrastThreshold=0.023)
    keys, descriptors = feature.detectAndCompute(gray, mask)
    if descriptors is None or len(keys) < 8 or len(radii) < 2:
        return None
    points = np.asarray([key.pt for key in keys], dtype=np.float32)
    ports = np.array(list(radii), dtype=int)
    owned_by = np.argmin(np.linalg.norm(points[:, None, :] - [centers[port] for port in ports], axis=2), axis=1)
    owners = ports[owned_by]
    return _Photo(centers, radii, points, owners, descriptors)


def _pairs(matcher, a, b, ratio):
    if len(a) < 2 or len(b) < 2:
        return {}
    confident = [first for first, second in matcher.knnMatch(a, b, k=2) if first.distance < ratio * second.distance]
    distinct = {}
    for match in sorted(confident, key=lambda hit: hit.distance):
        distinct.setdefault(match.trainIdx, match.queryIdx)
    return distinct


def _fit(photo, points, desc, matcher):
    hits = _pairs(matcher, photo.descriptors, desc, 0.78)
    if len(hits) < 8:
        return None
    source, target = np.asarray(list(hits.values())), np.asarray(list(hits))
    transform, inliers = cv2.estimateAffine2D(photo.points[source], points[target], method=cv2.RANSAC,
                                              ransacReprojThreshold=5., maxIters=1500)
    if transform is None or inliers is None or not np.all(np.isfinite(transform)):
        return None
    accepted = inliers.reshape(-1).astype(bool)
    inlier_ports = photo.owners[source[accepted]]
    _, counts = np.unique(inlier_ports, return_counts=True)
    if len(inlier_ports) < 8:
        return None
    if np.count_nonzero(counts >= 3) < 2:
        # Look-alike receivers may only be distinguishable after locating the transmitter.
        premo = accepted & (photo.owners[source] == 0)
        seed = photo.points[source[premo]]
        if len(seed) < 10 or min(np.ptp(seed, axis=0)) < 0.35 * photo.radii[0]:
            return None
        transform, _ = cv2.estimateAffinePartial2D(seed, points[target[premo]], method=cv2.LMEDS)
        if transform is None:
            return None
    linear = transform[:, :2]
    largest, smallest = np.linalg.svd(linear, compute_uv=False)
    if smallest < 0.18 or largest > 4.5 or largest / smallest > 2.2 or np.linalg.det(linear) <= 0:
        return None
    return transform


def _fit_from_premo(photo, points, desc, matcher, target):
    if 0 not in photo.centers:
        return None
    receivers = np.flatnonzero(photo.owners != 0)
    hits = _pairs(matcher, photo.descriptors[receivers], desc, 0.84)
    if len(hits) < 6:
        return None
    owned = receivers[list(hits.values())]
    ports = photo.owners[owned]
    source = photo.points[owned] - photo.centers[0]
    measured = points[list(hits)] - target
    length2 = np.einsum("ij,ij->i", source, source)
    usable = length2 > 80 ** 2
    if not np.any(usable):
        return None

    # A verified PREMO position supplies the translation. A corresponding feature
    # on a receiver supplies a trial scale and rotation around that position.
    x, y = source[usable].T
    u, v = measured[usable].T
    a = (x * u + y * v) / length2[usable]
    b = (x * v - y * u) / length2[usable]
    zoom = np.hypot(a, b)
    usable_zoom = (0.18 <= zoom) & (zoom <= 4.5)
    a, b = a[usable_zoom], b[usable_zoom]
    if not len(a):
        return None
    x, y = source.T
    errors = np.hypot(a[:, None] * x - b[:, None] * y - measured[:, 0],
                      b[:, None] * x + a[:, None] * y - measured[:, 1])
    limits = np.clip(0.026 * np.linalg.norm(measured, axis=1), 6, 22)
    inliers = errors < limits
    supported_parts = sum(np.count_nonzero(inliers[:, ports == port], axis=1) >= 2 for port in np.unique(ports))
    supported_features = np.count_nonzero(inliers, axis=1)
    best = np.lexsort((supported_features, supported_parts))[-1]
    keep = inliers[best]
    if supported_parts[best] < 2 or supported_features[best] < 6:
        return None
    x, y = source[keep].T
    u, v = measured[keep].T
    norm = float(length2[keep].sum())
    real = float((x @ u + y @ v) / norm)
    imaginary = float((x @ v - y @ u) / norm)
    linear = np.array([[real, -imaginary], [imaginary, real]])
    return np.column_stack((linear, target - linear @ photo.centers[0]))


def _verify(photo, port, transform, points, desc, scale, frame, matcher):
    transform_xy, shift = transform[:, :2], transform[:, 2]
    center = photo.centers[port]
    projected = transform_xy @ center + shift
    radius = photo.radii[port] * np.linalg.norm(transform_xy, ord=2)
    local = np.flatnonzero(np.linalg.norm(points - projected, axis=1) < 1.45 * radius + 6)
    trained = np.flatnonzero(photo.owners == port)
    hits = _pairs(matcher, photo.descriptors[trained], desc[local], 0.80)
    if len(hits) < 4:
        return None
    source = photo.points[trained[list(hits.values())]]
    target = points[local[list(hits)]]
    offsets = target - (source @ transform_xy.T + shift)
    support = np.linalg.norm(offsets, axis=1) <= max(6., 0.20 * radius)
    core = np.linalg.norm(source - center, axis=1) < 0.68 * photo.radii[port]
    if (np.count_nonzero(support) < 4 or np.count_nonzero(support & core) < 2
            or min(np.ptp(source[support], axis=0)) < 0.17 * photo.radii[port]):
        return None
    pixel = (projected + np.median(offsets[support], axis=0)) / scale
    at_center = depth_point(frame, (*pixel, 1.))
    if at_center is None:
        return None
    nearby = (depth_point(frame, (*point, 1.)) for point in target[support & core][:6] / scale)
    if sum(depth is not None and abs(depth[2] - at_center[2]) < 24 for depth in nearby) < 2:
        return None
    return tuple(map(float, pixel)), int(np.count_nonzero(support))


class GlovePhotoReference:
    """Match views from manifest.json, using marked pixel coordinates before resizing.

    Each view needs at least two visible marked parts to distinguish similar receivers.
    An optional radii object specifies a tight feature-search radius per marked part.
    Write the manifest after copying or changing the reference photos.
    """

    def __init__(self, folder: Path):
        self.folder = Path(folder).resolve()
        self._stamp = None
        self._views = ()

    def _refresh(self):
        manifest = self.folder / "manifest.json"
        try:
            if manifest.is_symlink() or manifest.stat().st_size > 16_384:
                raise ValueError("Invalid glove photo manifest")
            stamp = manifest.stat().st_mtime_ns
            if stamp == self._stamp:
                return
            self._stamp = stamp
            info = json.loads(manifest.read_text())
            if not isinstance(info, dict) or not isinstance(info.get("views"), list):
                raise ValueError("Missing glove photo views")
            photos = []
            for view in info["views"][:8]:
                photo = _load_view(view, self.folder)
                if photo is not None:
                    photos.append(photo)
            self._views = tuple(photos)
        except (OSError, ValueError, cv2.error):
            self._views = ()
            self._stamp = None

    @property
    def ready(self):
        self._refresh()
        return bool(self._views)

    def match(self, frame, *, premo=None):
        if not self.ready:
            return {}
        gray, scale = _reduced(cv2.cvtColor(frame.rgb, cv2.COLOR_RGB2GRAY), 1200)
        sift = cv2.SIFT_create(nfeatures=2000, contrastThreshold=0.023)
        keys, desc = sift.detectAndCompute(gray, None)
        if desc is None or len(keys) < 8:
            return {}
        points = np.asarray([key.pt for key in keys], dtype=np.float32)
        matcher = cv2.BFMatcher(cv2.NORM_L2)
        source = np.asarray(premo) * scale if premo is not None else None
        verified = []
        for photo in self._views:
            transforms = [_fit(photo, points, desc, matcher)]
            if source is not None and 0 in photo.centers:
                constrained = _fit_from_premo(photo, points, desc, matcher, source)
                if constrained is not None:
                    transforms.append(constrained)
            for transform in transforms:
                if transform is None:
                    continue
                if source is not None and 0 in photo.centers:
                    projected = transform[:, :2] @ photo.centers[0] + transform[:, 2]
                    if np.linalg.norm(projected - source) > 0.07 * max(gray.shape):
                        continue
                matches = {}
                support = 0
                for port in photo.radii:
                    found = _verify(photo, port, transform, points, desc, scale, frame, matcher)
                    if found is not None:
                        matches[port], evidence = found
                        support += evidence
                if len(matches) >= 2:
                    verified.append((matches, support))
        if not verified:
            return {}
        verified.sort(key=lambda item: (len(item[0]), item[1]), reverse=True)
        best, strength = verified[0]
        disputed = set()
        for rival, evidence in verified[1:]:
            if len(rival) == len(best) and evidence >= 0.8 * strength:
                disputed.update(port for port in best.keys() & rival.keys()
                                if np.linalg.norm(np.subtract(best[port], rival[port])) > 16)
        unambiguous = {port: point for port, point in best.items() if port not in disputed}
        return unambiguous if len(unambiguous) >= 2 else {}
