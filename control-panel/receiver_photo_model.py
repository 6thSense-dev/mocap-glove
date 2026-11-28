"""Confirm look-alike receivers against the prototype photos and a visible marker."""

import json
from itertools import combinations
from pathlib import Path

import cv2
import numpy as np

from iphone_coil_geometry import depth_point


WEIGHTS = "receiver-photo-weights.safetensors"
INPUT_SIDE = 44


def receiver_network(mx, nn):
    return nn.Sequential(
        nn.Conv2d(3, 12, 5, stride=2), nn.ReLU(),
        nn.Conv2d(12, 20, 3, stride=2), nn.ReLU(),
        nn.Conv2d(20, 24, 3, stride=2), nn.ReLU(),
        lambda values: mx.flatten(values, start_axis=1),
        nn.Linear(384, 64), nn.ReLU(), nn.Linear(64, 3),
    )


def _marker_side(rgb, point):
    x, y = point
    h, w = rgb.shape[:2]
    reach = round(min(h, w) * 0.17)
    left, top = max(0, round(x) - reach), max(0, round(y) - reach)
    right, bottom = min(w, round(x) + reach), min(h, round(y) + reach)
    crop = rgb[top:bottom, left:right]
    if not crop.size:
        return None
    hsv = cv2.cvtColor(crop, cv2.COLOR_RGB2HSV)
    pale = cv2.inRange(hsv, (0, 0, 154), (179, 74, 255))
    pale = cv2.morphologyEx(pale, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(pale, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    centre = (float(x - left), float(y - top))
    for contour in contours:
        if cv2.pointPolygonTest(contour, centre, False) < 0:
            continue
        short, long = sorted(cv2.minAreaRect(contour)[1])
        if short >= 9 and long <= short * 1.6 and long < 1.65 * reach:
            return float(np.sqrt(short * long))
    return None


def _layout(directory, view):
    name = view.get("file")
    if not isinstance(name, str) or "/" in name or "\\" in name or "\0" in name:
        return None
    image = directory / name
    if (image.suffix.lower() not in {".jpg", ".jpeg", ".png"} or image.is_symlink()
            or not image.is_file() or image.stat().st_size > 24_000_000):
        return None
    bgr = cv2.imread(str(image), cv2.IMREAD_COLOR)
    if bgr is None or bgr.size > 72_000_000:
        return None
    marked = view.get("points")
    if not isinstance(marked, dict):
        return None
    points = {}
    h, w = bgr.shape[:2]
    for port in range(6):
        xy = marked.get(str(port))
        if (isinstance(xy, list) and len(xy) == 2 and all(type(n) in (int, float) for n in xy)
                and 0 <= xy[0] < w and 0 <= xy[1] < h):
            points[port] = np.asarray(xy, dtype=float)
    if 0 not in points or len(points) < 4:
        return None
    centre = points.pop(0)
    side = _marker_side(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), centre)
    if side is None:
        return None
    return tuple(points), np.asarray([(point - centre) / side for point in points.values()])


def _window(rgb, center, width):
    scale = width / INPUT_SIDE
    x, y = center - scale * (INPUT_SIDE - 1) / 2
    transform = np.array(((scale, 0, x), (0, scale, y)), dtype=np.float32)
    patch = cv2.warpAffine(rgb, transform, (INPUT_SIDE, INPUT_SIDE),
                           flags=cv2.WARP_INVERSE_MAP | cv2.INTER_LINEAR,
                           borderMode=cv2.BORDER_REFLECT)
    return patch.astype(np.float32) / 127.5 - 1


def _candidates(rgb, marker, width, layouts, network, mx):
    h, w = rgb.shape[:2]
    radii = np.concatenate([np.linalg.norm(points, axis=1) for _, points in layouts])
    step = max(12.0, width * 0.42, np.sqrt(h * w / 1800))
    gx, gy = np.meshgrid(np.arange(step * 0.4, w, step), np.arange(step * 0.4, h, step))
    grid = np.column_stack([gx.ravel(), gy.ravel()])
    reach = np.linalg.norm(grid - marker, axis=1) / width
    grid = grid[(reach > 0.60 * radii.min()) & (reach < 1.52 * radii.max())]
    return _window_candidates(rgb, grid, width, network, mx)


def _window_candidates(rgb, grid, width, network, mx):
    centers, strengths = [], []
    for side in (1.60 * width, 2.0 * width):
        for batch in np.array_split(grid, max(1, int(np.ceil(len(grid) / 128)))):
            if not len(batch):
                continue
            features = np.stack([_window(rgb, xy, side) for xy in batch])
            predicted = network(mx.array(features))
            scores = np.asarray(mx.sigmoid(predicted[:, 2]))
            shift = np.asarray(predicted[:, :2])
            accept = (scores >= 0.85) & (np.linalg.norm(shift, axis=1) < 0.42)
            centers.extend(batch[accept] + shift[accept] * side)
            strengths.extend(scores[accept])
    if len(centers) < 4:
        return []
    centers = np.asarray(centers)
    strengths = np.asarray(strengths)
    consensus = []
    for xy in centers:
        nearby = np.linalg.norm(centers - xy, axis=1) < width * 0.24
        if np.count_nonzero(nearby) >= 2:
            score = strengths[nearby].mean() * (1 + np.log1p(nearby.sum()) / 6)
            consensus.append((float(score), centers[nearby].mean(axis=0)))
    accepted = []
    for score, xy in sorted(consensus, key=lambda row: -row[0]):
        if all(np.linalg.norm(xy - prev) >= width * 0.56 for _, prev in accepted):
            accepted.append((score, xy))
        if len(accepted) >= 32:
            break
    if not accepted:
        return []
    sizes = (1.65 * width, 1.90 * width)
    patches = [_window(rgb, xy, window) for _, xy in accepted for window in sizes]
    result = network(mx.array(np.stack(patches)))
    scores = np.asarray(mx.sigmoid(result[:, 2])).reshape(-1, 2)
    offsets = np.asarray(result[:, :2]).reshape(-1, 2, 2) * np.asarray(sizes)[None, :, None]
    verified = []
    for (score, xy), confidence, correction in zip(accepted, scores, offsets):
        if (min(confidence) >= 0.81 and np.linalg.norm(correction[0] - correction[1]) < 0.20 * width
                and np.linalg.norm(correction.mean(axis=0)) < 0.27 * width):
            verified.append((score, xy + correction.mean(axis=0)))
    return verified


def _nearby_receiver(frame, rgb, gray, hints, port, scale, network, mx):
    centre, width = hints[port]
    steps = np.arange(-3, 4) * (width * 0.27)
    dx, dy = np.meshgrid(steps, steps)
    offsets = np.column_stack([dx.ravel(), dy.ravel()])
    grid = centre + offsets[np.linalg.norm(offsets, axis=1) <= 0.94 * width]
    h, w = gray.shape
    grid = grid[(grid[:, 0] > 2) & (grid[:, 0] < w - 3)
                & (grid[:, 1] > 2) & (grid[:, 1] < h - 3)]
    verified = []
    for score, candidate in _window_candidates(rgb, grid, width, network, mx):
        face = _visible_face(gray, candidate, width)
        if face is None:
            continue
        distance = np.linalg.norm(face - centre)
        if distance > 0.74 * width or any(
            other != port and np.linalg.norm(face - point) < distance + min(width, side) * 0.27
            for other, (point, side) in hints.items()
        ):
            continue
        native = tuple(map(float, face / scale))
        if depth_point(frame, (*native, 1.0)) is not None:
            verified.append((float(score - 0.22 * distance / width), face, native))
    if not verified:
        return None
    verified.sort(key=lambda choice: choice[0], reverse=True)
    strength, face, native = verified[0]
    if any(strength - score < 0.24 and np.linalg.norm(other - face) > width * 0.44
           for score, other, _ in verified[1:]):
        return None
    return native


def _assign(candidates, center, side, layouts, linear_sum_assignment, known=None):
    if len(candidates) < 3:
        return {}
    scores = np.array([row[0] for row in candidates])
    targets = (np.asarray([row[1] for row in candidates]) - center) / side
    norms = np.linalg.norm(targets, axis=1)
    angles = np.arctan2(targets[:, 1], targets[:, 0])
    proposals = []
    for ports, rays in layouts:
        reserved = [(index, known[port]) for index, port in enumerate(ports) if known and port in known]
        for ray in rays:
            scale = norms / np.linalg.norm(ray)
            turn = angles - np.arctan2(ray[1], ray[0])
            allowed = (scale >= 0.67) & (scale <= 1.39)
            for ratio, angle in zip(scale[allowed], turn[allowed]):
                c, s = np.cos(angle), np.sin(angle)
                predicted = rays @ np.array([[c, s], [-s, c]]) * ratio
                residual = np.linalg.norm(predicted[:, None] - targets[None], axis=2)
                value = 2.50 + 0.75 * (scores - 1.25)[None, :] - 1.85 * residual ** 2
                value[residual > 1.05] = -1
                if reserved:
                    if any(residual[row, col] > 1.4 for row, col in reserved):
                        continue
                    for row, col in reserved:
                        score = 3.5 - residual[row, col] ** 2
                        value[:, col] = -1
                        value[row, :] = -1
                        value[row, col] = score
                padded = np.column_stack([value, np.zeros((len(ports), len(ports)))])
                rows, columns = linear_sum_assignment(-padded)
                match = {ports[i]: j for i, j in zip(rows, columns) if j < len(candidates)}
                if len(match) >= 3:
                    proposals.append((float(padded[rows, columns].sum()), match))
    if not proposals:
        return {}
    score, best = max(proposals, key=lambda row: row[0])
    if score < 6.0:
        return {}
    ambiguous = {port for rival_score, rival in proposals if rival_score >= score - 0.75
                 for port in best.keys() & rival.keys() if best[port] != rival[port]}
    return {port: candidates[index][1] for port, index in best.items() if port not in ambiguous}


def _visible_face(gray, proposal, side):
    """Require the visible TDK face itself, not just a plausible fingertip."""
    h, w = gray.shape
    x, y = proposal
    reach = round(side * 1.03)
    left, top = max(0, round(x) - reach), max(0, round(y) - reach)
    crop = gray[top:min(h, round(y) + reach), left:min(w, round(x) + reach)]
    if min(crop.shape) < 12:
        return None
    origin = np.array([left, top])
    blurred = cv2.GaussianBlur(crop, (3, 3), 0.45)
    best = None
    for low, high in ((12, 37), (21, 54), (32, 83)):
        edges = cv2.Canny(blurred, low, high)
        closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        for outline in (edges, closed):
            contours, _ = cv2.findContours(outline, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
            for contour in contours:
                if cv2.contourArea(contour) < 0.20 * side ** 2:
                    continue
                hull = cv2.convexHull(contour)
                perimeter = cv2.arcLength(hull, True)
                for variation in (0.033, 0.051):
                    quad = cv2.approxPolyDP(hull, variation * perimeter, True)
                    if len(quad) != 4:
                        continue
                    polygon = quad.reshape(4, 2).astype(float)
                    centre = polygon.mean(axis=0)
                    distance = np.linalg.norm(centre + origin - proposal) / side
                    vectors = np.roll(polygon, 1, axis=0) - polygon
                    lengths = np.linalg.norm(vectors, axis=1)
                    if distance > 0.51 or lengths.min() < 0.42 * side or lengths.max() > 1.45 * side:
                        continue
                    unit = vectors / lengths[:, None]
                    skew = np.abs(np.sum(unit * np.roll(unit, -1, axis=0), axis=1)).max()
                    if skew > 0.57:
                        continue
                    interior = np.zeros(crop.shape, np.uint8)
                    cv2.fillConvexPoly(interior, np.rint(centre + (polygon - centre) * 0.63).astype(np.int32), 1)
                    values = crop[interior != 0]
                    dark = np.median(values)
                    contrast = np.diff(np.quantile(values, (0.10, 0.90)))[0]
                    if dark > 115 or contrast > 42:
                        continue
                    score = distance + skew * 0.2 + contrast / 150 + dark / 350
                    if best is None or score < best[0]:
                        best = (score, centre + origin)
    return None if best is None else best[1]


class ReceiverPhotoModel:
    def __init__(self, folder):
        self.folder = Path(folder).resolve()
        self._revision = None
        self._runtime = None

    def _load(self):
        manifest = self.folder / "manifest.json"
        weights = self.folder / WEIGHTS
        try:
            revision = (manifest.stat().st_mtime_ns, weights.stat().st_mtime_ns)
            if revision == self._revision:
                return self._runtime
            self._revision, self._runtime = revision, None
            if manifest.is_symlink() or weights.is_symlink() or manifest.stat().st_size > 16384:
                return None
            views = json.loads(manifest.read_text()).get("views", [])
            layouts = tuple(layout for view in views[:8] if isinstance(view, dict)
                            if (layout := _layout(self.folder, view)) is not None)
            if not layouts:
                return None
            import mlx.core as mx
            import mlx.nn as nn
            from scipy.optimize import linear_sum_assignment
            model = receiver_network(mx, nn)
            model.load_weights(str(weights))
            self._runtime = (model, mx, layouts, linear_sum_assignment)
        except (OSError, AttributeError, ValueError, TypeError, ImportError, RuntimeError, cv2.error):
            return None
        return self._runtime

    def prewarm(self):
        """Prepare the local package verifier before the first recovery."""
        runtime = self._load()
        if runtime is not None:
            model, mx, _, _ = runtime
            try:
                mx.eval(model(mx.zeros((24, INPUT_SIDE, INPUT_SIDE, 3), dtype=mx.float32)))
            except (RuntimeError, ValueError):
                return

    def match(self, frame, premo_xy):
        options = self._load()
        if options is None or premo_xy is None:
            return {}
        model, mx, layouts, assignment = options
        try:
            scale = min(1.0, 1100 / max(frame.rgb.shape[:2]))
            rgb = cv2.resize(frame.rgb, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else frame.rgb
            marker = np.asarray(premo_xy) * scale
            side = _marker_side(rgb, marker)
            if side is None:
                return {}
            candidates = _candidates(rgb, marker, side, layouts, model, mx)
            candidates = [(score, xy) for score, xy in candidates if depth_point(frame, (*tuple(xy / scale), 1.0)) is not None]
            if len(candidates) < 3:
                return {}
            positions = _assign(candidates, marker, side, layouts, assignment)
            if len(positions) < 3:
                return {}
            gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
            verified = {}
            for port, xy in positions.items():
                face = _visible_face(gray, xy, side)
                if face is not None:
                    native = tuple(map(float, face / scale))
                    if depth_point(frame, (*native, 1.0)) is not None:
                        verified[port] = native
            return verified if len(verified) >= 2 else {}
        except (cv2.error, RuntimeError, ValueError):
            return {}

    def identify(self, frame, premo_xy, detections, known):
        """Give independently recognized boards port labels during the open scan."""
        runtime = self._load()
        if runtime is None or len(detections) < 3:
            return {}
        _, _, layouts, assignment = runtime
        scale = min(1.0, 1100 / max(frame.rgb.shape[:2]))
        rgb = cv2.resize(frame.rgb, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else frame.rgb
        marker = np.asarray(premo_xy, dtype=float)
        side = _marker_side(rgb, marker * scale)
        if side is None:
            return {}
        side /= scale
        # Scores here only weight a layout of independently confirmed coil faces.
        established = {port: np.asarray(xy) for port, xy in known.items() if port}
        candidates = [(0.65 + board.confidence, np.array((board.x, board.y))) for board in detections]
        complete = _assign([candidate for candidate in candidates if candidate[0] >= 1.43],
                           marker, side, layouts, assignment)
        if len(complete) == 5:
            return {port: tuple(map(float, point)) for port, point in complete.items()}
        if len(established) == 5:
            return {}
        candidates = [(score, xy) for score, xy in candidates
                      if all(np.linalg.norm(xy - point) > 0.70 * side for point in established.values())]
        reserved = {}
        for port, point in established.items():
            reserved[port] = len(candidates)
            candidates.append((1.55, point))
        if len(candidates) < 3:
            return {}
        positions = _assign(candidates, marker, side, layouts, assignment, reserved)
        if len(positions) < 3:
            return {}
        return {port: tuple(map(float, point)) for port, point in positions.items() if port not in established}

    def match_near(self, frame, hints):
        """Find visible receiver faces near their last verified identity locations."""
        options = self._load() if hints else None
        if options is None:
            return {}
        model, mx, _, _ = options
        try:
            scale = min(1.0, 1100 / max(frame.rgb.shape[:2]))
            rgb = cv2.resize(frame.rgb, None, fx=scale, fy=scale,
                             interpolation=cv2.INTER_AREA) if scale < 1 else frame.rgb
            h, w = rgb.shape[:2]
            local = {}
            for port, (centre, native_width) in hints.items():
                point = np.asarray(centre, dtype=float) * scale
                width = native_width * scale
                if (port in range(1, 6) and point.shape == (2,)
                        and 9 <= width <= 0.36 * min(h, w)
                        and 0 <= point[0] < w and 0 <= point[1] < h):
                    local[port] = (point, width)
            gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
            recovered = {}
            for port in local:
                point = _nearby_receiver(frame, rgb, gray, local, port, scale, model, mx)
                if point is not None:
                    recovered[port] = point
            duplicates = set()
            for (port, point), (other, second) in combinations(recovered.items(), 2):
                min_gap = 0.45 * min(local[port][1], local[other][1])
                if np.linalg.norm(np.subtract(point, second)) * scale < min_gap:
                    duplicates.update((port, other))
            return {port: point for port, point in recovered.items() if port not in duplicates}
        except (cv2.error, RuntimeError, ValueError, TypeError):
            return {}
