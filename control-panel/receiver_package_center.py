"""Locate the visible TDK housing in a pose-test image at native resolution."""

from dataclasses import dataclass

import cv2
import numpy as np

from independent_receiver_detection import IndependentReceiverDetector, PACKAGE_WIDTH_M
from iphone_coil_geometry import FINGERS, depth_point
from receiver_package_reference import PackageReference


_JOIN_KERNELS = tuple(np.ones((size, size), np.uint8) for size in (3, 5))
_EDGE_SAMPLES = np.linspace(.12, .88, 9)


def _cross(a, b):
    return a[0] * b[1] - a[1] * b[0]


def _diagonal_center(quad):
    a, b, c, d = np.asarray(quad, dtype=float)
    divisor = _cross(c - a, b - d)
    return a + _cross(b - a, b - d) / divisor * (c - a) if abs(divisor) > 1e-3 else None


def _face_candidate(gray, distances, quad, proposal, width, minimum_long_side):
    sides = np.roll(quad, -1, axis=0) - quad
    lengths = np.linalg.norm(sides, axis=1)
    if lengths.min() < .28 * width or not minimum_long_side <= lengths.max() <= 1.22 * width:
        return None
    directions = sides / lengths[:, None]
    skew = float(np.max(np.abs(np.sum(directions * np.roll(directions, -1, axis=0), axis=1))))
    if skew > .71 or np.max(lengths / np.roll(lengths, 2)) > 1.56:
        return None
    center = _diagonal_center(quad)
    if center is None:
        return None
    travel = float(np.linalg.norm(center - proposal) / width)
    if travel > .48:
        return None

    # Require the fitted edges and the matte interior to be visible in this frame.
    samples = quad[:, None, :] + _EDGE_SAMPLES[None, :, None] * sides[:, None, :]
    columns, rows = np.rint(samples).astype(int).transpose(2, 0, 1)
    edge_support = distances[rows, columns] <= 2.9
    support = float(edge_support.mean())
    if support < .65 or np.count_nonzero(edge_support.mean(axis=1) >= .60) < 3:
        return None
    mask = np.zeros(gray.shape, np.uint8)
    core = np.rint(center + .63 * (quad - center)).astype(np.int32)
    cv2.fillConvexPoly(mask, core, 1)
    pixels = gray[mask != 0]
    low, median, high = np.quantile(pixels, (.1, .5, .9))
    if median > 152 or high - low > 32:
        return None
    cost = .56 * travel + .23 * skew + .23 * (high - low) / 32 + .16 * (1 - support)
    return center, float(cost)


def _fit_face(gray, proposal, width, minimum_long_side):
    """Fit a quadrilateral to the top face, including foreshortened views."""
    h, w = gray.shape
    x, y = np.rint(proposal).astype(int)
    reach = round(.95 * width)
    left, top = max(0, x - reach), max(0, y - reach)
    crop = gray[top:min(h, y + reach), left:min(w, x + reach)]
    if min(crop.shape) < 12:
        return None
    origin = np.array([left, top])
    center = proposal - origin
    smooth = cv2.GaussianBlur(crop, (3, 3), .65)
    edges = cv2.Canny(smooth, 12, 36)
    distances = cv2.distanceTransform(cv2.bitwise_not(edges), cv2.DIST_L2, 3)
    best = None
    checked = set()
    for edge in (edges, *(cv2.Canny(smooth, low, high) for low, high in ((21, 54), (32, 83), (8, 24)))):
        for closed in (edge, *(cv2.morphologyEx(edge, cv2.MORPH_CLOSE, kernel) for kernel in _JOIN_KERNELS)):
            contours, _ = cv2.findContours(closed, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
            for contour in contours:
                if cv2.contourArea(contour) < .118 * width ** 2:
                    continue
                hull = cv2.convexHull(contour)
                perimeter = cv2.arcLength(hull, True)
                for variation in (.025, .037, .053, .07):
                    quad = cv2.approxPolyDP(hull, variation * perimeter, True).reshape(-1, 2)
                    if len(quad) != 4:
                        continue
                    key = quad.tobytes()
                    if key in checked:
                        continue
                    checked.add(key)
                    result = _face_candidate(crop, distances, quad, center, width, minimum_long_side)
                    if result is not None and (best is None or result[1] < best[1]):
                        best = result
    return (best[0] + origin, best[1]) if best else None


@dataclass(frozen=True)
class _PackagePatch:
    stamp: float
    center: np.ndarray
    hint: np.ndarray
    image: np.ndarray

    @classmethod
    def capture(cls, gray, stamp, center, hint, width):
        side = round(1.30 * width) | 1
        h, w = gray.shape
        if not (side / 2 <= center[0] < w - side / 2 and side / 2 <= center[1] < h - side / 2):
            return None
        patch = cv2.getRectSubPix(gray, (side, side), tuple(center))
        return cls(stamp, center, hint, patch) if patch.std() >= 12 else None

    def match(self, gray, stamp, hint, width):
        if not 0 < stamp - self.stamp <= .32:
            return None
        shift = hint - self.hint
        if np.linalg.norm(shift) > .75 * width:
            return None
        expected = self.center + shift
        side = self.image.shape[0]
        h, w = gray.shape
        x, y = np.rint(expected).astype(int)
        r = round(side / 2 + .35 * width)
        left, top = max(0, x - r), max(0, y - r)
        window = gray[top:min(h, y + r + 1), left:min(w, x + r + 1)]
        if min(window.shape) < side:
            return None
        responses = cv2.matchTemplate(window, self.image, cv2.TM_CCOEFF_NORMED)
        _, strength, _, (dx, dy) = cv2.minMaxLoc(responses)
        if strength < .92:
            return None
        exclusion = round(.14 * width)
        responses[max(0, dy - exclusion):dy + exclusion + 1,
                  max(0, dx - exclusion):dx + exclusion + 1] = -1
        if responses.max() > strength - .045:
            return None
        found = np.array([left + dx, top + dy], dtype=float) + (side - 1) / 2
        return found if np.linalg.norm(found - expected) <= .35 * width else None


def _in_search_region(point, port, hints):
    hint, width = hints[port]
    distance = np.linalg.norm(point - hint)
    return (distance <= 1.50 * width and
            all(other == port or distance + .13 * width < np.linalg.norm(point - other_hint)
                for other, (other_hint, _) in hints.items()))


class ReceiverPackageCenters:
    """Use the initial point tracks for finger identity and search regions only."""

    def __init__(self, gallery):
        self.detector = IndependentReceiverDetector(gallery)
        self.reference = PackageReference(gallery)
        self._patches = {}

    @staticmethod
    def _resolve_face(gray, point, width, expected_width):
        for scale in (1., .82, 1.13):
            result = _fit_face(gray, point, scale * width, .76 * expected_width)
            if result is not None:
                return result
        return None

    def _direct(self, gray, port, hints, detections):
        hint, width = hints[port]
        nearby = [box for box in detections if box.confidence >= .79
                  and _in_search_region(np.array([box.x, box.y]), port, hints)]
        if not nearby:
            return None
        nearby.sort(key=lambda box: box.confidence - .07 * np.hypot(box.x - hint[0], box.y - hint[1]) / width,
                    reverse=True)
        verified = []
        for box in nearby[:2]:
            proposal = np.array([box.x, box.y])
            # Preserve the projected housing size even if the CNN voted from a larger window.
            face_width = float(np.clip(box.width, .82 * width, 1.26 * width))
            face = self._resolve_face(gray, proposal, face_width, width)
            if face is None or not _in_search_region(face[0], port, hints):
                continue
            confidence = box.confidence - .24 * face[1] - .05 * np.linalg.norm(face[0] - hint) / width
            verified.append((face[0], confidence))
        if not verified:
            return None
        best = max(verified, key=lambda candidate: candidate[1])
        if any(score > best[1] - .055 and np.linalg.norm(point - best[0]) > .36 * width
               for point, score in verified):
            return None
        return best

    def locate(self, frame, initial, *, use_previous=True):
        height, width = frame.rgb.shape[:2]
        focal = float(np.sqrt(frame.K[0, 0] * frame.K[1, 1]))
        hints = {}
        for port in FINGERS:
            track = initial.get(str(port))
            if track is None:
                continue
            xy = np.asarray(track[:2], dtype=float)
            if not (0 <= xy[0] < width and 0 <= xy[1] < height):
                continue
            point = depth_point(frame, (*xy, 1.0))
            size = PACKAGE_WIDTH_M * 1000 * focal / point[2] if point is not None else .05 * min(width, height)
            hints[port] = (xy, float(np.clip(size, 15, .20 * min(width, height))))
        points = {key: initial[key] for key in ('0',) if key in initial}
        if not hints:
            return points
        gray = cv2.cvtColor(frame.rgb, cv2.COLOR_RGB2GRAY)
        detections = self.detector.detect(frame, global_search=True)
        for port, (hint, size) in hints.items():
            appearance = self._direct(gray, port, hints, detections)
            fresh = appearance[0] if appearance is not None and appearance[1] >= .77 else None
            patch = self._patches.get(port) if use_previous else None
            nearby = patch.match(gray, frame.received_at, hint, size) if patch is not None else None
            if nearby is not None and not _in_search_region(nearby, port, hints):
                nearby = None
            if fresh is not None and nearby is not None and np.linalg.norm(fresh - nearby) > .33 * size:
                fresh, nearby = None, None
            if port == 1 and nearby is None:
                # On the oblique thumb mount, the glove seam can resemble a
                # package outline. Reacquire from PCB features whenever a
                # previously verified thumb patch cannot be matched.
                fresh = None

            carried = None
            if fresh is None and nearby is not None:
                # The previous patch suggests where to search. The face must
                # still fit this image before this point can enter the report.
                fit = self._resolve_face(gray, nearby, size, size)
                if (fit is not None and np.linalg.norm(fit[0] - nearby) <= .21 * size
                        and _in_search_region(fit[0], port, hints)):
                    carried = fit[0]

            if fresh is None and carried is None:
                for seed, _ in self.reference.proposals(gray, hint, size, port=port):
                    face = self._resolve_face(gray, seed, size, size)
                    if (face is not None and np.linalg.norm(face[0] - seed) <= .34 * size
                            and _in_search_region(face[0], port, hints)):
                        fresh = face[0]
            if fresh is not None and use_previous:
                new = _PackagePatch.capture(gray, frame.received_at, fresh, hint, size)
                if new is not None:
                    self._patches[port] = new
            center = fresh if fresh is not None else carried
            if center is not None:
                points[str(port)] = [float(center[0]), float(center[1]), 1.]
        return points
