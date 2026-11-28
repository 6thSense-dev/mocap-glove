"""Follow initialized coil points through the RGB-D video stream."""

from dataclasses import dataclass
from itertools import combinations
import math
from threading import RLock

import cv2
import numpy as np

from coil_visual_model import (
    DEFAULT_WIDTH_MM, VisualMatch, _Candidate, _bounds, _finger_regions, _identify_finger,
)
from iphone_coil_geometry import depth_point, receiver_depth_point


PATCH_SIDE = 48
MAX_APPEARANCES = 4
TRACK_IMAGE_SIDE = 1120
FLOW_FRAME_GAP = 0.45
LOCAL_RECOVERY_SECONDS = 1.25
MIN_DETECTOR_CONFIDENCE = 0.57


@dataclass
class _Track:
    pixel: np.ndarray
    depth_mm: float
    side: int
    patch: np.ndarray
    references: list[np.ndarray]
    present: bool = True
    misses: int = 0
    hardware_verified: bool = False
    seen_at: float | None = None
    premo_at_sighting: np.ndarray | None = None


def _tracking_image(rgb):
    grey = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    height, width = grey.shape
    scale = min(1., TRACK_IMAGE_SIDE / max(width, height))
    if scale < 1:
        grey = cv2.resize(grey, (round(width * scale), round(height * scale)), interpolation=cv2.INTER_AREA)
    return grey, np.array([(grey.shape[1] - 1) / (width - 1), (grey.shape[0] - 1) / (height - 1)])


def _side(port, focal, depth_mm):
    return round(DEFAULT_WIDTH_MM[port] * focal * 0.94 / depth_mm)


def _patch(grey, centre, side):
    radius = (side - 1) / 2
    x, y = centre
    height, width = grey.shape
    if not (side >= 15 and radius <= x < width - radius and radius <= y < height - radius):
        return None
    crop = cv2.getRectSubPix(grey, (side, side), (float(x), float(y)))
    if crop.std() < 7 or cv2.Laplacian(crop, cv2.CV_32F).var() < 5:
        return None
    return cv2.resize(crop, (PATCH_SIDE, PATCH_SIDE), interpolation=cv2.INTER_AREA)


def _correlation(first, second):
    return float(cv2.matchTemplate(first, second, cv2.TM_CCOEFF_NORMED)[0, 0])


def _anchors(grey, centre, side):
    left, top, right, bottom = _bounds(grey.shape, centre, 0.48 * side)
    if min(right - left, bottom - top) < 6:
        return None
    points = cv2.goodFeaturesToTrack(grey[top:bottom, left:right], maxCorners=26, qualityLevel=0.02, minDistance=3)
    return None if points is None else points.reshape(-1, 2) + np.float32([left, top])


def _flows(previous, current, anchors):
    if not anchors:
        return {}
    packed = np.concatenate(list(anchors.values())).reshape(-1, 1, 2)
    next_pts, found, _ = cv2.calcOpticalFlowPyrLK(previous, current, packed, None, maxLevel=3)
    if next_pts is None:
        return {}
    back, recovered, _ = cv2.calcOpticalFlowPyrLK(current, previous, next_pts, None, maxLevel=3)
    if back is None:
        return {}
    usable = found.ravel().astype(bool) & recovered.ravel().astype(bool)
    usable &= np.linalg.norm((packed - back).reshape(-1, 2), axis=1) < 1.45
    result = {}
    start = 0
    for port, old_pts in anchors.items():
        end = start + len(old_pts)
        kept = usable[start:end]
        if np.count_nonzero(kept) >= max(5, math.ceil(len(old_pts) * 0.5)):
            transform, inliers = cv2.estimateAffinePartial2D(
                old_pts[kept], next_pts[start:end, 0][kept], method=cv2.RANSAC, ransacReprojThreshold=1.8,
            )
            if transform is not None and np.count_nonzero(inliers) >= max(5, math.ceil(0.65 * kept.sum())):
                result[port] = transform
        start = end
    return result


def _flow_candidate(grey, previous, transform, centre):
    scale = float(np.linalg.norm(transform[:, 0]))
    if not 0.68 < scale < 1.5:
        return None
    pixel = transform[:, :2] @ centre + transform[:, 2]
    if not np.isfinite(pixel).all() or np.linalg.norm(pixel - centre) > max(55, previous.side * 1.9):
        return None
    source = centre - (previous.side - 1) / 2
    aligned = transform.copy()
    aligned[:, 2] += transform[:, :2] @ source
    crop = cv2.warpAffine(grey, aligned, (previous.side, previous.side),
                          flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
    crop = cv2.resize(crop, (PATCH_SIDE, PATCH_SIDE), interpolation=cv2.INTER_AREA)
    score = _correlation(previous.patch, crop)
    if score < 0.8:
        return None
    return pixel, min(0.985, score)


def _template_candidates(grey, box, references, side, threshold):
    left, top, right, bottom = box
    roi = grey[top:bottom, left:right]
    hits = []
    for size in sorted({round(side * scale) for scale in (0.80, 0.94, 1.0, 1.06, 1.22)}):
        if not 15 <= size <= min(roi.shape):
            continue
        for reference in references:
            patch = cv2.resize(reference, (size, size), interpolation=cv2.INTER_AREA)
            scores = cv2.matchTemplate(roi, patch, cv2.TM_CCOEFF_NORMED)
            for _ in range(2):
                _, score, _, (x, y) = cv2.minMaxLoc(scores)
                if score < threshold:
                    break
                padding = max(2, size // 2)
                scores[max(0, y - padding):y + padding + 1, max(0, x - padding):x + padding + 1] = -1
                hits.append((np.array([left + x + (size - 1) / 2, top + y + (size - 1) / 2]), score))
    return sorted(hits, key=lambda hit: hit[1], reverse=True)


def _without_collisions(measurements):
    collisions = set()
    for (a, (one, _)), (b, (other, _)) in combinations(measurements.items(), 2):
        if one.point_mm is not None and other.point_mm is not None:
            overlap = np.linalg.norm(one.point_mm - other.point_mm) < 5
        else:
            overlap = math.hypot(one.x - other.x, one.y - other.y) < 0.009
        if overlap:
            collisions.update((a, b))
    return {port: value for port, value in measurements.items() if port not in collisions}


class HybridCoilTracker:
    """Maintain coil identities with visual tracking, optional keypoints and fresh depth.

    The initializer provides observed centres in the original RGB raster. A detector
    can supply `(x_px, y_px, confidence)` per port in that same raster. Returned
    `VisualMatch` positions are normalized to `[0, 1]` across the preview pixels.
    """

    def __init__(self):
        self._lock = RLock()
        self._detector = None
        self.reset()

    def reset(self):
        with self._lock:
            self._tracks = {}
            self._grey = self._stamp = None
            self._latest = {}

    @property
    def ready(self):
        with self._lock:
            return 0 in self._tracks and len(self._tracks) >= 2

    def seeded_ports(self):
        with self._lock:
            return tuple(sorted(self._tracks))

    def last_point(self, port):
        with self._lock:
            track = self._tracks.get(port)
            return tuple(map(float, track.pixel)) if track is not None else None

    def recovery_hints(self, frame):
        """Only look near a recently observed receiver with an established ID."""
        with self._lock:
            stamp = frame.received_at
            focal = math.sqrt(float(frame.K[0, 0] * frame.K[1, 1]))
            return {port: (tuple(track.pixel), _side(port, focal, track.depth_mm))
                    for port, track in self._tracks.items()
                    if port and not track.present and track.hardware_verified and self._recent(track, stamp)}

    def recognition_hints(self, frame):
        """Locate areas to search without assuming fingers kept their original layout."""
        with self._lock:
            focal = math.sqrt(float(frame.K[0, 0] * frame.K[1, 1]))
            source = self._tracks.get(0) if 0 in self._latest else None
            hints = {}
            for port, track in self._tracks.items():
                if not port or not track.hardware_verified:
                    continue
                point = track.pixel
                if port not in self._latest and source is not None and track.premo_at_sighting is not None:
                    point = point + source.pixel - track.premo_at_sighting
                hints[port] = (tuple(point), _side(port, focal, track.depth_mm))
            return hints

    def apply_recognition(self, frame, detections):
        """Assign independently recognized receivers to known ports, then sample current depth."""
        with self._lock:
            if self._grey is None or frame.received_at != self._stamp or not detections:
                return {}
            hints = self.recognition_hints(frame)
            _, scale = _tracking_image(frame.rgb)
            appearance = _receiver_appearance(self._grey, scale, hints, self._tracks, detections, self._latest)
            assignments = _assign_detections(hints, detections, self._latest, appearance)
            if not assignments:
                return {}
            measured = {}
            for port, number in assignments.items():
                detection = detections[number]
                observation = self._observed_board(frame, port, detection, self._grey, scale)
                if observation is not None:
                    measured[port] = observation
            current = {port: (match, self._tracks[port]) for port, match in self._latest.items()}
            observed = _without_collisions({**current, **measured})
            updated = {}
            for port, (match, track) in measured.items():
                if port in observed:
                    self._tracks[port] = track
                    self._latest[port] = updated[port] = match
            return updated

    def _observed_board(self, frame, port, detection, grey, scale):
        previous = self._tracks[port]
        pixel = np.asarray((detection.x, detection.y))
        width = detection.width
        height, cols = frame.rgb.shape[:2]
        if not np.isfinite((*pixel, width)).all() or not (
                0 <= pixel[0] < cols and 0 <= pixel[1] < height and width >= 8):
            return None
        direct = depth_point(frame, (*pixel, 1.))
        point = direct if direct is not None else receiver_depth_point(frame, pixel, 0.32 * width)
        if point is None and port in self._latest and self._latest[port].point_mm is not None:
            # Retain an existing current measurement if re-centering loses depth.
            return None
        side = round(max(15, 1.20 * width * float(scale.mean())))
        patch = _patch(grey, pixel * scale, side)
        textured = patch is not None
        if not textured:
            patch = previous.patch
            side = previous.side
        source = self._tracks.get(0) if 0 in self._latest else None
        source_pixel = source.pixel if source is not None else previous.premo_at_sighting
        match = VisualMatch(float(pixel[0] / (cols - 1)), float(pixel[1] / (height - 1)), point,
                            float(detection.confidence))
        # Learn the appearance of directly recognized faces during live use too.
        references = _learn_appearance(previous.references, patch)
        depth = float(point[2]) if point is not None else previous.depth_mm
        return match, _Track(pixel, depth, side, patch, references, present=textured, hardware_verified=True,
                             seen_at=frame.received_at, premo_at_sighting=source_pixel)

    def set_detector(self, detector):
        if detector is not None and not callable(detector):
            raise TypeError("The coil keypoint detector must be callable.")
        with self._lock:
            self._detector = detector

    def seed(self, frame, landmarks, centres, *, tagged_ports=frozenset()):
        """Start over with the observed housings in one frame."""
        with self._lock:
            self.reset()
            grey, scale = _tracking_image(frame.rgb)
            accepted = self._seeds(frame, landmarks, centres, grey, scale, tagged_ports)
            return self._finish(frame, grey, accepted, learn=False)

    def add_seeds(self, frame, landmarks, centres, *, tagged_ports=frozenset()):
        """Add new housings and refresh verified tags after tracking the same frame."""
        with self._lock:
            if self._grey is None or frame.received_at != self._stamp:
                return {}
            grey, scale = _tracking_image(frame.rgb)
            accepted = self._seeds(frame, landmarks, centres, grey, scale, tagged_ports)
            current = {port: (match, self._tracks[port]) for port, match in self._latest.items()}
            unique = _without_collisions({**current, **accepted})
            added = {}
            for port, (match, track) in accepted.items():
                if port in unique:
                    if previous := self._tracks.get(port):
                        track.references = previous.references
                        track.premo_at_sighting = previous.premo_at_sighting
                    if port and 0 in unique:
                        track.premo_at_sighting = unique[0][1].pixel
                    self._tracks[port] = track
                    self._latest[port] = added[port] = match
            return added

    def reidentify_receivers(self, frame, centres):
        """Correct a shifted set of labels after a fresh, complete hardware match."""
        with self._lock:
            if self._grey is None or frame.received_at != self._stamp or 0 not in self._latest:
                return {}
            grey, scale = _tracking_image(frame.rgb)
            recognized = self._seeds(frame, {}, centres, grey, scale, centres.keys(), replace_identities=True)
            current = {0: (self._latest[0], self._tracks[0]), **recognized}
            if len(_without_collisions(current)) != len(DEFAULT_WIDTH_MM):
                return {}
            return self._finish(frame, grey, current, learn=False, replace_identities=True)

    def _seeds(self, frame, landmarks, centres, grey, scale, tagged_ports, *, replace_identities=False):
        focal = self._focal(frame, scale)
        regions = _finger_regions(frame, landmarks, scale)
        accepted = {}
        for port, xy in centres.items():
            tagged = port in tagged_ports
            previous = None if replace_identities else self._tracks.get(port)
            if port not in DEFAULT_WIDTH_MM or previous is not None and not tagged:
                continue
            point = np.asarray(xy, dtype=float)
            if point.shape == (2,):
                if port and previous is not None:
                    # A whole-glove match can confuse identical receiver housings.
                    # Keep a valid current track and check nearby identities on brief gaps.
                    if port in self._latest or self._recent(previous, frame.received_at) and (
                            np.linalg.norm((point - previous.pixel) * scale) > 1.35 * previous.side
                            or self._belongs_to_other(port, point, frame.received_at, scale)):
                        continue
                found = self._measure(port, frame, grey, scale, focal, regions, point * scale, 0.90,
                                      allow_tag_identity=tagged)
                if found is not None:
                    found[1].hardware_verified = tagged
                    accepted[port] = found
        return accepted

    @staticmethod
    def _focal(frame, scale):
        return math.sqrt(float(frame.K[0, 0]) * float(frame.K[1, 1])) * float(scale.mean())

    @staticmethod
    def _measure(port, frame, grey, scale, focal, regions, xy, score, *, allow_tag_identity=False):
        if xy.shape != (2,) or not np.isfinite(xy).all() or not math.isfinite(score):
            return None
        pixel = xy / scale
        point = depth_point(frame, (*pixel, 1.))
        if point is None:
            return None
        side = _side(port, focal, point[2])
        if port:
            candidate = _Candidate(xy, side, score, DEFAULT_WIDTH_MM[port])
            if port in regions:
                if not _identify_finger(port, candidate, point[2], regions):
                    return None
            elif not allow_tag_identity or any(
                    other.distance(xy) <= other.radius * 0.72
                    and (other.depth_mm is None or abs(other.depth_mm - point[2]) <= 28)
                    for other in regions.values()):
                return None
        patch = _patch(grey, xy, side)
        if patch is None and allow_tag_identity:
            # A confirmed package can have a plain face. Include nearby board
            # features for tracking while keeping the measurement at the same point.
            side = round(side * 1.45)
            patch = _patch(grey, xy, side)
        if patch is None:
            return None
        height, width = frame.rgb.shape[:2]
        x, y = pixel / [width - 1, height - 1]
        match = VisualMatch(float(x), float(y), point, min(1., float(score)))
        return match, _Track(pixel, float(point[2]), side, patch, [patch], seen_at=frame.received_at)

    @staticmethod
    def _recent(track, stamp):
        return (stamp is not None and track.seen_at is not None
                and 0 <= stamp - track.seen_at <= LOCAL_RECOVERY_SECONDS)

    def _belongs_to_other(self, port, pixel, stamp, scale):
        own = np.linalg.norm((pixel - self._tracks[port].pixel) * scale)
        for other_port, other in self._tracks.items():
            if other_port not in (0, port) and other.hardware_verified and self._recent(other, stamp):
                distance = np.linalg.norm((pixel - other.pixel) * scale)
                if distance < 0.7 * other.side and distance + 0.21 * other.side < own:
                    return True
        return False

    def _follow_receiver(self, port, track, frame, grey, scale, focal, transition):
        previous = track.pixel * scale
        if transition is not None:
            flow = _flow_candidate(grey, track, transition, previous)
            if flow is not None and flow[1] >= 0.87:
                found = self._receiver_measurement(port, track, frame, grey, scale, focal, *flow)
                if found is not None:
                    return found
        if not self._recent(track, frame.received_at):
            return None
        # This deliberately searches one small area, never the whole image for
        # this identity. It can recover an observed board after a missed frame.
        radius = (1.22 if track.present else 1.55) * track.side
        box = _bounds(grey.shape, previous, radius)
        references = (track.patch, *track.references)
        if not track.present:
            center = ((PATCH_SIDE - 1) / 2,) * 2
            rotated = tuple(cv2.warpAffine(track.patch, cv2.getRotationMatrix2D(center, angle, 1.0),
                                           (PATCH_SIDE, PATCH_SIDE), borderMode=cv2.BORDER_REFLECT_101)
                            for angle in (-16, -8, 8, 16))
            references += rotated
        hypotheses = _template_candidates(grey, box, references, track.side, 0.90)
        best = None
        for xy, score in hypotheses:
            if best is not None and score < best[0].confidence - 0.035:
                break
            if self._belongs_to_other(port, xy / scale, frame.received_at, scale):
                continue
            match = self._receiver_measurement(port, track, frame, grey, scale, focal, xy, score)
            if match is None:
                continue
            if best is None:
                best = match
            elif np.linalg.norm((best[1].pixel - match[1].pixel) * scale) > 0.45 * track.side:
                return None
        return best

    def _receiver_measurement(self, port, track, frame, grey, scale, focal, xy, score):
        found = self._measure(port, frame, grey, scale, focal, {}, xy, score, allow_tag_identity=True)
        if found is not None:
            return found if abs(found[1].depth_mm - track.depth_mm) <= max(26., 0.13 * track.depth_mm) else None
        pixel = xy / scale
        if score < 0.90 or depth_point(frame, (*pixel, 1.)) is not None:
            return None
        patch = _patch(grey, xy, track.side)
        if patch is None:
            return None
        height, width = frame.rgb.shape[:2]
        x, y = pixel / [width - 1, height - 1]
        # The board still has a strong image match. Retain its identity for
        # tracking, but only measure when this frame supplies its depth.
        width = _side(port, focal, track.depth_mm) / float(scale.mean())
        measured = receiver_depth_point(frame, pixel, 0.31 * width)
        if measured is not None and abs(measured[2] - track.depth_mm) > max(26., 0.13 * track.depth_mm):
            measured = None
        depth = float(measured[2]) if measured is not None else track.depth_mm
        return (VisualMatch(float(x), float(y), measured, float(score)),
                _Track(pixel, depth, track.side, patch, track.references, seen_at=frame.received_at))

    def track(self, frame, landmarks, *, learn=False):
        """Return measurements only for visually observed parts, using this frame's depth."""
        with self._lock:
            stamp = frame.received_at
            if stamp is not None and self._stamp is not None and stamp <= self._stamp:
                return dict(self._latest) if stamp == self._stamp else {}
            if not self._tracks:
                return {}
            grey, scale = _tracking_image(frame.rgb)
            focal = self._focal(frame, scale)
            regions = _finger_regions(frame, landmarks, scale)
            same_size = self._grey is not None and self._grey.shape == grey.shape
            adjacent = stamp is None or self._stamp is None or stamp - self._stamp <= FLOW_FRAME_GAP
            anchors = {}
            if same_size and adjacent:
                for port, track in self._tracks.items():
                    if track.present:
                        points = _anchors(self._grey, track.pixel * scale, track.side)
                        if points is not None and len(points) >= 5:
                            anchors[port] = points
            transitions = _flows(self._grey, grey, anchors)
            predictions = self._detector(frame, landmarks) if self._detector is not None else {}
            measurements = {}
            hardware_scan = any(track.hardware_verified for track in self._tracks.values())
            for port in DEFAULT_WIDTH_MM:
                track = self._tracks.get(port)
                if port and track is not None and track.hardware_verified:
                    hardware = self._follow_receiver(port, track, frame, grey, scale, focal, transitions.get(port))
                    if hardware is not None:
                        measurements[port] = hardware
                    continue
                if port and (port not in regions or hardware_scan and track is None):
                    continue
                if track is None and port not in predictions:
                    continue
                found = None
                if port in transitions:
                    flow = _flow_candidate(grey, track, transitions[port], track.pixel * scale)
                    if flow is not None:
                        found = self._measure(port, frame, grey, scale, focal, regions, *flow)
                predicted = predictions.get(port)
                if predicted is not None:
                    x, y, score = predicted
                    if score >= MIN_DETECTOR_CONFIDENCE:
                        detected = self._measure(port, frame, grey, scale, focal, regions,
                                                 np.array([x, y]) * scale, score)
                        # An established visual track wins over a conflicting keypoint.
                        if detected is not None and (found is None or (
                            np.linalg.norm((found[1].pixel - detected[1].pixel) * scale) <= 0.28 * found[1].side
                            and detected[0].confidence >= 0.75
                        )):
                            found = detected
                if found is None and track is not None:
                    for box, side, threshold in self._searches(grey, scale, focal, track, port, regions):
                        found = self._match_patch(port, frame, grey, scale, focal, regions, track, box, side, threshold)
                        if found is not None:
                            break
                if found is not None:
                    measurements[port] = found
            return self._finish(frame, grey, measurements, learn)

    @staticmethod
    def _searches(grey, scale, focal, track, port, regions):
        previous = track.pixel * scale
        if port:
            finger = regions[port]
            centre = (finger.tip + finger.joint) / 2
            radius = finger.radius * 1.75 + np.linalg.norm(finger.tip - finger.joint) / 2
            span = _side(port, focal, finger.depth_mm or track.depth_mm)
            yield _bounds(grey.shape, centre, radius), span, 0.79
        else:
            radius = max(30, track.side * min(4., 1.75 + track.misses * 0.4))
            yield _bounds(grey.shape, previous, radius), track.side, 0.81
            if track.misses and track.misses % 5 == 1:
                height, width = grey.shape
                yield (0, 0, width, height), track.side, 0.9

    def _match_patch(self, port, frame, grey, scale, focal, regions, track, box, side, threshold):
        references = [track.patch, *track.references]
        candidates = _template_candidates(grey, box, references, side, threshold)
        best = None
        for xy, score in candidates:
            if best is not None and score < best[0].confidence - 0.05:
                break
            match = self._measure(port, frame, grey, scale, focal, regions, xy, score)
            if match is None:
                continue
            if best is None:
                best = match
            elif np.linalg.norm((best[1].pixel - match[1].pixel) * scale) > side * 0.55:
                return None
        return best

    def _finish(self, frame, grey, measurements, learn, *, replace_identities=False):
        accepted = _without_collisions(measurements)
        for port, previous in self._tracks.items():
            if port not in accepted:
                previous.present = False
                previous.misses += 1
        for port, (match, track) in accepted.items():
            previous = self._tracks.get(port)
            if replace_identities and port and previous is not None:
                if np.linalg.norm(track.pixel - previous.pixel) > 0.55 * track.side:
                    previous = None
            if previous is not None:
                track.references = previous.references
                track.hardware_verified = track.hardware_verified or previous.hardware_verified
                track.premo_at_sighting = previous.premo_at_sighting
                if learn and match.confidence >= 0.87:
                    track.references = _learn_appearance(track.references, track.patch)
            if port and 0 in accepted:
                track.premo_at_sighting = accepted[0][1].pixel
            self._tracks[port] = track
        self._grey, self._stamp = grey, frame.received_at
        self._latest = {port: found[0] for port, found in accepted.items()}
        return dict(self._latest)


def _learn_appearance(references, patch):
    if any(_correlation(reference, patch) >= 0.97 for reference in references):
        return references
    # Preserve the verified first appearance across pose changes.
    return references[:1] + references[1:][-(MAX_APPEARANCES - 2):] + [patch]


def _receiver_appearance(grey, scale, hints, tracks, detections, current):
    """Check each missing identity against its own already-observed board face."""
    scores = np.zeros((len(hints), len(detections)))
    middle = (PATCH_SIDE - 1) / 2
    for row, (port, (origin, width)) in enumerate(hints.items()):
        if port in current:
            continue
        track = tracks[port]
        references = [track.patch] if track.patch is track.references[0] else [track.patch, track.references[0]]
        templates = [cv2.warpAffine(patch, cv2.getRotationMatrix2D((middle, middle), angle, 1.0),
                                    (PATCH_SIDE, PATCH_SIDE))[7:-7, 7:-7]
                     for patch in references for angle in range(-60, 61, 15)]
        for column, board in enumerate(detections):
            position = np.array((board.x, board.y))
            if (board.confidence < 0.72 or np.linalg.norm(position - origin) > 3.45 * width
                    or not 0.5 * width <= board.width <= 1.85 * width):
                continue
            side = max(19, round(1.53 * track.side))
            roi = cv2.getRectSubPix(grey, (side, side), tuple((position * scale).astype(float)))
            roi = cv2.resize(roi, (74, 74), interpolation=cv2.INTER_AREA)
            scores[row, column] = max(cv2.minMaxLoc(cv2.matchTemplate(
                roi, patch, cv2.TM_CCOEFF_NORMED))[1] for patch in templates)
    return scores


def _assign_detections(hints, detections, current, appearance):
    if not hints:
        return {}
    from scipy.optimize import linear_sum_assignment

    ports = tuple(hints)
    origins = np.asarray([hints[port][0] for port in ports])
    sizes = np.asarray([max(10., hints[port][1]) for port in ports])
    centers = np.asarray([(board.x, board.y) for board in detections])
    detected_sizes = np.asarray([board.width for board in detections])
    confidence = np.asarray([board.confidence for board in detections])
    distance = np.linalg.norm(origins[:, None] - centers[None, :], axis=2) / sizes[:, None]
    ratio = detected_sizes[None, :] / sizes[:, None]
    active = np.array([port in current for port in ports])
    gate = np.where(active, 0.63, 3.45)
    minimum = np.where(active[:, None], 0.84, 0.91)
    confirmed = (appearance >= 0.67) & ((distance <= 1.05) | (confidence >= 0.79))
    cost = (distance + 0.35 * np.abs(np.log(np.maximum(ratio, 0.05)))
            + 1.7 * (1 - confidence) - 2.2 * np.clip(appearance - 0.45, 0., 0.55))
    valid = ((distance <= gate[:, None]) & (ratio >= 0.50) & (ratio <= 1.85)
             & ((confidence >= minimum) | confirmed) & np.isfinite(cost))
    costs = np.column_stack((np.where(valid, cost, 99.0),
                            np.broadcast_to((gate + 0.25)[:, None], (len(ports), len(ports)))))
    rows, columns = linear_sum_assignment(costs)
    best = float(costs[rows, columns].sum())
    result = {}
    for row, column in zip(rows, columns):
        if column >= len(detections) or not valid[row, column]:
            continue
        variant = costs.copy()
        variant[row, column] = 99.0
        other_rows, other_columns = linear_sum_assignment(variant)
        # Withhold an identity when a plausible alternative assignment is too close.
        if float(variant[other_rows, other_columns].sum()) - best >= 0.19:
            result[ports[row]] = column
    return result
