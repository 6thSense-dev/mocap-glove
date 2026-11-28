"""Find individual visible TDK packages in the live RGB image."""

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from receiver_dense_inference import dense_window_votes
from receiver_photo_model import INPUT_SIDE, WEIGHTS, _window, receiver_network


VERIFIER_WEIGHTS = "receiver-verifier-weights.safetensors"
HARD_NEGATIVE_WEIGHTS = "receiver-verifier-refined.safetensors"
FRONT_CAMERA_WEIGHTS = "receiver-frontcam-weights.safetensors"
PACKAGE_WIDTH_M = 0.012
MIN_FACE_WIDTH = 9.0
_PATCH_AXIS = (np.arange(INPUT_SIDE) + .5) / INPUT_SIDE - .5
_FACE_CORE = np.hypot(_PATCH_AXIS[:, None], _PATCH_AXIS) <= .25


@dataclass(frozen=True)
class ReceiverDetection:
    x: float
    y: float
    width: float
    confidence: float


def _frame_widths(frame, scale, shortest_side):
    # Bracket the projected package width for fingers at different distances.
    depth = frame.depth_m[::12, ::12]
    valid = depth[np.isfinite(depth) & (depth >= 0.12) & (depth <= 0.80)]
    focal = float(np.sqrt(frame.K[0, 0] * frame.K[1, 1]))
    width = 0.052 * shortest_side
    if valid.size and np.isfinite(focal) and focal > 0:
        # The glove may occupy a small part of the frame in front of a desk.
        projected = PACKAGE_WIDTH_M * focal * scale / float(np.quantile(valid, .13))
        width = max(width, projected)
    return np.unique(np.clip(width * np.array([.74, 1.01, 1.37, 1.70]),
                             MIN_FACE_WIDTH, 0.23 * shortest_side))


def _cluster_votes(votes, width, shape, limit):
    points = np.concatenate([xy for xy, _ in votes])
    if len(points) < 2:
        return []
    scores = np.concatenate([values for _, values in votes])
    cell = width * .12
    x, y = (points / cell).astype(int).T
    accumulator = np.zeros(tuple(np.ceil(np.asarray(shape) / cell).astype(int)), np.float32)
    np.add.at(accumulator, (y, x), scores)
    support = cv2.GaussianBlur(accumulator, (5, 5), 1.1, borderType=cv2.BORDER_CONSTANT)
    maxima = (support > .20) & (support == cv2.dilate(support, np.ones((5, 5), np.uint8)))
    yy, xx = np.where(maxima)
    order = np.argsort(support[yy, xx])[::-1][:2 * limit]
    accepted = []
    for bin_x, bin_y in np.column_stack((xx[order], yy[order])):
        near = np.sum((points - (np.array([bin_x, bin_y]) + .5) * cell) ** 2, axis=1) <= (.27 * width) ** 2
        if np.count_nonzero(near) < 2:
            continue
        point = np.average(points[near], axis=0, weights=scores[near])
        if all(np.linalg.norm(point - previous) >= .51 * width for _, previous in accepted):
            accepted.append((float(support[bin_y, bin_x]), point))
        if len(accepted) >= limit:
            break
    return accepted


def _proposals(rgb, width, network, mx, limit):
    votes = [dense_window_votes(rgb, multiplier * width, network, mx, minimum_score=.80)
             for multiplier in (1.44, 1.92)]
    return _cluster_votes(votes, width, rgb.shape[:2], limit)


def _local_proposals(rgb, hints, default_width, network, mx):
    height, columns = rgb.shape[:2]
    positions = np.asarray([xy for xy, _ in hints])
    widths = np.clip([width for _, width in hints], .71 * default_width, 1.53 * default_width)
    width = float(np.median(widths))
    reach = 3.4 * width
    origin = np.maximum(0, np.floor(positions.min(axis=0) - reach)).astype(int)
    x0, y0 = origin
    x1, y1 = np.minimum((columns, height), np.ceil(positions.max(axis=0) + reach)).astype(int)
    crop = rgb[y0:y1, x0:x1]
    if min(crop.shape[:2]) < MIN_FACE_WIDTH:
        return []
    local = positions - origin
    return [(strength, center + origin, side)
            for side in (.83 * width, 1.14 * width, 1.52 * width)
            for strength, center in _proposals(crop, side, network, mx, limit=35)
            if np.any(np.linalg.norm(local - center, axis=1) <= 2.55 * widths)]


def _verified(rgb, proposals, network, mx):
    centers = np.asarray([location for _, location, _ in proposals])
    widths = np.asarray([width for _, _, width in proposals])
    windows = widths[:, None] * np.asarray([1.44, 1.76, 2.10])
    patches = np.stack([_window(rgb, center, side)
                        for center, sides in zip(centers, windows) for side in sides])
    # The receiver is unchanged if the phone is rotated. Confirm a proposal
    # in multiple orientations so a single lucky crop does not drive it.
    probes = np.stack([np.rot90(patches, k, axes=(1, 2)) for k in range(4)])
    inputs = mx.array(probes.reshape(-1, INPUT_SIDE, INPUT_SIDE, 3))
    verifier, refinement = network if isinstance(network, tuple) else (network, None)
    confidence, corrections = _verification(verifier, inputs, windows, mx)
    if refinement is not None:
        alternate_confidence, alternate_corrections = _verification(refinement, inputs, windows, mx)
        weights = np.square(confidence) / np.maximum(1e-6, np.square(confidence) + np.square(alternate_confidence))
        corrections = corrections * weights[..., None] + alternate_corrections * (1 - weights[..., None])
        confidence = .73 * np.maximum(confidence, alternate_confidence) + .27 * np.minimum(confidence, alternate_confidence)
    positions = centers[:, None, :] + corrections
    strength = np.median(confidence, axis=1)
    relocate = np.average(corrections, axis=1)
    movement = np.linalg.norm(relocate, axis=1) / widths
    variance = np.linalg.norm(corrections - relocate[:, None], axis=2).max(axis=1) / widths
    valid = (strength >= .66) & (variance <= .29) & (movement <= .45)
    if not np.any(valid):
        return []
    positions = np.sum(positions * confidence[..., None], axis=1) / np.maximum(1e-6, confidence.sum(axis=1)[:, None])
    return list(zip(strength[valid], positions[valid], widths[valid]))


def _verification(network, inputs, windows, mx):
    inference = network(inputs)
    scores = np.asarray(mx.sigmoid(inference[:, 2])).reshape(4, *windows.shape)
    offsets = np.asarray(inference[:, :2]).reshape(4, *windows.shape, 2)
    rotations = np.asarray([[[1., 0.], [0., 1.]], [[0., 1.], [-1., 0.]],
                            [[-1., 0.], [0., -1.]], [[0., -1.], [1., 0.]]])
    unrotated = np.einsum('rnwi,rij->rnwj', offsets, rotations)
    weights = np.square(scores)[..., None]
    corrections = (unrotated * weights).sum(axis=0) / np.maximum(1e-6, weights.sum(axis=0))
    return np.median(scores, axis=0), corrections * windows[..., None]


def _surface_score(rgb, xy, face):
    # The top of a visible coil has a relatively even surface. Keep this
    # check colour-neutral so a bright reflection remains a possible coil.
    core = _window(rgb, xy, face)[_FACE_CORE]
    lightness = core @ np.asarray([.2126, .7152, .0722])
    low, high = np.quantile(lightness, (.10, .90))
    chroma = np.median(np.ptp(core, axis=1))
    texture_penalty = .20 * np.clip((high - low - .18) / .37, 0., 1.)
    color_penalty = .13 * np.clip((chroma - .16) / .29, 0., 1.)
    return float(1 - texture_penalty - color_penalty)


class IndependentReceiverDetector:
    def __init__(self, folder, receiver_model=None):
        self.folder = Path(folder)
        self._proposal_model = receiver_model
        self._runtime = None
        self._revision = None

    def available(self):
        """Check whether the local detector has a usable set of weight files."""
        return ((self.folder / FRONT_CAMERA_WEIGHTS).is_file()
                or ((self.folder / WEIGHTS).is_file() and (self.folder / VERIFIER_WEIGHTS).is_file()))

    def _load(self):
        front_camera = self.folder / FRONT_CAMERA_WEIGHTS
        proposal = self.folder / WEIGHTS
        verifier = self.folder / VERIFIER_WEIGHTS
        refinement = self.folder / HARD_NEGATIVE_WEIGHTS
        try:
            if front_camera.is_file():
                revision = (FRONT_CAMERA_WEIGHTS, front_camera.stat().st_mtime_ns)
                if revision == self._revision:
                    return self._runtime
                import mlx.core as mx
                import mlx.nn as nn

                network = receiver_network(mx, nn)
                network.load_weights(str(front_camera))
                self._runtime = (network, (network, None), mx)
                self._revision = revision
                return self._runtime

            refinement_seen = refinement.stat().st_mtime_ns if refinement.is_file() else None
            revision = (proposal.stat().st_mtime_ns, verifier.stat().st_mtime_ns, refinement_seen)
            if revision == self._revision:
                return self._runtime
            import mlx.core as mx
            import mlx.nn as nn

            existing = self._proposal_model._load() if self._proposal_model is not None else None
            if existing is None:
                network = receiver_network(mx, nn)
                network.load_weights(str(proposal))
            else:
                network = existing[0]
            check = receiver_network(mx, nn)
            check.load_weights(str(verifier))
            alternate = None
            if refinement_seen is not None:
                alternate = receiver_network(mx, nn)
                alternate.load_weights(str(refinement))
            self._runtime = (network, (check, alternate), mx)
            self._revision = revision
        except (ImportError, OSError, ValueError, RuntimeError):
            return None
        return self._runtime

    def prewarm(self):
        runtime = self._load()
        if runtime is not None:
            proposal, verification, mx = runtime
            patch = mx.zeros((48, INPUT_SIDE, INPUT_SIDE, 3), dtype=mx.float32)
            mx.eval(proposal(patch), *(model(patch) for model in verification if model is not None))

    def detect(self, frame, hints=(), *, global_search=False):
        """Return fresh, unlabeled receiver centers and widths in native RGB pixels.

        Supply center and width hints for a local search. An empty hint list or
        global_search=True also searches the full frame, including outside the
        last pose. A receiver needs no PREMO, hand, or depth match.
        """
        runtime = self._load()
        if runtime is None:
            return ()
        try:
            proposal, verifier, mx = runtime
            scale = min(1.0, 960 / max(frame.rgb.shape[:2]))
            rgb = cv2.resize(frame.rgb, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else frame.rgb
            height, width = rgb.shape[:2]
            local = [(np.asarray(xy, dtype=float) * scale, size * scale) for xy, size in hints
                     if (np.isfinite([*xy, size]).all() and MIN_FACE_WIDTH <= size * scale <= .36 * min(height, width)
                         and 0 <= xy[0] * scale < width and 0 <= xy[1] * scale < height)]
            widths = _frame_widths(frame, scale, min(height, width))
            if local and not global_search:
                proposals = _local_proposals(rgb, local, widths[min(1, len(widths) - 1)], proposal, mx)
            else:
                proposals = [(strength, xy, side)
                             for side in widths
                             for strength, xy in _proposals(rgb, side, proposal, mx, limit=30)]
            if not proposals:
                return ()
            matches = _verified(rgb, proposals, verifier, mx)
            if self._revision[0] == FRONT_CAMERA_WEIGHTS:
                matches = [(confidence * _surface_score(rgb, xy, face), xy, face)
                           for confidence, xy, face in matches]
                matches = [item for item in matches if item[0] >= .75]
            detections = []
            accepted = []
            for confidence, xy, face in sorted(matches, key=lambda item: -item[0]):
                if not (0 <= xy[0] < width and 0 <= xy[1] < height):
                    continue
                if any(np.linalg.norm(xy - other) < .60 * min(face, previous) for other, previous in accepted):
                    continue
                detections.append(ReceiverDetection(float(xy[0] / scale), float(xy[1] / scale),
                                                    float(face / scale), float(confidence)))
                accepted.append((xy, face))
            return tuple(detections)
        except (cv2.error, RuntimeError, ValueError, TypeError):
            return ()
