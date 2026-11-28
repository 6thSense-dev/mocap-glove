"""Corroborate a TDK package centre using multiple labeled PCB photographs."""

from dataclasses import dataclass
import json
from pathlib import Path

import cv2
import numpy as np

from receiver_photo_anchor import _crop, _features, _photo, _view


_ZOOMS = (1.0, 1.3, 1.7, 2.1)
_MIN_INLIERS = 6


@dataclass(frozen=True)
class _Alignment:
    view: int
    point: np.ndarray
    strength: float


class PackageReference:
    """Locate the marked package from the features of its populated PCB."""

    def __init__(self, gallery):
        self.folder = Path(gallery)
        self._stamp = None
        self._photos = ()
        self._views = {}
        self._sift = cv2.SIFT_create(nfeatures=1200, contrastThreshold=.009)
        self._matcher = cv2.BFMatcher(cv2.NORM_L2)

    def _references(self, port):
        manifest = self.folder / "manifest.json"
        try:
            stat = manifest.stat()
            if manifest.is_symlink() or stat.st_size > 16_384:
                return ()
            stamp = stat.st_mtime_ns, stat.st_size
            if stamp != self._stamp:
                entries = json.loads(manifest.read_text())["views"]
                photos = {}
                for entry in entries[:8]:
                    if not isinstance(entry, dict):
                        continue
                    name = entry.get("file")
                    if isinstance(name, str) and name not in photos:
                        photo = _photo(self.folder, entry)
                        if photo is not None:
                            photos[name] = photo
                self._photos = tuple(photos.values())
                self._views.clear()
                self._stamp = stamp
            if port not in self._views:
                self._views[port] = tuple(view for photo in self._photos
                                          if (view := _view(photo, self._sift, port)) is not None)
        except (OSError, TypeError, KeyError, ValueError, cv2.error):
            return ()
        return self._views[port]

    def _fit(self, view, view_index, query_xy, query_features, hint, width):
        pairs = self._matcher.knnMatch(view.descriptors, query_features, k=2)
        matches = {}
        for first, second in sorted((pair for pair in pairs if len(pair) == 2),
                                    key=lambda pair: pair[0].distance):
            if first.distance < .90 * second.distance:
                matches.setdefault(first.trainIdx, first.queryIdx)
        if len(matches) < _MIN_INLIERS:
            return None
        reference = view.features[list(matches.values())]
        observed = query_xy[list(matches)]
        # Allow foreshortening from an oblique camera angle. A similarity
        # transform can map convincing solder features to the wrong centre.
        tolerance = float(np.clip(.053 * width, 2.2, 4.0))
        affine, inliers = cv2.estimateAffine2D(reference, observed, method=cv2.RANSAC,
                                               ransacReprojThreshold=tolerance,
                                               maxIters=1_000, refineIters=8)
        if affine is None or inliers is None or not np.isfinite(affine).all():
            return None
        keep = inliers.ravel().astype(bool)
        count = int(keep.sum())
        if count < _MIN_INLIERS or keep.mean() < .14:
            return None
        points = reference[keep]
        close = int(np.count_nonzero(np.linalg.norm(points, axis=1) < .85 * view.radius))
        if not close or np.ptp(points, axis=0).min() < .27 * view.radius:
            return None
        linear, centre = affine[:, :2], affine[:, 2]
        largest, smallest = np.linalg.svd(linear, compute_uv=False)
        expected_scale = width / view.radius
        if (np.linalg.det(linear) <= 0 or smallest < .34 * expected_scale
                or largest > 1.62 * expected_scale
                or np.linalg.norm(centre - hint) > 2.1 * width):
            return None
        return _Alignment(view_index, centre, count + .5 * close)

    def proposals(self, gray, hint_xy, hint_width, *, port):
        """Return a corroborated centre and evidence score, or an empty tuple.

        Coordinates and nominal package width are in the source image's
        pixels. A hint limits the search and does not count as evidence.
        """
        if not isinstance(gray, np.ndarray) or gray.ndim != 2 or gray.dtype != np.uint8:
            return ()
        try:
            height, columns = gray.shape
            hint, width = np.asarray(hint_xy, dtype=float), float(hint_width)
            if (port not in range(1, 6) or hint.shape != (2,) or not np.isfinite(hint).all()
                    or not 14 <= width <= .24 * min(gray.shape)
                    or not (0 <= hint[0] < columns and 0 <= hint[1] < height)):
                return ()
            views = self._references(port)
            if len(views) < 2:
                return ()
            crop, origin = _crop(gray, hint, 2.15 * width)
            alignments = []
            for zoom in _ZOOMS:
                query = (cv2.resize(crop, None, fx=zoom, fy=zoom, interpolation=cv2.INTER_CUBIC)
                         if zoom != 1 else crop)
                pixels, features = _features(self._sift, query)
                if features is None:
                    continue
                pixels = pixels / zoom + origin
                for index, view in enumerate(views):
                    match = self._fit(view, index, pixels, features, hint, width)
                    if match is not None and (0 <= match.point[0] < columns and 0 <= match.point[1] < height):
                        alignments.append(match)
            return self._consensus(alignments, width)
        except (TypeError, ValueError, OverflowError, cv2.error, np.linalg.LinAlgError):
            return ()

    @staticmethod
    def _consensus(alignments, width):
        strongest = sorted(alignments, key=lambda match: match.strength, reverse=True)
        candidates = []
        for anchor in strongest:
            agreeing = {}
            for match in strongest:
                if np.linalg.norm(match.point - anchor.point) <= .29 * width:
                    agreeing.setdefault(match.view, match)
            if len(agreeing) < 2:
                continue
            points = np.asarray([match.point for match in agreeing.values()])
            # Do not add evidence from a chain of nearly adjacent estimates
            # that disagree about which surface contains the package.
            if np.linalg.norm(points[:, None] - points[None, :], axis=-1).max() > .38 * width:
                continue
            strengths = [match.strength for match in agreeing.values()]
            candidates.append((sum(strengths), np.average(points, axis=0, weights=strengths)))
        if not candidates:
            return ()
        strength, point = max(candidates, key=lambda candidate: candidate[0])
        if any(score >= .75 * strength and np.linalg.norm(centre - point) > .50 * width
               for score, centre in candidates):
            return ()
        return ((point, min(.96, .5 + .012 * strength)),)
