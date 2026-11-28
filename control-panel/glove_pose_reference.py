"""Find the user-marked hardware points in a later open-hand pose."""

import json
from functools import cached_property

import cv2
import numpy as np

from glove_pose_profiles import PROFILE_NAME, profile_points, receiver_ports


def hardware_targets(ports=None):
    return ('0', *map(str, receiver_ports(ports)))


def load_hardware_profile(folder, metadata):
    """Load the original profile and marks saved together with a take."""
    path = folder / PROFILE_NAME
    declared = metadata.get('hardware_profile')
    if declared is None and not path.is_file():
        return None
    try:
        profile = json.loads(path.read_text(encoding='utf-8'))
        if profile.get('format_version') != 1:
            raise ValueError('Unsupported profile format.')
        identity = {key: profile[key] for key in ('id', 'name', 'hand')}
        if (any(not isinstance(value, str) or not value for value in identity.values())
                or identity['hand'] not in ('left', 'right') or identity['hand'] != metadata['hand']):
            raise ValueError('The recorded profile does not match the take.')
        ports = receiver_ports(profile.get('ports'))
        if declared is not None:
            if ({key: declared[key] for key in identity} != identity
                    or receiver_ports(declared.get('ports')) != ports):
                raise ValueError('The recorded profile does not match the take.')
        if 'ports' in profile or declared is not None and 'ports' in declared:
            identity['ports'] = list(ports)
        points = profile_points(profile['points'], ports)
    except (AttributeError, KeyError, OSError, TypeError, ValueError) as error:
        raise ValueError('The hardware setup saved with this take is missing or invalid.') from error
    return identity, [points[key] for key in hardware_targets(ports)]


class MarkedGloveReference:
    """Register a reference, then check each local mark independently."""

    def __init__(self, image, normalized_points, *, target_ids=hardware_targets()):
        self.image = image
        self.points = np.asarray(normalized_points) * (np.array(image.shape[::-1]) - 1)
        self.target_ids = target_ids
        self.span = float(np.linalg.norm(np.ptp(self.points, axis=0)))

    @cached_property
    def detector(self):
        return cv2.SIFT_create(nfeatures=2400)

    @cached_property
    def reference_features(self):
        # Registration relies on features near the marked parts, since the
        # work surface might remain still while the glove itself moves.
        mask = np.zeros(self.image.shape, dtype=np.uint8)
        radius = round(np.clip(self.span * .14, 22, 65))
        for point in self.points:
            cv2.circle(mask, tuple(np.round(point).astype(int)), radius, 255, -1)
        return self.detector.detectAndCompute(self.image, mask)

    def _registration(self, image):
        reference_keys, reference_descriptors = self.reference_features
        keypoints, descriptors = self.detector.detectAndCompute(image, None)
        if reference_descriptors is None or descriptors is None or len(descriptors) < 2:
            return None
        candidates = cv2.BFMatcher().knnMatch(reference_descriptors, descriptors, k=2)
        matches = sorted((pair[0] for pair in candidates if len(pair) == 2
                          and pair[0].distance < .78 * pair[1].distance), key=lambda match: match.distance)
        # One image feature can only vote for one reference feature.
        distinct = {}
        for match in matches:
            distinct.setdefault(match.trainIdx, match)
        if len(distinct) < 6:
            return None
        source = np.array([reference_keys[match.queryIdx].pt for match in distinct.values()])
        target = np.array([keypoints[match.trainIdx].pt for match in distinct.values()])
        matrix, inliers = cv2.estimateAffinePartial2D(source, target, method=cv2.RANSAC,
                                                     ransacReprojThreshold=3.5)
        if matrix is None or not np.isfinite(matrix).all():
            return None
        scale = np.linalg.norm(matrix[:, 0])
        supported = source[inliers.ravel() != 0]
        if (not .45 <= scale <= 2.2 or len(supported) < 6
                or np.linalg.norm(np.ptp(supported, axis=0)) < .24 * self.span):
            return None
        return matrix

    @staticmethod
    def _offset(scores, x, y):
        """Parabolic interpolation improves an integer-pixel match peak."""
        def peak(left, center, right):
            curvature = 2 * center - left - right
            return .5 * (right - left) / curvature if curvature > 1e-6 else 0.

        dx = peak(*scores[y, x - 1:x + 2]) if 0 < x < scores.shape[1] - 1 else 0.
        dy = peak(*scores[y - 1:y + 2, x]) if 0 < y < scores.shape[0] - 1 else 0.
        return np.array((dx, dy))

    def _patch(self, center, half, inverse_linear):
        origin = center - inverse_linear @ np.full(2, half)
        h, w = self.image.shape
        corners = origin + np.array(((0, 0), (0, 2 * half), (2 * half, 0), (2 * half, 2 * half))) @ inverse_linear.T
        if not ((corners >= 0).all() and (corners < (w - 1, h - 1)).all()):
            return None
        return cv2.warpAffine(self.image, np.column_stack((inverse_linear, origin)), (2 * half + 1,) * 2,
                              flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)

    def _match_point(self, image, center, source, inverse_linear, half, reach, *, context, minimum=.69):
        if half < 4 or reach < 3:
            return None
        template = self._patch(source, half, inverse_linear)
        # Some dark package faces have low contrast but a distinctive pattern.
        # A plain face can use the surrounding outline to locate its center.
        if template is not None and np.std(template) < 2.5 and context > half:
            half = context
            template = self._patch(source, half, inverse_linear)
        if template is None or np.std(template) < 2.5:
            return None
        h, w = image.shape
        left, top = np.maximum(np.floor(center - reach - half).astype(int), 0)
        right, bottom = np.minimum(np.ceil(center + reach + half + 1).astype(int), (w, h))
        window = image[top:bottom, left:right]
        if min(window.shape) <= 2 * half + 1:
            return None
        scores = cv2.matchTemplate(window, template, cv2.TM_CCOEFF_NORMED)
        _, best, _, (x, y) = cv2.minMaxLoc(scores)
        if best < minimum:
            return None
        # Reject ambiguous copies of the part away from the same response peak.
        duplicate = scores.copy()
        cv2.circle(duplicate, (x, y), max(3, half // 2), -1., -1)
        if float(np.max(duplicate)) > best - .055:
            return None
        return np.array((left + x + half, top + y + half)) + self._offset(scores, x, y)

    def _match_parts(self, image, matrix, predicted):
        inverse_linear = cv2.invertAffineTransform(matrix)[:, :2]
        for index, center in enumerate(predicted):
            distances = np.linalg.norm(predicted - center, axis=1)
            nearest = float(np.min(np.delete(distances, index)))
            # Search well short of neighbouring finger centers.
            reach = min(.30 * nearest, .13 * np.max(distances), 90.)
            half = int(min(.23 * nearest, .085 * np.max(distances), 24.))
            context = int(min(.31 * nearest, .12 * np.max(distances), 72.))
            yield self._match_point(image, center, self.points[index], inverse_linear, half, reach, context=context)

    def _align(self, image, matrix):
        matched = []
        predicted = cv2.transform(self.points[None], matrix)[0]
        for point in self._match_parts(image, matrix, predicted):
            if point is None:
                return None
            matched.append(point)
        return np.asarray(matched)

    def locate_parts(self, image):
        """Return individual local matches and any registered image projections."""
        if np.array_equal(self.image, image):
            points = dict(zip(self.target_ids, self.points.copy()))
            return points, points
        matrix = self._registration(image)
        if matrix is not None:
            predicted = cv2.transform(self.points[None], matrix)[0]
            projections = dict(zip(self.target_ids, predicted))
        elif image.shape == self.image.shape:
            matrix = np.eye(2, 3)
            predicted, projections = self.points, {}
        else:
            return {}, {}
        points = {key: point for key, point in zip(self.target_ids, self._match_parts(image, matrix, predicted))
                  if point is not None}
        return points, projections

    def locate(self, rgb):
        points, _ = self.locate_with_projection(rgb)
        return points

    def locate_with_projection(self, rgb):
        """Return verified points and, when registered, their predicted image positions."""
        image = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        if np.array_equal(self.image, image):
            return self.points.copy(), self.points.copy()
        matrix = self._registration(image)
        if matrix is not None:
            return self._align(image, matrix), cv2.transform(self.points[None], matrix)[0]
        # A nearly stationary camera can still give a unique local match
        # where the marked parts do not provide enough features for registration.
        if image.shape == self.image.shape:
            return self._align(image, np.eye(2, 3)), None
        return None, None

    def confirm(self, rgb, coarse):
        """Confirm each visible model point at the original image resolution."""
        visible = [(index, key, coarse[key]) for index, key in enumerate(self.target_ids) if key in coarse]
        if not visible:
            return {}
        image = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        indices, _, observations = zip(*visible)
        centers = np.array([row[:2] for row in observations])
        matrix = None
        if len(indices) >= 2:
            matrix, _ = cv2.estimateAffinePartial2D(self.points[list(indices)], centers, method=cv2.RANSAC,
                                                    ransacReprojThreshold=max(5., .035 * self.span))
        scale = np.linalg.norm(matrix[:, 0]) if matrix is not None else 1.
        inverse = cv2.invertAffineTransform(matrix)[:, :2] if matrix is not None and .5 <= scale <= 1.8 else np.eye(2)
        # Allow individual parts to turn a little relative to the whole glove.
        linear_guesses = (inverse, *(inverse @ cv2.getRotationMatrix2D((0, 0), angle, 1.)[:, :2]
                                     for angle in (12., -12., 24., -24.)))
        result = {}
        for center, (index, key, row) in zip(centers, visible):
            distances = np.linalg.norm(self.points - self.points[index], axis=1)
            nearest = float(np.min(np.delete(distances, index)))
            half = int(min(.16 * nearest, .075 * self.span, 24.))
            context = int(min(.31 * nearest, .12 * self.span, 72.))
            # The temporal model identifies the part. The patch search may only
            # make a small local correction, never jump to another feature.
            reach = min(.25 * nearest, max(5., .0065 * image.shape[1]))
            for guess in linear_guesses:
                point = self._match_point(image, center, self.points[index], guess, half, reach,
                                          context=context, minimum=.76)
                if point is not None and np.linalg.norm(point - center) <= reach:
                    result[key] = [*point.tolist(), row[2]]
                    break
        return result
