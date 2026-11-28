"""Detect missing TrueDepth at visible hardware marks in the live preview."""

import cv2
import numpy as np

from glove_pose_profiles import REFERENCE_NAME
from glove_pose_reference import MarkedGloveReference, hardware_targets
from iphone_coil_geometry import FINGERS


_MATCH_SIZE = 960
_EDGE_MARGIN = 0.06


def _preview_size(gray):
    height, width = gray.shape
    if max(width, height) <= _MATCH_SIZE:
        return gray
    scale = _MATCH_SIZE / max(width, height)
    return cv2.resize(gray, (round(width * scale), round(height * scale)), interpolation=cv2.INTER_AREA)


def _at_edge(point, width, height):
    x, y = point / [width - 1, height - 1]
    return min(x, y, 1 - x, 1 - y) <= _EDGE_MARGIN


def _has_depth_hole(valid, point, width, height):
    rows, cols = valid.shape
    u, v = point
    x, y = int((u + .5) * cols / width), int((v + .5) * rows / height)
    if not (2 <= x < cols - 2 and 2 <= y < rows - 2) or valid[y, x]:
        return False
    # Sample native cells so upscaled copies of one missing cell cannot look
    # like a larger hole. Require a mostly missing patch around the mark.
    return np.count_nonzero(valid[y - 2:y + 3, x - 2:x + 3]) <= 9


def _part_names(keys):
    if len(keys) > 2:
        return 'several marked parts'
    names = ['the transmitter' if key == '0' else f'the {FINGERS[int(key)].lower()} receiver' for key in keys]
    return ' and '.join(names)


class PoseDepthDetector:
    """Match the saved hardware centers independently of the scoring routine."""

    def __init__(self, profile):
        image = cv2.imread(str(profile.folder / REFERENCE_NAME), cv2.IMREAD_GRAYSCALE | cv2.IMREAD_IGNORE_ORIENTATION)
        if image is None:
            raise ValueError('Could not read the saved setup photo.')
        ids = hardware_targets(profile.ports)
        self.reference = MarkedGloveReference(_preview_size(image), [profile.data['points'][key] for key in ids],
                                              target_ids=ids)

    def inspect(self, frame):
        depth = frame.native_depth_m if frame.native_depth_m is not None else frame.depth_m
        if depth is None or depth.size == 0:
            return None
        valid = np.isfinite(depth) & (depth > 0)
        # A mostly empty map provides no backdrop against which to identify a
        # local hole. Let the camera/connection status handle missing frames.
        if np.mean(valid) < 0.05:
            return None
        gray = _preview_size(cv2.cvtColor(frame.rgb, cv2.COLOR_RGB2GRAY))
        points, projections = self.reference.locate_parts(gray)
        height, width = gray.shape
        holes, edge = [], []
        for key, point in points.items():
            if _at_edge(point, width, height):
                edge.append(key)
            elif _has_depth_hole(valid, point, width, height):
                holes.append(key)
        if holes:
            message = f'Depth missing on {_part_names(holes)}. Lower the glove a little, away from the camera.'
            return {'kind': 'lower', 'message': message}
        # The transmitter is fixed to the wrist. A registered projection can
        # flag it after it leaves the image, provided some hardware still matches.
        if points and '0' not in points and '0' in projections:
            x, y = projections['0']
            if x < -2 or y < -2 or x >= width + 2 or y >= height + 2:
                edge.insert(0, '0')
        if edge:
            return {'kind': 'reframe', 'message': f'Move {_part_names(edge)} toward the center of the picture.'}
        return None
