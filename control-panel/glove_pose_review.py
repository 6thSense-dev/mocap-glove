"""Read recorded pose frames and put the saved measurements back on the image."""

from datetime import datetime
from functools import lru_cache
import json
import re
from zipfile import BadZipFile, ZipFile

import cv2
import numpy as np

from glove_pose_profiles import receiver_ports
from glove_pose_scoring import (DEFAULT_TOLERANCE_MM, MAX_PAIRING_SPAN_S, _Pairing,
                                _poses, _range_value, _window, _xy, recorded_magnetic_cycles,
                                recorded_receiver_ports)
from iphone_coil_geometry import FINGERS, depth_point, rectify_pixels
from iphone_depth import IPhoneDepthError
from premo_rgb_marker import find_rgb_premo_marker
from replay_glove_benchmark import _decode


_RUN_NAME = re.compile(r'[0-9]{8}-[0-9]{6}-[a-f0-9]{8}\Z')
_READ_ERRORS = (OSError, ValueError, KeyError, TypeError, EOFError, BadZipFile, IPhoneDepthError, cv2.error)


@lru_cache(maxsize=24)
def _load_json(path, version):
    value = json.loads(path.read_text(encoding='utf-8'))
    return value if isinstance(value, dict) else None


def _json(path):
    try:
        if path.is_symlink():
            return None
        stat = path.stat()
        return _load_json(path, (stat.st_mtime_ns, stat.st_size))
    except (OSError, ValueError):
        return None


def saved_recording(root, run_id):
    if not isinstance(run_id, str) or _RUN_NAME.fullmatch(run_id) is None:
        return None, None
    folder = root / run_id
    if folder.is_symlink():
        return None, None
    archive = folder / 'frames.zip'
    metadata = _json(folder / 'recording.json')
    if (metadata is None or metadata.get('kind') != 'glove_pose_recording'
            or metadata.get('format_version') != 1 or not isinstance(metadata.get('poses'), list)
            or type(metadata.get('frame_count')) is not int
            or not 0 < metadata['frame_count'] <= 100000
            or not archive.is_file() or archive.is_symlink()):
        return None, None
    return folder, metadata


def _package_analysis(folder):
    bundle = _json(folder / 'package-analysis.json')
    if (bundle is None or not isinstance(bundle.get('tracks'), dict)
            or not isinstance(bundle.get('report'), dict) or not isinstance(bundle['report'].get('frames'), list)):
        return None
    return bundle


def saved_report(folder):
    analysis = _package_analysis(folder)
    if analysis is not None:
        return analysis['report']
    report = _json(folder / 'report.json')
    return report if report is not None and isinstance(report.get('frames'), list) else None


def recordings(root):
    if not root.is_dir():
        return []
    result = []
    for entry in sorted(root.iterdir(), reverse=True):
        folder, metadata = saved_recording(root, entry.name)
        if folder is None:
            continue
        try:
            date = datetime.strptime(folder.name[:15], '%Y%m%d-%H%M%S')
        except ValueError:
            continue
        reports = (folder / name for name in ('package-analysis.json', 'report.json'))
        label = date.strftime('%b %d, %Y · %H:%M:%S')
        profile = metadata.get('hardware_profile')
        if isinstance(profile, dict) and isinstance(profile.get('name'), str):
            label += f' · {profile["name"]}'
        result.append(dict(id=folder.name, label=label,
                           frame_count=metadata['frame_count'],
                           report_ready=any(path.is_file() and not path.is_symlink() for path in reports)))
    return result


@lru_cache(maxsize=6)
def _unscored_report(folder):
    metadata = _json(folder / 'recording.json')
    poses = _poses(metadata)
    frames = []
    start = None
    with ZipFile(folder / 'frames.zip') as archive:
        for index in range(metadata['frame_count']):
            # The inner NPZ stores timing separately from its depth raster.
            # Build the footage timeline without decoding RGB or loading depth.
            stamp = None
            pose = None
            try:
                with archive.open(f'{index:05d}.npz') as arrays, np.load(arrays, allow_pickle=False) as payload:
                    received = float(payload['received_at'].item())
                    if np.isfinite(received):
                        stamp = received
                        window = _window(payload.get('capture_window', np.empty(0)).tolist()) or (stamp, stamp)
                        pose = next((pose for pose in poses if pose.contains(window)), None)
            except _READ_ERRORS:
                pass
            if start is None:
                start = stamp
            frames.append(dict(frame=index, seconds=stamp - start if stamp is not None else None,
                               pose_id=pose.id if pose else None, pose_label=pose.label if pose else None,
                               compared_pairs=0, within_pairs=0, accuracy_pct=None, pairing_ms=None, fingers=[]))
    report = dict(run_id=folder.name, summary=None, frames=frames, poses=metadata['poses'],
                  tolerance_mm=DEFAULT_TOLERANCE_MM, recorded_frames=len(frames),
                  stop_reason=metadata.get('stop_reason'), receiver_ports=list(recorded_receiver_ports(metadata)))
    if profile := metadata.get('hardware_profile'):
        report.update(receiver_target='marked_receiver_center', hardware_profile=profile)
    return report


def review_report(folder):
    report = saved_report(folder)
    if report is not None:
        return report
    try:
        return _unscored_report(folder)
    except _READ_ERRORS as error:
        raise ValueError('The saved recording timeline could not be read.') from error


def raw_image(folder, index):
    try:
        with ZipFile(folder / 'frames.zip') as archive:
            return archive.read(f'{index:05d}.jpg')
    except _READ_ERRORS:
        return None


def _unrectify(frame, pixels):
    """Invert the saved raw-to-pinhole distortion for the original JPEG."""
    target = np.asarray(pixels, dtype=float)
    estimate = target.copy()
    if frame.lens_correction is not None:
        for _ in range(12):
            residual = target - rectify_pixels(frame, estimate)
            estimate += residual
            if np.max(np.abs(residual)) < 0.01:
                break
    return estimate


def _image_range_point(frame, origin, receiver, range_mm):
    """Put a paired magnetic range on the source-to-receiver optical ray."""
    delta = receiver - origin
    camera_mm = np.linalg.norm(delta)
    if camera_mm <= 0 or type(range_mm) not in (int, float) or not np.isfinite(range_mm) or range_mm < 0:
        return None
    candidate = origin + delta * (range_mm / camera_mm)
    if not np.isfinite(candidate).all() or candidate[2] <= 0:
        return None
    rectified = frame.K.diagonal()[:2] * candidate[:2] / candidate[2] + frame.K[:2, 2]
    raw = _unrectify(frame, rectified)
    height, width = frame.rgb.shape[:2]
    if not (0 <= raw[0] < width and 0 <= raw[1] < height):
        return None
    return (raw / (width, height)).tolist()


def _depth_grid(frame, origin, premo, transmitter_name):
    """Draw a metric grid in the camera-parallel plane through the transmitter."""
    height, width = frame.rgb.shape[:2]
    corners = rectify_pixels(frame, [(0, 0), (width, 0), (0, height), (width, height)])
    anchor = rectify_pixels(frame, premo)
    px_per_mm = frame.K.diagonal()[:2] / origin[2]
    minimum_scale = float(px_per_mm.min())
    step_mm = next((step for step in (20, 40, 80, 160) if minimum_scale * step >= 35), None)
    if step_mm is None:
        return None
    lines = []
    for axis, spacing in enumerate(px_per_mm * step_mm):
        along = corners[:, axis]
        across = corners[:, 1 - axis]
        bounds = (np.array([along.min(), along.max()]) - anchor[axis]) / spacing
        lower, upper = np.floor(bounds[0]), np.ceil(bounds[1])
        for tick in np.arange(lower, upper + 1):
            samples = np.empty((9, 2))
            samples[:, axis] = anchor[axis] + tick * spacing
            samples[:, 1 - axis] = np.linspace(across.min(), across.max(), len(samples))
            samples = _unrectify(frame, samples) / (width, height)
            lines.extend([*a, *b] for a, b in zip(samples, samples[1:]))
    return dict(label=f'{step_mm} mm grid at {transmitter_name} depth', lines=np.round(lines, 5).tolist())


@lru_cache(maxsize=8)
def _review_cycles(folder, version):
    metadata = _json(folder / 'recording.json') or {}
    cycles = recorded_magnetic_cycles(folder, metadata)
    return cycles, _Pairing(cycles)


def _review_readings(folder, row, capture_window):
    reported = {}
    for finger in row.get('fingers', ()):
        distance = _range_value(finger.get('inductor_mm'))
        if distance is not None:
            reported[finger['port']] = distance
    cycle_id = row.get('inductor_cycle')
    archive = folder / 'magnetic.jsonl'
    try:
        if archive.is_symlink():
            raise ValueError('Invalid magnetic archive.')
        stat = archive.stat()
        cycles, pairing = _review_cycles(folder, (stat.st_mtime_ns, stat.st_size))
    except _READ_ERRORS:
        return reported, {}, row.get('pairing_ms')
    if type(cycle_id) is int and 0 <= cycle_id < len(cycles):
        cycle = cycles[cycle_id]
        return reported or cycle.metric, cycle.transmitter_xyz_mm, row.get('pairing_ms')
    if reported or cycle_id is not None:
        return reported, {}, row.get('pairing_ms')
    # Review can show a nearby glove sample even outside a scored pose hold.
    cycle, span = pairing.nearest(_window(capture_window), MAX_PAIRING_SPAN_S)
    if cycle is not None:
        return cycle.metric, cycle.transmitter_xyz_mm, span
    return {}, {}, None


def _range_outline(frame, origin, distance):
    """Project the tangent rays of the single-range sphere around PREMO."""
    if origin is None:
        return None, 'no_premo_depth'
    radius_ratio = distance / np.linalg.norm(origin)
    if radius_ratio >= 1:
        return None, 'covers_image'
    if distance == 0:
        return None, None

    height, width = frame.rgb.shape[:2]
    focal = frame.K.diagonal()[:2]
    principal = frame.K[:2, 2]
    axis = origin / np.linalg.norm(origin)
    cosine = np.sqrt(1 - radius_ratio ** 2)
    x, y = np.linspace(0, width, 9), np.linspace(0, height, 9)
    border = np.concatenate((np.column_stack((x, np.zeros_like(x))),
                             np.column_stack((x, np.full_like(x, height))),
                             np.column_stack((np.zeros_like(y), y)),
                             np.column_stack((np.full_like(y, width), y))))
    facing = (rectify_pixels(frame, border) - principal) / focal
    rays = np.column_stack((facing, np.ones(len(facing))))
    if np.all(rays @ axis >= cosine * np.linalg.norm(rays, axis=1)):
        return None, 'covers_image'

    # The cone is in camera coordinates. Its projection can be an ellipse
    # or an open arc when part of the cone crosses the camera plane.
    across = np.cross(axis, [0, 1, 0])
    across /= np.linalg.norm(across)
    up = np.cross(axis, across)
    angles = np.linspace(0, 2 * np.pi, 192, endpoint=False)
    border = cosine * axis + radius_ratio * (np.cos(angles[:, None]) * across
                                              + np.sin(angles[:, None]) * up)
    behind = np.flatnonzero(border[:, 2] <= 1e-4)
    if len(behind):
        border = np.roll(border, -(behind[0] + 1), axis=0)
        border = border[border[:, 2] > 1e-4]
    else:
        border = np.vstack((border, border[0]))
    if len(border) < 2:
        return None, 'outside_image'
    rectified = border[:, :2] * focal / border[:, 2, None] + principal
    normalized = _unrectify(frame, rectified) / (width, height)
    return np.round(normalized, 5).tolist(), 'projected'


def _review_ranges(frame, origin, ranges, xyz, ports):
    result = []
    for port in ports:
        if port not in ranges:
            continue
        distance = ranges[port]
        contour, state = _range_outline(frame, origin, distance)
        result.append(dict(port=port, name=FINGERS[port], distance_mm=distance,
                           contour=contour, range_state=state,
                           transmitter_xyz_mm=xyz.get(port)))
    return result


def _normal_point(point, width, height):
    return [float(point[0]) / width, float(point[1]) / height] if point is not None else None


def frame_review(folder, index):
    analysis = _package_analysis(folder)
    estimates = {}
    if analysis is None:
        tracks = _json(folder / 'tracks.json') or {}
        report = saved_report(folder) or {}
    else:
        tracks, report = analysis['tracks'], analysis['report']
        estimates = analysis.get('estimates', {}).get(str(index), {})
    metadata = _json(folder / 'recording.json') or {}
    target = report.get('receiver_target')
    if target is None and metadata.get('hardware_profile'):
        target = 'marked_receiver_center'
    generic = target == 'marked_receiver_center'
    transmitter_name = 'Transmitter' if generic else 'PREMO'
    ports = receiver_ports(report['receiver_ports']) if 'receiver_ports' in report else recorded_receiver_ports(metadata)
    rows = report.get('frames', ())
    row = rows[index] if index < len(rows) and rows[index].get('frame') == index else {}
    observations = tracks.get('frames', {}).get(str(index), {})
    try:
        with ZipFile(folder / 'frames.zip') as archive:
            frame = _decode(archive, f'{index:05d}')
    except _READ_ERRORS:
        # An unreadable depth entry does not prevent review of the image or
        # of magnetic measurements already paired in the report.
        jpeg = raw_image(folder, index)
        if jpeg is not None:
            rgb = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
            if rgb is not None:
                height, width = rgb.shape[:2]
                ranges, xyz, span = _review_readings(folder, row, None)
                return jpeg, dict(width=width, height=height, points=[], grid=None, inductor_basis=None,
                                  inductor_ranges=_review_ranges(None, None, ranges, xyz, ports),
                                  inductor_pairing_ms=span, receiver_target=target, receiver_ports=list(ports))
        raise ValueError('This recorded image could not be read.')

    height, width = frame.rgb.shape[:2]
    premo = _xy(frame, observations.get('0'))
    if premo is None and not report and not generic:
        premo = _xy(frame, find_rgb_premo_marker(frame.rgb))
    origin = depth_point(frame, (*premo, 1.0)) if premo is not None else None
    ranges, xyz, span = _review_readings(folder, row, frame.capture_window)
    points = []
    for port in (0, *ports):
        name = FINGERS[port] if port else transmitter_name
        center = premo if port == 0 else _xy(frame, observations.get(str(port)))
        inferred = estimates.get(str(port), {})
        estimate = _xy(frame, inferred.get('xy')) if center is None else None
        magnetic = None
        if origin is not None and center is not None and port in ranges:
            receiver = depth_point(frame, (*center, 1.0))
            if receiver is not None:
                magnetic = _image_range_point(frame, origin, receiver, ranges[port])
        points.append(dict(port=port, name=name, vision=_normal_point(center, width, height),
                           vision_estimate=_normal_point(estimate, width, height),
                           vision_basis=inferred.get('basis') if estimate is not None else None,
                           inductor=magnetic, inductor_basis='camera_direction' if magnetic is not None else None))
    return frame.color_jpeg, dict(width=width, height=height, points=points,
                                 grid=_depth_grid(frame, origin, premo, transmitter_name) if origin is not None else None,
                                 inductor_basis='camera_direction',
                                 inductor_ranges=_review_ranges(frame, origin, ranges, xyz, ports),
                                 inductor_pairing_ms=span, receiver_target=target, receiver_ports=list(ports))
