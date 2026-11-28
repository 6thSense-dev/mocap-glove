"""Compare independently recorded iPhone and glove distances after capture."""

from bisect import bisect_left, bisect_right
from collections import Counter
from dataclasses import dataclass, field
import json
import math
from pathlib import Path
from statistics import fmean, median

from glove_pose_profiles import receiver_ports
from iphone_coil_geometry import FINGERS, depth_point, separation
from replay_glove_benchmark import _frames


DEFAULT_TOLERANCE_MM = 1.0
MAX_PAIRING_SPAN_S = .25


def _number(value):
    if type(value) in (int, float) and math.isfinite(value):
        return float(value)
    return None


def _range_value(value):
    value = _number(value)
    return value if value is not None and value >= 0 else None


def _window(value):
    if isinstance(value, (tuple, list)) and len(value) == 2:
        start, end = map(_number, value)
        if start is not None and end is not None and start <= end:
            return start, end
    return None


@dataclass(frozen=True)
class _Pose:
    id: str | int
    label: str
    started_at: float
    ended_at: float

    def contains(self, window):
        return self.started_at <= window[0] < self.ended_at and window[1] <= self.ended_at


def _poses(metadata):
    poses = []
    ids = set()
    for item in metadata['poses']:
        window = _window((item['started_at'], item['ended_at']))
        ident, label = item['id'], item['label']
        valid_id = isinstance(ident, str) and bool(ident) or type(ident) is int and ident > 0
        if window is None or not valid_id or not isinstance(label, str) or not label or ident in ids:
            raise ValueError('The recorded pose intervals are invalid.')
        pose = _Pose(ident, label, *window)
        if poses and poses[-1].ended_at > pose.started_at:
            raise ValueError('The recorded pose intervals overlap.')
        poses.append(pose)
        ids.add(ident)
    return poses


@dataclass(frozen=True)
class _InductorCycle:
    index: int
    window: tuple[float, float]
    metric: dict
    unscaled: frozenset
    transmitter_xyz_mm: dict = field(default_factory=dict)


def recorded_receiver_ports(metadata):
    profile = metadata.get('hardware_profile')
    return receiver_ports(profile.get('ports') if isinstance(profile, dict) else None)


def _scaled_ports(saved, current, ports):
    if saved is not None and saved == current:
        return set(ports)
    # A subset changes the capture masks, so check the original setup and each
    # selected receiver's calibration profile before reusing its scale.
    if len(ports) == len(FINGERS) or not isinstance(saved, dict) or not isinstance(current, dict):
        return set()
    if any(not isinstance(saved.get(key), str) or not saved[key] or saved[key] != current.get(key)
           for key in ('port', 'firmware', 'transmitter')):
        return set()
    mask = sum(1 << (port - 1) for port in ports)
    saved_masks = saved.get('capture_masks')
    if not isinstance(saved_masks, list) or any(type(group) is not int or not 1 <= group <= 31
                                                for group in saved_masks):
        return set()
    expected = [group & mask for group in saved_masks if group & mask]
    if not expected or current.get('capture_masks') != expected:
        return set()
    saved_profiles, current_profiles = saved.get('profiles'), current.get('profiles')
    if (not isinstance(saved_profiles, dict) or not isinstance(current_profiles, dict)
            or current_profiles.keys() != set(map(str, ports))):
        return set()
    return {port for port in ports if isinstance(profile := saved_profiles.get(str(port)), str)
            and profile and profile == current_profiles[str(port)]}


def _magnetic_fields(row, calibration, ports):
    metric, unscaled = {}, set()
    scaled = _scaled_ports(calibration.get('tdk_identity'), row.get('identity'), ports)
    scales = calibration.get('tdk_scales', {})
    for port in ports:
        key = str(port)
        reading = row['readings'].get(key, {})
        measured = _range_value(reading.get('range_mm'))
        native = _range_value(reading.get('native_range'))
        if measured is not None:
            metric[port] = measured
        elif native is not None:
            samples = [_number(v) for v in scales.get(key, ())] if port in scaled else ()
            usable = [v for v in samples if v is not None and v > 0]
            converted = _range_value(median(usable) * native) if usable else None
            if converted is None:
                unscaled.add(port)
            else:
                metric[port] = converted
    return metric, frozenset(unscaled)


def _metric_xyz(readings, ranges):
    """Apply the same saved metric scale to a native transmitter-frame vector."""
    xyz = {}
    for port, distance in ranges.items():
        reading = readings.get(str(port), {})
        values = reading.get('transmitter_xyz_native')
        native = _range_value(reading.get('native_range'))
        if native is None or not isinstance(values, list) or len(values) != 3:
            continue
        vector = tuple(map(_number, values))
        if any(value is None for value in vector):
            continue
        native_length = math.hypot(*vector)
        if not math.isclose(native_length, native, rel_tol=1e-6, abs_tol=1e-10):
            continue
        if native_length > 0:
            xyz[port] = [distance * (value / native_length) for value in vector]
        elif native_length == distance == 0:
            xyz[port] = [0., 0., 0.]
    return xyz


def recorded_magnetic_cycles(folder, metadata):
    path = folder / 'magnetic.jsonl'
    if not path.exists() and not metadata.get('glove_cycle_count'):
        return []
    ports = recorded_receiver_ports(metadata)
    cycles = []
    with path.open() as archive:
        for line in archive:
            if not line.strip():
                continue
            row = json.loads(line)
            window = _window(row.get('window'))
            if window is None:
                raise ValueError('An inductor cycle is missing a valid capture interval.')
            metric, unscaled = _magnetic_fields(row, metadata.get('calibration') or {}, ports)
            xyz = _metric_xyz(row['readings'], metric)
            cycles.append(_InductorCycle(len(cycles), window, metric, unscaled, xyz))
    if metadata.get('glove_cycle_count', len(cycles)) != len(cycles):
        raise ValueError('The recorded inductor cycle count does not match its archive.')
    return cycles


def _magnetics(folder, metadata, poses):
    recorded = recorded_magnetic_cycles(folder, metadata)
    by_pose = {pose.id: [] for pose in poses}
    for cycle in recorded:
        pose = next((pose for pose in poses if pose.contains(cycle.window)), None)
        if pose is not None:
            by_pose[pose.id].append(cycle)
    return by_pose, len(recorded)


def _midpoint(window):
    return fmean(window)


class _Pairing:
    def __init__(self, cycles):
        self.cycles = sorted(cycles, key=lambda item: _midpoint(item.window))
        self.midpoints = [_midpoint(cycle.window) for cycle in self.cycles]

    def nearest(self, camera, span_limit):
        if camera is None or camera[1] - camera[0] > span_limit:
            return None, None
        left = bisect_left(self.midpoints, camera[1] - span_limit)
        right = bisect_right(self.midpoints, camera[0] + span_limit)
        center = _midpoint(camera)
        nearest, best = None, None
        for index in range(left, right):
            cycle = self.cycles[index]
            span = max(camera[1], cycle.window[1]) - min(camera[0], cycle.window[0])
            rank = (span, abs(center - self.midpoints[index]))
            if span <= span_limit and (best is None or rank < best):
                nearest, best = cycle, rank
        return (nearest, best[0] * 1000) if nearest is not None else (None, None)


def _xy(frame, observation):
    if not isinstance(observation, (tuple, list)) or len(observation) < 2:
        return None
    x, y = map(_number, observation[:2])
    height, width = frame.rgb.shape[:2]
    if x is None or y is None or not (0 <= x < width and 0 <= y < height):
        return None
    # The offline tracker only returns positions it considers visible.
    confidence = _number(observation[2]) if len(observation) > 2 else 1.0
    if confidence is None or confidence < .5:
        return None
    return x, y


def _reason(pose, premo, source, receiver, point, window, cycle, port):
    if pose is None:
        return 'outside_pose'
    if premo is None:
        return 'premo_not_tracked'
    if source is None:
        return 'premo_depth_unavailable'
    if receiver is None:
        return 'receiver_not_tracked'
    if point is None:
        return 'receiver_depth_unavailable'
    if window is None:
        return 'camera_timing_missing'
    if cycle is None:
        return 'no_synchronous_sample'
    if port not in cycle.metric:
        return 'inductor_unscaled' if port in cycle.unscaled else 'inductor_unavailable'
    return None


def _percent(numerator, denominator):
    return numerator / denominator * 100 if denominator else None


def _score_frame(index, frame, first_stamp, observations, pose, cycle, pairing_ms, tolerance, ports):
    premo = _xy(frame, observations.get('0'))
    source = depth_point(frame, (*premo, 1.0)) if premo is not None else None
    camera_window = _window(frame.capture_window)
    fingers = []
    for port in ports:
        receiver = _xy(frame, observations.get(str(port)))
        point = depth_point(frame, (*receiver, 1.0)) if receiver is not None else None
        camera_mm = separation(source, point)
        inductor_mm = cycle.metric.get(port) if cycle is not None else None
        reason = _reason(pose, premo, source, receiver, point, camera_window, cycle, port)
        error = inductor_mm - camera_mm if reason is None else None
        fingers.append(dict(port=port, name=FINGERS[port], camera_mm=camera_mm, inductor_mm=inductor_mm,
                            error_mm=error,
                            within_tolerance=abs(error) <= tolerance + 1e-9 if error is not None else None,
                            reason=reason))
    compared = [row for row in fingers if row['error_mm'] is not None]
    within = sum(row['within_tolerance'] for row in compared)
    return dict(
        frame=index, seconds=frame.received_at - first_stamp, pose_id=pose.id if pose else None,
        pose_label=pose.label if pose else None, inductor_cycle=cycle.index if cycle else None,
        pairing_ms=pairing_ms, compared_pairs=len(compared), within_pairs=within,
        accuracy_pct=_percent(within, len(compared)), complete=len(compared) == len(ports),
        mean_absolute_error_mm=fmean(abs(row['error_mm']) for row in compared) if compared else None,
        fingers=fingers,
    )


def _percentile(values, fraction):
    position = fraction * (len(values) - 1)
    low = int(position)
    rest = position - low
    return values[low] * (1 - rest) + values[min(low + 1, len(values) - 1)] * rest


def _summary(frames, ports):
    errors = [pair['error_mm'] for frame in frames for pair in frame['fingers'] if pair['error_mm'] is not None]
    absolute = sorted(map(abs, errors))
    within = sum(row['within_pairs'] for row in frames)
    possible = len(frames) * len(ports)
    missing = Counter(pair['reason'] for frame in frames for pair in frame['fingers'] if pair['reason'])
    used = {row['inductor_cycle'] for row in frames if row['compared_pairs']}
    all_selected_within = sum(row['within_pairs'] == len(ports) for row in frames)
    summary = dict(
        total_frames=len(frames), scored_frames=sum(row['compared_pairs'] > 0 for row in frames),
        complete_frames=sum(row['complete'] for row in frames), possible_pairs=possible,
        all_selected_within_frames=all_selected_within,
        compared_pairs=len(errors), within_pairs=within, accuracy_pct=_percent(within, len(errors)),
        coverage_pct=_percent(len(errors), possible), unique_inductor_cycles=len(used),
        mean_absolute_error_mm=fmean(absolute) if absolute else None,
        median_absolute_error_mm=median(absolute) if absolute else None,
        p95_absolute_error_mm=_percentile(absolute, .95) if absolute else None,
        bias_mm=fmean(errors) if errors else None,
        rmse_mm=math.sqrt(fmean(error * error for error in errors)) if errors else None,
        excluded_pairs=dict(missing),
    )
    if len(ports) == len(FINGERS):
        summary['all_five_within_frames'] = all_selected_within
    return summary


def score_pose_recording(folder, tracks, *, tolerance_mm=DEFAULT_TOLERANCE_MM,
                         max_pairing_span_s=MAX_PAIRING_SPAN_S):
    """Score matched receiver/frame pairs with independent, unchanged calibrations."""
    if (_number(tolerance_mm) is None or tolerance_mm <= 0 or _number(max_pairing_span_s) is None
            or max_pairing_span_s <= 0):
        raise ValueError('A positive tolerance and pairing window are required.')
    folder = Path(folder)
    metadata = json.loads((folder / 'recording.json').read_text())
    if metadata.get('format_version') != 1:
        raise ValueError('This recording format is unsupported.')
    ports = recorded_receiver_ports(metadata)
    poses = _poses(metadata)
    cycles, capture_count = _magnetics(folder, metadata, poses)
    pairings = {pose_id: _Pairing(readings) for pose_id, readings in cycles.items()}
    observations = tracks['frames']
    rows = []
    by_pose = {pose.id: [] for pose in poses}
    first_stamp = None
    frame_count = metadata['frame_count']
    frames = _frames(folder, frame_count) if frame_count else ()
    for index, frame in frames:
        first_stamp = frame.received_at if first_stamp is None else first_stamp
        window = _window(frame.capture_window)
        lookup = window if window is not None else (frame.received_at, frame.received_at)
        pose = next((pose for pose in poses if pose.contains(lookup)), None)
        cycle, pairing_ms = pairings[pose.id].nearest(window, max_pairing_span_s) if pose else (None, None)
        row = _score_frame(index, frame, first_stamp, observations.get(str(index), {}), pose,
                           cycle, pairing_ms, tolerance_mm, ports)
        rows.append(row)
        if pose is not None:
            by_pose[pose.id].append(row)
    summaries = []
    for pose in poses:
        frames = by_pose[pose.id]
        summaries.append(dict(id=pose.id, label=pose.label, started_at=pose.started_at, ended_at=pose.ended_at,
                              start_frame=frames[0]['frame'] if frames else None,
                              end_frame=frames[-1]['frame'] + 1 if frames else None, **_summary(frames, ports)))
    eligible = [row for row in rows if row['pose_id'] is not None]
    return dict(format_version=1, tolerance_mm=tolerance_mm, max_pairing_span_ms=max_pairing_span_s * 1000,
                recorded_frames=len(rows), transition_frames=len(rows) - len(eligible),
                receiver_ports=list(ports), inductor_cycles=capture_count, summary=_summary(eligible, ports),
                poses=summaries, frames=rows)
