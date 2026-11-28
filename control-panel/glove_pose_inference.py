"""Prepare display-only camera estimates alongside measured package centers."""

import argparse
import json
from math import dist, hypot, isfinite
import os
from pathlib import Path
from stat import S_IMODE
from tempfile import NamedTemporaryFile

from receiver_board_pose import track_thumb_board


_PORTS = ('1', '2', '3', '4', '5')
_MAX_GAP_SECONDS = .35


def _number(value):
    return type(value) in (int, float) and isfinite(value)


def _point(observation):
    if not isinstance(observation, (tuple, list)) or len(observation) < 2:
        return None
    x, y = observation[:2]
    if not (_number(x) and _number(y) and x >= 0 and y >= 0):
        return None
    if len(observation) > 2 and not (_number(observation[2]) and observation[2] >= .5):
        return None
    return float(x), float(y)


def _timeline(report):
    return {row['frame']: (float(row['seconds']), row.get('pose_id')) for row in report['frames']
            if type(row.get('frame')) is int and row['frame'] >= 0 and _number(row.get('seconds'))}


def _mix(first, last, amount):
    return [start + (end - start) * amount for start, end in zip(first, last)]


def _short_gap(first, last, port, confirmed, timeline):
    """Bridge one narrowly bounded hole between independently measured frames."""
    start, pose = timeline[first]
    end, end_pose = timeline[last]
    duration = end - start
    if not 0 < duration <= _MAX_GAP_SECONDS or end_pose != pose or last == first + 1:
        return ()
    start_marker, end_marker = confirmed[first].get('0'), confirmed[last].get('0')
    if start_marker is None or end_marker is None:
        return ()
    start_point, end_point = confirmed[first][port], confirmed[last][port]
    start_relative = tuple(a - b for a, b in zip(start_point, start_marker))
    end_relative = tuple(a - b for a, b in zip(end_point, end_marker))
    radius = min(hypot(*start_relative), hypot(*end_relative))
    marker_limit = max(8., .03 * radius)
    relative_limit = max(10., (.025 + .20 * duration) * radius)
    if dist(start_marker, end_marker) > marker_limit or dist(start_relative, end_relative) > relative_limit:
        return ()

    interpolated = []
    previous = start
    for index in range(first + 1, last):
        row = timeline.get(index)
        marker = confirmed.get(index, {}).get('0')
        if row is None or marker is None or row[1] != pose or not previous < row[0] < end:
            return ()
        amount = (row[0] - start) / duration
        if dist(marker, _mix(start_marker, end_marker, amount)) > marker_limit:
            return ()
        interpolated.append((index, _mix(start_point, end_point, amount)))
        previous = row[0]
    return interpolated


def infer_pose_estimates(folder, tracks, report, *, progress=None):
    """Return separate RGB estimates keyed by frame string and port string."""
    timeline = _timeline(report)
    direct = tracks['frames']
    confirmed = {}
    for index in sorted(timeline):
        observations = direct.get(str(index), {})
        confirmed[index] = {port: point for port in ('0', *_PORTS)
                            if (point := _point(observations.get(port))) is not None}
    anchors = {index: points['1'] for index, points in confirmed.items() if '1' in points}
    estimates = {}

    if anchors:
        if progress is not None:
            progress('Checking recorded thumb-board geometry.', 0.)
        visited = set()

        def counted_frame(index):
            if progress is not None and index in timeline and index not in visited:
                visited.add(index)
                progress('Checking recorded thumb-board geometry.', .90 * len(visited) / len(timeline))

        for key, observation in track_thumb_board(folder, anchors, on_frame=counted_frame).items():
            index = int(key)
            point = _point(observation.get('xy'))
            if index not in confirmed or '1' in confirmed[index] or point is None:
                continue
            estimate = {'xy': list(point), 'basis': 'board_geometry'}
            if evidence := observation.get('evidence'):
                estimate['evidence'] = evidence
            estimates[str(index)] = {'1': estimate}

    if progress is not None:
        progress('Checking short gaps between measured centers.', .91)
    for port in _PORTS:
        frames = [index for index, points in confirmed.items() if port in points]
        for first, last in zip(frames, frames[1:]):
            for index, pixel in _short_gap(first, last, port, confirmed, timeline):
                estimates.setdefault(str(index), {}).setdefault(port, {'xy': pixel, 'basis': 'short_gap'})
    if progress is not None:
        progress('Camera estimates ready.', 1.)
    return estimates


def _same_revision(first, last):
    return (first.st_ino, first.st_mtime_ns, first.st_size) == (last.st_ino, last.st_mtime_ns, last.st_size)


def _update_saved_estimates(folder):
    path = Path(folder) / 'package-analysis.json'
    with path.open(encoding='utf-8') as source:
        revision = os.fstat(source.fileno())
        bundle = json.load(source)
    estimates = infer_pose_estimates(path.parent, bundle['tracks'], bundle['report'])
    temporary = None
    try:
        with NamedTemporaryFile(mode='w', encoding='utf-8', dir=path.parent, prefix=path.name + '.',
                                suffix='.tmp', delete=False) as output:
            temporary = Path(output.name)
            os.fchmod(output.fileno(), S_IMODE(revision.st_mode))
            json.dump({**bundle, 'estimates': estimates}, output, allow_nan=False, separators=(',', ':'))
            output.write('\n')
        if not _same_revision(revision, path.stat()):
            raise ValueError('The measured report changed during this pass. Run the estimate update again.')
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return estimates


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('recording', type=Path, help='Saved recording with package-analysis.json')
    args = parser.parse_args()
    try:
        estimates = _update_saved_estimates(args.recording)
    except (OSError, ValueError, TypeError, KeyError, RuntimeError) as error:
        parser.exit(1, f'Could not update camera estimates. {error}\n')
    count = sum(len(ports) for ports in estimates.values())
    print(f'Saved {count} display-only camera estimates across {len(estimates)} frames.')


if __name__ == '__main__':
    main()
