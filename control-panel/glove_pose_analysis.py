"""Find an open-hand anchor and score a saved pose recording."""

import argparse
from collections import Counter
import json
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np

from benchmark_tapnext_glove import ASSETS, track_recording
from glove_pose_inference import infer_pose_estimates
from glove_pose_profiles import REFERENCE_NAME
from glove_pose_reference import MarkedGloveReference, hardware_targets, load_hardware_profile
from glove_pose_scoring import score_pose_recording
from independent_receiver_detection import IndependentReceiverDetector
from premo_rgb_marker import find_rgb_premo_marker
from receiver_package_center import ReceiverPackageCenters
from receiver_photo_model import ReceiverPhotoModel
from replay_glove_benchmark import _decode, _frames


def _open_hand_hold(metadata):
    poses = metadata['poses']
    if not poses or poses[0]['label'] != 'Open hand':
        raise ValueError('Record the open-hand hold before analyzing the poses.')
    return poses[0]


def _open_hand_anchor(folder, metadata, assets, package_centers):
    first = _open_hand_hold(metadata)
    gallery = Path(assets) / 'glove-photo-references'
    receiver_model = ReceiverPhotoModel(gallery)
    detector = IndependentReceiverDetector(gallery, receiver_model)
    if not detector.available():
        raise RuntimeError('The local fingertip recognition models are missing.')
    detector.prewarm()
    prior = None
    fallback = None
    frames = _frames(folder, metadata['frame_count'])
    try:
        for index, frame in frames:
            if frame.received_at >= first['ended_at']:
                break
            if frame.received_at < first['started_at']:
                continue
            marker = find_rgb_premo_marker(frame.rgb)
            if marker is None:
                prior = None
                continue
            detections = detector.detect(frame, global_search=True)
            points = receiver_model.identify(frame, marker, detections, {})
            if set(points) != set(range(1, 6)):
                prior = None
                continue
            initial = {'0': list(marker), **{str(port): list(xy) for port, xy in points.items()}}
            corrected = package_centers.locate(frame, initial, use_previous=False)
            pixels = np.asarray([corrected.get(str(port), initial[str(port)])[:2] for port in range(6)])
            height, width = frame.rgb.shape[:2]
            limit = max(9., .40 * float(np.median([board.width for board in detections])))
            if prior is not None and 0 < frame.received_at - prior[0] <= .5:
                if np.max(np.linalg.norm(pixels - prior[1], axis=1)) <= limit:
                    anchor = index, (pixels / [width - 1, height - 1]).tolist()
                    if len(corrected) == 6:
                        return anchor
                    # A coarse seed can still guide the offline tracker. Only
                    # the per-frame package check can publish a measured point.
                    if fallback is None or len(corrected) > fallback[0]:
                        fallback = len(corrected), anchor
            prior = frame.received_at, pixels
    finally:
        frames.close()
    if fallback is not None:
        return fallback[1]
    raise ValueError('The open-hand hold did not show all five fingertip boards and PREMO clearly together.')


def _marked_open_hand_anchor(folder, metadata, coordinates, target_ids):
    first = _open_hand_hold(metadata)
    path = folder / REFERENCE_NAME
    image = cv2.imread(str(path), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION) if path.is_file() else None
    if image is None:
        raise ValueError('The hardware reference image saved with this take could not be read.')
    reference = MarkedGloveReference(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), coordinates,
                                     target_ids=target_ids)
    prior = None
    registered = 0
    transmitter_crop = Counter()
    frames = _frames(folder, metadata['frame_count'])
    try:
        for index, frame in frames:
            if frame.received_at >= first['ended_at']:
                break
            if frame.received_at < first['started_at']:
                continue
            height, width = frame.rgb.shape[:2]
            pixels, projected = reference.locate_with_projection(frame.rgb)
            if projected is not None:
                registered += 1
                x, y = projected[0]
                edge = ('above' if y < -4 else 'below' if y >= height + 4
                        else 'left of' if x < -4 else 'right of' if x >= width + 4 else None)
                if edge is not None:
                    transmitter_crop[edge] += 1
            if pixels is None:
                prior = None
                continue
            span = np.linalg.norm(np.ptp(pixels, axis=0))
            if (prior is not None and 0 < frame.received_at - prior[0] <= .5
                    and np.max(np.linalg.norm(pixels - prior[1], axis=1)) <= max(5., .045 * span)):
                return index, (pixels / (width - 1, height - 1)).tolist()
            prior = frame.received_at, pixels
    finally:
        frames.close()
    for edge, count in transmitter_crop.items():
        if registered >= 3 and count == registered:
            raise ValueError(f'The transmitter appears {edge} the camera view during the open-hand hold. '
                             'Keep the transmitter and all selected receivers comfortably inside the preview.')
    raise ValueError('Could not match all marked parts during the open-hand hold. Match the setup photo or make a new setup.')


def _write_json(path, value):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, allow_nan=False, separators=(',', ':')) + '\n', encoding='utf-8')
    temp.replace(path)


def _confirm_marked_tracks(folder, original, total, target_ids, progress):
    anchor = original['initialization_frame']
    coarse = original['frames']
    seed = coarse.get(str(anchor), {})
    if set(seed) != set(target_ids) or type(anchor) is not int or not 0 <= anchor < total:
        raise ValueError('The marked centers are missing at the tracking start.')
    with ZipFile(folder / 'frames.zip') as archive:
        frame = _decode(archive, f'{anchor:05d}')
    height, width = frame.rgb.shape[:2]
    pixels = np.array([seed[key][:2] for key in target_ids]) / (width - 1, height - 1)
    reference = MarkedGloveReference(cv2.cvtColor(frame.rgb, cv2.COLOR_RGB2GRAY), pixels,
                                     target_ids=target_ids)
    confirmed = {}
    for index, frame in _frames(folder, total):
        points = coarse.get(str(index), {})
        confirmed[str(index)] = seed if index == anchor else reference.confirm(frame.rgb, points)
        if progress is not None:
            progress(f'Checking the marked centers · {index + 1} of {total} frames.', .72 + .23 * (index + 1) / total)
    return {**original, 'frames': confirmed}


def analyze_pose_recording(folder, *, assets=ASSETS, progress=None):
    folder = Path(folder)
    metadata = json.loads((folder / 'recording.json').read_text(encoding='utf-8'))
    total = metadata['frame_count']
    if total < 2:
        raise ValueError('The recording needs at least two fresh iPhone frames.')
    def announce(message, fraction):
        if progress is not None:
            progress(message, fraction)

    profile = load_hardware_profile(folder, metadata)
    packages = None
    target_ids = None
    if profile is None:
        announce('Finding the five boards and PREMO in the open-hand hold.', .02)
        packages = ReceiverPackageCenters(Path(assets) / 'glove-photo-references')
        index, coordinates = _open_hand_anchor(folder, metadata, assets, packages)
    else:
        identity, marks = profile
        target_ids = hardware_targets(identity.get('ports'))
        announce('Finding the marked parts in the open-hand hold.', .02)
        index, coordinates = _marked_open_hand_anchor(folder, metadata, marks, target_ids)
    completed = set()

    def counted_frame(frame):
        if frame not in completed:
            completed.add(frame)
            announce(f'Tracking the recording offline · {len(completed)} of {total} frames.',
                     .12 + .60 * len(completed) / total)

    announce('Loading the offline tracker. This can take a moment.', .10)
    tracks = track_recording(folder, 0, total, index, coordinates, assets, on_frame=counted_frame,
                             target_ids=target_ids)
    _write_json(folder / 'tracks.json', tracks)
    return refine_pose_recording(folder, assets=assets, progress=progress, packages=packages)


def refine_pose_recording(folder, *, assets=ASSETS, progress=None, packages=None):
    """Score stored tracks and verify the legacy TDK centers when applicable."""
    folder = Path(folder)
    metadata = json.loads((folder / 'recording.json').read_text(encoding='utf-8'))
    original = json.loads((folder / 'tracks.json').read_text(encoding='utf-8'))
    coarse = original['frames']
    total = metadata['frame_count']
    if total <= 0 or len(coarse) != total:
        raise ValueError('The recording needs a complete set of initial camera tracks.')
    profile = load_hardware_profile(folder, metadata)
    if profile is not None:
        identity, _ = profile
        target_ids = hardware_targets(identity.get('ports'))
        confirmed = _confirm_marked_tracks(folder, original, total, target_ids, progress)
        if progress is not None:
            progress('Comparing synchronized camera and inductor distances.', .96)
        report = score_pose_recording(folder, confirmed)
        report.update(run_id=folder.name, stop_reason=metadata.get('stop_reason'),
                      receiver_target='marked_receiver_center', hardware_profile=identity)
        _write_json(folder / 'package-analysis.json', {'report': report, 'tracks': confirmed, 'estimates': {}})
        if progress is not None:
            progress('Pose report ready.', 1.)
        return report
    if packages is None:
        packages = ReceiverPackageCenters(Path(assets) / 'glove-photo-references')
    if not packages.detector.available():
        raise RuntimeError('The local TDK package detector is missing.')
    tracks = {}
    for index, frame in _frames(folder, total):
        tracks[str(index)] = packages.locate(frame, coarse.get(str(index), {}))
        if progress is not None:
            progress(f'Checking TDK package centers · {index + 1} of {total} frames.',
                     .72 + .23 * (index + 1) / total)
    if progress is not None:
        progress('Comparing synchronized camera and inductor distances.', .96)
    confirmed = {**original, 'frames': tracks}
    report = score_pose_recording(folder, confirmed)
    report.update(run_id=folder.name, stop_reason=metadata.get('stop_reason'),
                  receiver_target='tdk_package_center')
    def estimate_progress(message, fraction):
        if progress is not None:
            progress(message, .96 + .035 * fraction)

    estimates = infer_pose_estimates(folder, confirmed, report, progress=estimate_progress)
    # The camera estimates belong to the review overlays only. Keep the
    # measured tracks and the report that was scored from them together.
    _write_json(folder / 'package-analysis.json',
                {'report': report, 'tracks': confirmed, 'estimates': estimates})
    if progress is not None:
        progress('Pose report ready.', 1.)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('recording', type=Path)
    parser.add_argument('--assets', type=Path, default=ASSETS)
    parser.add_argument('--refine', action='store_true', help='Recheck the saved initial point tracks')
    args = parser.parse_args()
    cv2.setNumThreads(2)
    process = refine_pose_recording if args.refine else analyze_pose_recording
    process(args.recording, assets=args.assets, progress=lambda message, _: print(message, flush=True))


if __name__ == '__main__':
    main()
