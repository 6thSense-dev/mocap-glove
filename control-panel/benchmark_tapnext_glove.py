"""Replay TAPNext++ for selected points in a recorded clip."""

import argparse
from collections.abc import Mapping
import json
from pathlib import Path
from pickle import UnpicklingError
import sys
import time
from zipfile import ZipFile

import cv2
import numpy as np

from premo_rgb_marker import find_rgb_premo_marker


ASSETS = Path.home() / 'Library/Application Support/Mocap Glove'
MODEL_SIDE = 256
INSTALL_GUIDE = 'See the offline tracker setup in control-panel/POSE-ACCURACY.md.'


def _tracker_files(assets):
    runtime = Path(assets) / 'tapnext-replay'
    # Older installs use a reduced checkpoint and keep the shared TAPNet
    # source next to the optional BootsTAPIR runner.
    sources = (runtime / 'source', Path(assets) / 'bootstapir-runtime/source')
    source = next((path for path in sources if (path / 'tapnet/tapnext/tapnext_torch.py').is_file()), None)
    checkpoints = (runtime / 'tapnextpp_ckpt.pt', runtime / 'tapnextpp-inference.pt')
    checkpoint = next((path for path in checkpoints if path.is_file()), None)
    if source is None or checkpoint is None:
        raise RuntimeError(f'The TAPNext++ tracker or checkpoint is missing. {INSTALL_GUIDE}')
    paths = [str(source)]
    local_packages = runtime / 'dependencies'
    if local_packages.is_dir():
        paths.append(str(local_packages))
    return paths, checkpoint


def _tracker_runtime(paths):
    sys.path[:0] = paths
    try:
        import torch
        from tapnet.tapnext.tapnext_torch import TAPNext
    except (ImportError, OSError, RuntimeError) as error:
        raise RuntimeError(f'Could not import TAPNext++ and its Python dependencies. {INSTALL_GUIDE}') from error
    finally:
        for path in paths:
            sys.path.remove(path)
    return torch, TAPNext


def _tracker_weights(model, weights):
    if isinstance(weights, Mapping):
        weights = weights.get('state_dict', weights)
    if not isinstance(weights, Mapping) or not all(isinstance(key, str) for key in weights):
        raise RuntimeError(f'The TAPNext++ checkpoint has an invalid weight table. {INSTALL_GUIDE}')
    # Official Lightning files use "tapnext." on each model key. The stripped
    # checkpoint from older app installs uses the same keys without the prefix.
    state_dict = {key.removeprefix('tapnext.'): value for key, value in weights.items()}
    if len(state_dict) != len(weights):
        raise RuntimeError(f'The TAPNext++ checkpoint has duplicate weight names. {INSTALL_GUIDE}')
    try:
        missing, unexpected = model.load_state_dict(state_dict, strict=False)
    except RuntimeError as error:
        raise RuntimeError(f'The TAPNext++ checkpoint does not match the tracker. {INSTALL_GUIDE}') from error
    # query_pos_embed is a deterministic sinusoidal buffer already initialized
    # by TAPNext at 256×256. Earlier reduced files omitted that buffer.
    if set(missing) - {'query_pos_embed'} or unexpected:
        raise RuntimeError(f'The TAPNext++ checkpoint does not match the tracker. {INSTALL_GUIDE}')


def load_tracker(assets):
    paths, checkpoint = _tracker_files(assets)
    torch, tapnext = _tracker_runtime(paths)

    torch.set_num_threads(2)
    device = 'mps' if torch.backends.mps.is_available() else 'cpu'
    model = tapnext((MODEL_SIDE, MODEL_SIDE)).eval()
    try:
        weights = torch.load(checkpoint, weights_only=True, map_location='cpu', mmap=True)
    except (OSError, RuntimeError, ValueError, EOFError, UnpicklingError) as error:
        raise RuntimeError(f'Could not read the TAPNext++ checkpoint. {INSTALL_GUIDE}') from error
    _tracker_weights(model, weights)
    del weights
    return torch, model.to(device), device


def track(archive, frame_ids, pixels, torch, model, device, on_frame=None, *, target_ids=None):
    marked_targets = target_ids is not None
    target_ids = tuple(map(str, range(len(pixels)))) if target_ids is None else target_ids
    if len(target_ids) != len(pixels):
        raise ValueError('Each tracked hardware part needs a starting point.')
    state = None
    results = {}
    height, width = 0, 0
    with torch.inference_mode():
        for idx in frame_ids:
            jpeg = np.frombuffer(archive.read(f'{idx:05d}.jpg'), np.uint8)
            image = cv2.imdecode(jpeg, cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
            if image is None:
                raise ValueError(f'Cannot decode camera frame {idx}.')
            rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            initial = state is None
            if initial:
                height, width = rgb.shape[:2]
                factor = MODEL_SIDE / np.array([width, height])
                xy = np.array(pixels) * (np.array([width, height]) - 1) * factor
                queries = torch.as_tensor(np.column_stack((np.zeros(len(xy)), xy[:, ::-1])),
                                          dtype=torch.float32, device=device)[None]
            if rgb.shape[:2] != (height, width):
                raise ValueError('The image size changed during the recording.')
            scaled = cv2.resize(rgb, (MODEL_SIDE, MODEL_SIDE), interpolation=cv2.INTER_AREA)
            video = torch.from_numpy(scaled).to(device)[None, None].float().div_(127.5).sub_(1.)
            coords, _, logits, state = model(video, query_points=queries, state=state)
            queries = None
            xy = coords[0, 0].float().cpu().numpy()[:, ::-1] / factor
            confidence = torch.sigmoid(logits[0, 0, :, 0]).float().cpu().numpy()
            if initial and marked_targets:
                # Keep the verified centers rather than the model's first-frame
                # approximations of its input queries.
                xy = np.array(pixels) * (np.array([width, height]) - 1)
                confidence = np.ones(len(xy))
            minimum = .65 if marked_targets else .5
            found = {port: [float(x), float(y), float(c)]
                     for port, (x, y), c in zip(target_ids, xy, confidence)
                     if (marked_targets or port != '0') and c >= minimum and 0 <= x < width and 0 <= y < height}
            if marked_targets:
                # If the model puts multiple identities on one tiny image
                # region, there is no independent center measurement for them.
                visible = list(found)
                points = np.array([found[port][:2] for port in visible]).reshape(-1, 2)
                close = np.linalg.norm(points[:, None] - points, axis=-1) < 4.
                found = {port: found[port] for port, n in zip(visible, close.sum(axis=1)) if n == 1}
            else:
                marker = find_rgb_premo_marker(rgb)
                if marker is not None:
                    found['0'] = list(marker)
            results[str(idx)] = found
            if on_frame is not None:
                on_frame(idx)
    return results


def track_recording(folder, first, stop, start, coordinates, assets=ASSETS, *, forward_only=False, on_frame=None,
                    target_ids=None):
    cv2.setNumThreads(2)
    torch, model, device = load_tracker(assets)
    began = time.monotonic()
    with ZipFile(folder / 'frames.zip') as archive:
        results = track(archive, range(start, stop), coordinates, torch, model, device, on_frame,
                        target_ids=target_ids)
        if not forward_only and start > first:
            results.update(track(archive, range(start, first - 1, -1), coordinates, torch, model, device, on_frame,
                                 target_ids=target_ids))
    return dict(frames=results, initialization_frame=start, filled_earlier_frames=not forward_only and start > first,
                seconds=round(time.monotonic() - began, 3))


def replay(folder, first, stop, forward_only, assets):
    report = json.loads((folder / 'recognition-replay.json').read_text())['variants']['current']['frames']
    ready = next((row for row in report if first <= row['frame'] < stop
                  and set(row.get('points', {})) == set(map(str, range(6)))), None)
    if ready is None:
        raise ValueError('The automatic bootstrap replay needs one frame with all six hardware points.')
    coordinates = [(ready['points'][str(p)]['x'], ready['points'][str(p)]['y']) for p in range(6)]
    return track_recording(folder, first, stop, ready['frame'], coordinates, assets, forward_only=forward_only)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('--assets', type=Path, default=ASSETS)
    parser.add_argument('--start', type=int, default=0, help='First frame to score')
    parser.add_argument('--stop', type=int, help='Exclusive final frame for a short replay')
    parser.add_argument('--forward-only', action='store_true', help='Disable replaying backwards from the automatic start')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    try:
        count = json.loads((args.folder / 'recording.json').read_text())['frame_count']
        stop = count if args.stop is None else args.stop
        if not 0 <= args.start < stop <= count:
            raise ValueError('Replay range must be inside the recording.')
        result = replay(args.folder, args.start, stop, args.forward_only, args.assets)
        args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    except (ImportError, OSError, ValueError, RuntimeError, KeyError) as error:
        parser.exit(1, f'Replay failed: {error}\n')
    print(f'Saved {len(result["frames"])} image positions to {args.output}')


if __name__ == '__main__':
    main()
