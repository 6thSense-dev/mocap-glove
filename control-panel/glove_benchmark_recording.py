"""Save an opt-in, time-bounded iPhone benchmark run for local replay."""

from io import BytesIO
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import cv2
import numpy as np


RECORD_SECONDS = 24
WARMUP_SECONDS = 10


class BenchmarkRecording:
    def __init__(self, directory):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=False)
        self.archive = None
        self.first = self.last = None
        self.count = 0
        self.done = False
        print(f"Glove benchmark armed at {self.directory}", flush=True)

    def offer(self, frame):
        if self.done or frame.color_jpeg is None or frame.received_at is None:
            return
        stamp = frame.received_at
        if self.archive is None:
            self.archive = ZipFile(self.directory / 'frames.zip', 'w')
            self.first = stamp
            print("Glove benchmark recording started", flush=True)
        if stamp - self.first > RECORD_SECONDS:
            self.finish()
            return
        lens = frame.lens_correction
        native = frame.native_depth_m is not None
        confidence = frame.native_confidence if native else frame.confidence
        depth = frame.native_depth_m if native else frame.depth_m
        data = BytesIO()
        np.savez(data, depth_m=depth, K=frame.K, received_at=stamp,
                 confidence=confidence if confidence is not None else np.empty(0, np.uint8),
                 capture_window=frame.capture_window or (), distortion=lens['table'] if lens else (),
                 distortion_center=lens['center'] if lens else (),
                 reference_size=(lens['reference_width'], lens['reference_height']) if lens else ())
        name = f'{self.count:05d}'
        self.archive.writestr(name + '.jpg', frame.color_jpeg)
        self.archive.writestr(name + '.npz', data.getbuffer())
        self.count += 1
        self.last = stamp

    def finish_if_elapsed(self, now):
        if self.first is not None and now - self.first > RECORD_SECONDS:
            self.finish()

    def finish(self):
        if self.done or self.archive is None:
            return
        self.done = True
        self.archive.close()
        metadata = {'format_version': 1, 'hand': 'right', 'seconds_requested': RECORD_SECONDS,
                    'warmup_seconds': WARMUP_SECONDS, 'capture_seconds': self.last - self.first,
                    'frame_count': self.count}
        temp = self.directory / 'recording.tmp'
        temp.write_text(json.dumps(metadata, indent=2) + '\n')
        temp.replace(self.directory / 'recording.json')
        print(f"Glove benchmark saved {self.count} frames", flush=True)


def export_video(directory):
    """Export a playback-compatible H.264 MP4 from the paired frame archive."""
    directory = Path(directory)
    metadata = json.loads((directory / 'recording.json').read_text())
    count = metadata['frame_count']
    if count < 2 or metadata['capture_seconds'] <= 0:
        raise ValueError('The benchmark did not receive enough video frames.')
    fps = (count - 1) / metadata['capture_seconds']
    with TemporaryDirectory(prefix='.video-export-', dir=directory) as work:
        source = Path(work) / 'color.mp4'
        output = Path(work) / 'playback.mp4'
        _write_color_video(directory / 'frames.zip', source, count, fps)
        result = subprocess.run([
            '/usr/bin/avconvert', '--source', str(source), '--preset', 'PresetHighestQuality',
            '--output', str(output),
        ], capture_output=True, text=True)
        if result.returncode != 0 or not output.is_file():
            raise OSError(f'Could not export the H.264 benchmark video. {result.stderr.strip()}')
        output.replace(directory / 'glove-benchmark.mp4')


def _write_color_video(archive_path, video_path, count, fps):
    with ZipFile(archive_path) as archive:
        output = None
        try:
            for index in range(count):
                rgb = np.frombuffer(archive.read(f'{index:05d}.jpg'), dtype=np.uint8)
                image = cv2.imdecode(rgb, cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
                if image is None:
                    raise ValueError(f'Invalid video frame {index}.')
                if output is None:
                    output = cv2.VideoWriter(str(video_path),
                                             cv2.VideoWriter_fourcc(*'mp4v'), fps, image.shape[1::-1])
                    if not output.isOpened():
                        raise OSError('The MP4 encoder could not open the benchmark video.')
                output.write(image)
        finally:
            if output is not None:
                output.release()
