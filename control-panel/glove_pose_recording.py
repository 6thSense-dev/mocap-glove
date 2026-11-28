"""Save synchronized RGB-D and inductor samples for an offline pose test."""

from copy import deepcopy
from io import BytesIO
import json
import math
from pathlib import Path
from threading import Lock
import time
from zipfile import ZipFile

import numpy as np


def _number(value):
    return type(value) in (float, int) and math.isfinite(value)


def _window(value):
    if (isinstance(value, (tuple, list)) and len(value) == 2
            and all(_number(stamp) for stamp in value) and value[0] <= value[1]):
        return tuple(value)
    return None


def _label(value):
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip() or len(value.strip()) > 80:
        raise ValueError("Enter a pose name of up to 80 characters.")
    return value.strip()


def _frame_arrays(frame):
    # Match the existing RGB-D replay archive. Keep native depth to avoid
    # locking the recording to this version's alignment or sampling policy.
    lens = frame.lens_correction
    if frame.native_depth_m is not None:
        depth, confidence = frame.native_depth_m, frame.native_confidence
    else:
        depth, confidence = frame.depth_m, frame.confidence
    payload = BytesIO()
    np.savez(payload, depth_m=depth, K=frame.K, received_at=frame.received_at,
             confidence=confidence if confidence is not None else np.empty(0, np.uint8),
             capture_window=frame.capture_window or (), distortion=lens['table'] if lens else (),
             distortion_center=lens['center'] if lens else (),
             reference_size=(lens['reference_width'], lens['reference_height']) if lens else ())
    return payload.getbuffer()


class PoseRecording:
    """A single take. Camera and inductor producers can write concurrently.

    Timing is on the Mac's monotonic clock. Pose labels describe half-open
    intervals independent of either sample stream. A transition leaves camera
    frames and inductor cycles in the archive without a scored pose.
    """

    def __init__(self, directory, *, hand, config, pose=None, started_at=None, max_seconds=120, hardware_profile=None):
        start = time.monotonic() if started_at is None else started_at
        pose = _label(pose)
        if hand not in ('left', 'right'):
            raise ValueError("Choose which hand is wearing the glove.")
        if not _number(start) or not _number(max_seconds) or max_seconds <= 0:
            raise ValueError("The pose recording needs a valid duration.")
        self.directory = Path(directory)
        self.hand = hand
        self.started_at = start
        self.max_seconds = max_seconds
        self.deadline = start + max_seconds
        self.calibration = deepcopy({'tdk_identity': config.get('tdk_identity'),
                                     'tdk_scales': config.get('tdk_scales', {})})
        self._hardware_profile = hardware_profile.summary if hardware_profile is not None else None
        self._lock = Lock()
        self._ended_at = None
        self._closed = False
        self._saved = False
        self._reason = None
        self._pose_event_at = start
        self._poses = []
        self._active_pose = None
        self._first_frame = self._last_frame = None
        self._last_cycle_end = None
        self._frame_count = self._glove_cycle_count = 0
        self.directory.mkdir(mode=0o700, parents=True, exist_ok=False)
        if hardware_profile is not None:
            hardware_profile.snapshot(self.directory)
        self._archive = ZipFile(self.directory / 'frames.zip', 'x')
        try:
            self._magnetic = (self.directory / 'magnetic.jsonl').open('x', encoding='utf-8', buffering=1)
        except OSError:
            self._archive.close()
            raise
        self._mark_pose_locked(pose, start)

    def offer_frame(self, frame):
        """Save original JPEG and native depth for a new camera frame."""
        stamp = frame.received_at
        window = _window(frame.capture_window)
        if (frame.color_jpeg is None or not _number(stamp)
                or frame.capture_window is not None and (window is None or window[1] > stamp)):
            return False
        with self._lock:
            if (not self._accept_locked(stamp) or window is not None and window[0] < self.started_at
                    or self._last_frame is not None and stamp <= self._last_frame):
                return False
            arrays = _frame_arrays(frame)
            key = f'{self._frame_count:05d}'
            self._archive.writestr(key + '.jpg', frame.color_jpeg)
            self._archive.writestr(key + '.npz', arrays)
            if self._first_frame is None:
                self._first_frame = stamp
            self._last_frame = stamp
            self._frame_count += 1
            return True

    def offer_glove(self, reading):
        """Save each timed magnetic cycle, preserving ranges and transmitter-frame position."""
        capture = reading.capture
        window = _window(capture.window)
        if window is None or window[0] < self.started_at:
            return False
        with self._lock:
            if (not self._accept_locked(window[1])
                    or self._last_cycle_end is not None and window[1] <= self._last_cycle_end):
                return False
            readings = {}
            for port, value in capture.readings.items():
                sample = {'range_mm': value.range_mm, 'native_range': value.native_range}
                if value.transmitter_xyz_native is not None:
                    sample['transmitter_xyz_native'] = value.transmitter_xyz_native
                readings[str(port)] = sample
            record = {'window': window, 'identity': reading.identity, 'readings': readings}
            self._magnetic.write(json.dumps(record, allow_nan=False, separators=(',', ':')) + '\n')
            self._last_cycle_end = window[1]
            self._glove_cycle_count += 1
            return True

    def mark_pose(self, label=None, at=None):
        """Close the current hold and optionally begin a new one."""
        label = _label(label)
        with self._lock:
            stamp = time.monotonic() if at is None else at
            if not _number(stamp) or stamp < self._pose_event_at:
                raise ValueError("Pose times must be in recording order.")
            if self._accept_locked(stamp):
                self._mark_pose_locked(label, stamp)
            return self._status_locked(stamp)

    def _mark_pose_locked(self, label, stamp):
        if self._active_pose is not None:
            self._active_pose['ended_at'] = stamp
        self._active_pose = None
        self._pose_event_at = stamp
        if label is not None:
            self._active_pose = {'id': len(self._poses) + 1, 'label': label,
                                 'started_at': stamp, 'ended_at': None}
            self._poses.append(self._active_pose)

    def finish_if_elapsed(self, now=None):
        with self._lock:
            stamp = time.monotonic() if now is None else now
            if self._ended_at is None and stamp >= self.deadline:
                self._finish_locked(self.deadline, None)
            return self._status_locked(stamp)

    def _accept_locked(self, stamp):
        if self._ended_at is not None or stamp < self.started_at:
            return False
        if stamp >= self.deadline:
            self._finish_locked(self.deadline, None)
            return False
        return True

    def finish(self, reason=None, *, ended_at=None):
        """Finalize a complete or interrupted take and its replay manifest."""
        with self._lock:
            now = time.monotonic()
            if self._ended_at is None:
                if ended_at is None:
                    ended_at = max(now, self._pose_event_at, self._last_frame or self.started_at,
                                   self._last_cycle_end or self.started_at)
                elif not _number(ended_at) or ended_at < self._pose_event_at:
                    raise ValueError("The recording end must follow its last pose change.")
                end = min(self.deadline, ended_at)
                self._finish_locked(end, reason)
            elif self._closed and not self._saved:
                self._save_metadata_locked()
            return self._status_locked(now)

    def _finish_locked(self, stamp, reason):
        self._mark_pose_locked(None, stamp)
        self._reason = reason
        self._ended_at = stamp
        try:
            self._archive.close()
        finally:
            self._magnetic.close()
        self._closed = True
        self._save_metadata_locked()

    def _save_metadata_locked(self):
        capture_seconds = 0 if self._first_frame is None else self._last_frame - self._first_frame
        metadata = {'format_version': 1, 'kind': 'glove_pose_recording', 'hand': self.hand,
                    'frame_count': self._frame_count, 'capture_seconds': capture_seconds, 'warmup_seconds': 0,
                    'started_at': self.started_at, 'ended_at': self._ended_at, 'max_seconds': self.max_seconds,
                    'poses': self._poses, 'glove_cycle_count': self._glove_cycle_count,
                    'calibration': self.calibration, 'stop_reason': self._reason}
        if self._hardware_profile is not None:
            metadata['hardware_profile'] = self._hardware_profile
        temp = self.directory / 'recording.tmp'
        temp.write_text(json.dumps(metadata, allow_nan=False, indent=2) + '\n', encoding='utf-8')
        temp.replace(self.directory / 'recording.json')
        self._saved = True

    def status(self):
        with self._lock:
            return self._status_locked(time.monotonic())

    def _status_locked(self, now):
        end = self._ended_at if self._ended_at is not None else min(now, self.deadline)
        state = 'done' if self._saved else 'recording' if self._ended_at is None else 'error'
        return {'state': state,
                'frame_count': self._frame_count, 'glove_cycle_count': self._glove_cycle_count,
                'elapsed_seconds': max(0, end - self.started_at), 'max_seconds': self.max_seconds,
                'pose': dict(self._active_pose) if self._active_pose is not None else None,
                'pose_count': len(self._poses), 'stop_reason': self._reason}
