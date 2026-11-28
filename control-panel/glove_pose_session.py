"""Manage one guided recording and offline analysis without live tracking."""

from collections import deque
from copy import deepcopy
from dataclasses import dataclass
from datetime import datetime
import json
import math
from pathlib import Path
from threading import Event, Lock, Thread
import time
from uuid import uuid4
from zipfile import BadZipFile

import cv2

from glove_pose_analysis import analyze_pose_recording
from glove_pose_recording import PoseRecording
from glove_pose_review import raw_image, recordings, saved_recording, saved_report
from iphone_tdk import GloveCapture
from live_coil_glove import CAPTURE_INTERVAL_SECONDS, LiveGloveReading


DEFAULT_POSES = ('Fingers together', 'Fingers spread', 'Thumb out', 'Slight wrist tilt')
MOVE_SECONDS = 2.0
HOLD_SECONDS = 4.0
MAX_CUSTOM_POSES = 7
CAPTURING = frozenset(('connecting', 'positioning', 'holding', 'saving'))
_CAPTURE_ERRORS = (OSError, RuntimeError, ValueError, TypeError, KeyError, BadZipFile, cv2.error)


@dataclass(frozen=True)
class Hold:
    label: str
    move_at: float
    hold_at: float
    end_at: float


def pose_names(value):
    if value is None:
        value = DEFAULT_POSES
    elif not isinstance(value, list) or not 1 <= len(value) <= MAX_CUSTOM_POSES:
        raise ValueError('Enter one to seven poses after the open-hand hold.')
    if any(not isinstance(name, str) or not name.strip() or len(name.strip()) > 80 for name in value):
        raise ValueError('Each pose needs a name of up to 80 characters.')
    return ('Open hand', *(name.strip() for name in value))


def make_schedule(labels, start):
    step = MOVE_SECONDS + HOLD_SECONDS
    return tuple(Hold(label, start + idx * step, start + idx * step + MOVE_SECONDS,
                      start + (idx + 1) * step) for idx, label in enumerate(labels))


class PoseAccuracySession:
    def __init__(self, root, operation, camera_is_live, *, assets=None):
        self.root = Path(root)
        self._assets = Path(assets) if assets is not None else self.root.parent
        self._operation = operation
        self._camera_is_live = camera_is_live
        self._lock = Lock()
        self._stop = Event()
        self._stop_at = None
        self._worker = None
        self._recording = None
        self._directory = None
        self._report = None
        self._schedule = ()
        self._pose_total = 0
        self._receiver_ports = None
        self._profile_id = None
        self._metadata = {}
        self._message = 'Ready when the iPhone and glove hub are connected.'
        self._state = 'idle'
        self._progress = 0.
        self._capture_error = None
        self._saved_notice = None
        self._restore()

    def _restore(self):
        history = recordings(self.root)
        if not history:
            return
        folder, metadata = saved_recording(self.root, history[0]['id'])
        if folder is None:
            return
        self._directory, self._metadata = folder, metadata
        self._pose_total = len(metadata['poses'])
        self._saved_notice = metadata.get('stop_reason')
        self._report = saved_report(folder)
        if self._report is None:
            self._state = 'error'
            self._message = 'The recording is saved. Analyze it to see the results.'
        else:
            self._state, self._message, self._progress = 'done', 'Pose report ready.', 1.

    @property
    def capturing(self):
        with self._lock:
            return self._state in CAPTURING

    def start(self, hand, labels, config, *, hardware_profile=None):
        with self._lock:
            if self._worker is not None:
                raise ValueError('Finish the current recording or analysis first.')
            if not self._operation.acquire(blocking=False):
                raise ValueError('Another glove measurement is running. Stop it before recording poses.')
            run_id = datetime.now().strftime('%Y%m%d-%H%M%S') + '-' + uuid4().hex[:8]
            self._directory = self.root / run_id
            self._report = None
            self._metadata = {}
            self._schedule = ()
            self._pose_total = len(labels)
            self._receiver_ports = hardware_profile.ports if hardware_profile is not None else None
            self._profile_id = hardware_profile.data['id'] if hardware_profile is not None else None
            self._stop_at = None
            self._stop.clear()
            self._capture_error = self._saved_notice = None
            self._state, self._message, self._progress = 'connecting', 'Getting the glove ready.', 0.
            args = (self._directory, hand, labels, deepcopy(config), hardware_profile)
            self._worker = Thread(target=self._run_capture, args=args,
                                  name='pose-capture', daemon=True)
            try:
                self._worker.start()
            except RuntimeError:
                self._operation.release()
                self._worker = None
                self._state, self._message = 'error', 'Could not start the pose recording.'
                raise

    def stop(self):
        with self._lock:
            if self._state in CAPTURING and self._stop_at is None:
                self._stop_at = time.monotonic()
                self._stop.set()
                self._state, self._message = 'saving', 'Saving the poses recorded so far.'

    def retry(self):
        with self._lock:
            if not self._can_retry_locked():
                raise ValueError('There is no saved take ready to analyze again.')
            self._state, self._message, self._progress = 'processing', 'Preparing the offline analysis.', 0.
            self._worker = Thread(target=self._retry_analysis, args=(self._directory,), name='pose-analysis', daemon=True)
            try:
                self._worker.start()
            except RuntimeError:
                self._worker = None
                self._state, self._message = 'error', 'Could not start the offline analysis.'
                raise

    def _can_retry_locked(self):
        return (self._worker is None and self._state == 'error' and self._metadata.get('frame_count', 0) >= 2
                and self._metadata.get('glove_cycle_count', 0) > 0 and bool(self._metadata.get('poses')))

    def offer_frame(self, frame):
        with self._lock:
            recording = self._recording
            stop_at = self._stop_at
        if (recording is None or frame.received_at is None or frame.received_at >= recording.deadline
                or stop_at is not None and frame.received_at >= stop_at):
            return
        try:
            recording.offer_frame(frame)
        except _CAPTURE_ERRORS as error:
            with self._lock:
                self._capture_error = f'Could not save a camera frame. {error}'
            self.stop()

    def status(self):
        with self._lock:
            now = time.monotonic()
            state, message = self._state, self._message
            progress = self._progress
            step_index, label, seconds, hold_progress = None, None, None, None
            if state in ('positioning', 'holding'):
                start, end = self._schedule[0].move_at, self._schedule[-1].end_at
                progress = min(1., max(0., (now - start) / (end - start)))
                for index, step in enumerate(self._schedule, 1):
                    if now >= step.end_at:
                        continue
                    step_index, label = index, step.label
                    if now < step.hold_at:
                        state, message, seconds = 'positioning', f'Move into {label.lower()}.', step.hold_at - now
                    else:
                        state, message, seconds = 'holding', 'Hold still.', step.end_at - now
                        hold_progress = (now - step.hold_at) / (step.end_at - step.hold_at)
                    break
                if step_index is None:
                    state, message = 'saving', 'Saving the recording.'
            counts = self._recording.status() if self._recording is not None else self._metadata
            hand = self._recording.hand if self._recording is not None else self._metadata.get('hand')
            run = dict(state=state, message=message, pose_index=step_index, pose_total=self._pose_total,
                       pose=label, hand=hand, receiver_ports=self._receiver_ports, hold_progress=hold_progress,
                       profile_id=self._profile_id if state in CAPTURING else None,
                       seconds_left=math.ceil(max(0., seconds)) if seconds is not None else None,
                       frame_count=counts.get('frame_count', 0), glove_cycle_count=counts.get('glove_cycle_count', 0),
                       progress=progress, run_id=self._directory.name if self._directory else None,
                       can_retry=self._can_retry_locked(), notice=self._saved_notice)
            return run, self._report

    def image(self, run_id, index):
        folder, metadata = saved_recording(self.root, run_id)
        if folder is None or not 0 <= index < metadata['frame_count']:
            return None
        return raw_image(folder, index)

    def _cutoff(self, deadline, now):
        with self._lock:
            return min(deadline, now, self._stop_at if self._stop_at is not None else now)

    @staticmethod
    def _mark_holds(recording, events, at):
        while events and events[0][0] <= at:
            stamp, label = events.popleft()
            recording.mark_pose(label, at=stamp)

    def _run_capture(self, folder, hand, labels, config, hardware_profile):
        try:
            self._capture(folder, hand, labels, config, hardware_profile)
            with self._lock:
                metadata = self._metadata
                failure = self._saved_notice
            if metadata.get('frame_count', 0) < 2 or not metadata.get('poses') or not metadata.get('glove_cycle_count'):
                raise ValueError(failure or 'Record at least one held pose with the iPhone and selected receivers before stopping.')
            self._analyze(folder)
        except _CAPTURE_ERRORS as error:
            with self._lock:
                self._state, self._message = 'error', str(error)
        finally:
            with self._lock:
                self._worker = None

    def _capture(self, folder, hand, labels, config, hardware_profile=None):
        recording = None
        events = deque()
        problem = None
        try:
            capture = GloveCapture(ports=hardware_profile.ports) if hardware_profile is not None else GloveCapture()
            with capture as glove:
                if self._stop.is_set():
                    return
                if not self._camera_is_live():
                    raise ValueError('The iPhone preview stopped before recording. Start Glove Depth and try again.')
                origin = time.monotonic()
                schedule = make_schedule(labels, origin)
                deadline = schedule[-1].end_at
                recording = PoseRecording(folder, hand=hand, config=config, started_at=origin,
                                          max_seconds=deadline - origin, hardware_profile=hardware_profile)
                events = deque(event for step in schedule for event in ((step.hold_at, step.label), (step.end_at, None)))
                with self._lock:
                    self._schedule, self._recording = schedule, recording
                    if not self._stop.is_set():
                        self._state = 'positioning'
                while not self._stop.is_set() and (now := time.monotonic()) < deadline:
                    self._mark_holds(recording, events, self._cutoff(deadline, now))
                    if not self._camera_is_live():
                        raise ValueError('The iPhone stream was lost. The recorded portion was kept.')
                    cycle = glove.capture_timed()
                    after = time.monotonic()
                    if cycle.window[1] < deadline and cycle.window[1] <= self._cutoff(deadline, after):
                        recording.offer_glove(LiveGloveReading(cycle, glove.identity))
                    delay = min(deadline, now + CAPTURE_INTERVAL_SECONDS) - after
                    self._stop.wait(max(0., delay))
        except _CAPTURE_ERRORS as error:
            problem = str(error)
        finally:
            try:
                if recording is not None:
                    with self._lock:
                        self._recording = None
                        self._state, self._message = 'saving', 'Saving the camera and glove readings.'
                        problem = self._capture_error or problem
                    cutoff = max(recording.started_at, self._cutoff(recording.deadline, time.monotonic()))
                    self._mark_holds(recording, events, cutoff)
                    recording.finish(problem, ended_at=cutoff)
                    metadata = json.loads((folder / 'recording.json').read_text(encoding='utf-8'))
                    with self._lock:
                        self._metadata = metadata
                        self._saved_notice = problem
            finally:
                self._operation.release()
        if recording is None:
            raise ValueError(problem or 'Recording stopped before both devices were ready.')

    def _retry_analysis(self, folder):
        try:
            self._analyze(folder)
        except _CAPTURE_ERRORS as error:
            with self._lock:
                self._state, self._message = 'error', str(error)
        finally:
            with self._lock:
                self._worker = None

    def _analyze(self, folder):
        def update(message, progress):
            with self._lock:
                self._state, self._message, self._progress = 'processing', message, progress

        report = analyze_pose_recording(folder, assets=self._assets, progress=update)
        with self._lock:
            self._report = report
            self._state, self._message, self._progress = 'done', 'Pose report ready.', 1.
