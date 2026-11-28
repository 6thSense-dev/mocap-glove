"""One whole-glove scan, followed by live RGB-D tracking."""

from collections import deque
from concurrent.futures import CancelledError, ThreadPoolExecutor
from dataclasses import dataclass, field
from threading import Lock
import time

import cv2

from coil_keypoint_model import training_crops, train_keypoints
from coil_visual_model import VisualMatch
from hybrid_coil_seeding import verified_tag_centres
from hybrid_coil_tracking import HybridCoilTracker
from iphone_coil_geometry import FINGERS, depth_point
from premo_photo_marker import find_premo_marker
from premo_rgb_marker import find_rgb_premo_marker


ACTIVE = {"waiting", "recording", "preparing"}
OPEN_POSE = "Point the camera at the open glove and PREMO."
RECORD_POSE = "Slowly curl and reopen your fingers, then turn the glove a little. Keep PREMO in view."
RECORD_SECONDS = 7.0
EXTRA_SECONDS = 4.0
INITIAL_RECEIVER_WINDOW = 1.35
TARGETS = {0: "PREMO", **FINGERS}


@dataclass
class Scan:
    hand: str
    phase: str = "waiting"
    message: str = OPEN_POSE
    progress: float = 0.
    tracker: HybridCoilTracker = field(default_factory=HybridCoilTracker)
    last_frame: float | None = None
    waiting_seconds: float = 0.
    recording_seconds: float = 0.
    visible_since: float | None = None
    visible_ports: tuple = ()
    can_anchor_premo: bool = False
    views: deque = field(default_factory=lambda: deque(maxlen=5))
    pending_anchor: tuple | None = None
    manually_seeded: bool = False
    worker_seen: float = field(default_factory=time.monotonic)
    last_seed: float = float("-inf")
    last_crop: float = float("-inf")
    crops: list = field(default_factory=list)
    training: object = None
    preparation_since: float | None = None


class ClipCoils:
    def __init__(self, photos=None, train=train_keypoints, *, receivers=None, anchor=None, video=None,
                 recognition=None):
        self._lock = Lock()
        self._scan = None
        self._trained = None
        self._hand = None
        self._mode = "none"
        self._live_seed_at = float("-inf")
        self._photos = photos
        self._receivers = receivers
        self._anchor = anchor
        self._video = video
        self._video_tracker = None
        self._recognition = recognition
        self._recognition_tracker = None
        self._train = train
        self._training_queue = ThreadPoolExecutor(max_workers=1, thread_name_prefix="coil-appearance")

    def start(self, hand):
        with self._lock:
            if (self._scan is None or self._scan.phase not in ACTIVE
                    or self._scan.phase == "waiting" and self._scan.hand != hand):
                self._cancel_jobs()
                self._scan = Scan(hand)
            return self._status()

    def _cancel_jobs(self):
        if self._scan is not None and self._scan.training is not None:
            self._scan.training.cancel()

    def cancel(self):
        with self._lock:
            if self._scan is not None and self._scan.phase in ACTIVE:
                self._cancel_jobs()
                self._scan = None
            return self._status()

    def anchor(self, hand, stamp, x, y):
        with self._lock:
            scan = self._scan
            if scan is None or scan.phase != "waiting" or scan.hand != hand or not scan.can_anchor_premo:
                raise ValueError("Wait until the scan asks you to point out PREMO.")
            frame = next((frame for frame in scan.views if frame.received_at == stamp), None)
            if frame is None or time.monotonic() - stamp >= 1.2:
                raise ValueError("The picture changed. Hold the glove steady and click PREMO again.")
            h, w = frame.rgb.shape[:2]
            pixel = (x * (w - 1), y * (h - 1))
            if depth_point(frame, (*pixel, 1.)) is None:
                raise ValueError("The iPhone could not read depth there. Click the flat face of PREMO.")
            scan.pending_anchor = (frame, pixel)
            scan.message = "Checking the PREMO spot you marked…"
            return self._status()

    @property
    def active(self):
        with self._lock:
            return self._scan is not None and self._scan.phase in ACTIVE

    def mode(self, hand):
        with self._lock:
            return self._mode if hand == self._hand else "none"

    def wants_frames(self, hand):
        with self._lock:
            return (self._trained is not None and self._hand == hand
                    or self._scan is not None and self._scan.hand == hand and self._scan.phase in ACTIVE)

    def status(self, hand, camera_live=True):
        with self._lock:
            return self._status(camera_live, hand=hand)

    def _status(self, camera_live=True, hand=None):
        scan = self._scan
        if scan is None or hand is not None and scan.hand != hand:
            return dict(state="idle", message="", progress=0.)
        if not camera_live and scan.phase in ACTIVE:
            scan.worker_seen = time.monotonic()
            return dict(state="paused", message="Waiting for the iPhone camera.",
                        progress=scan.progress, visible_ports=scan.visible_ports)
        message = scan.message
        if scan.phase == "waiting":
            idle = time.monotonic() - scan.worker_seen
            if idle > 12:
                self._cancel_jobs()
                scan.phase = "retry"
                scan.can_anchor_premo = False
                message = scan.message = "No usable camera frames reached the scan. Check the iPhone preview and try again."
            elif idle > 3:
                message = "Camera connected. Waiting for a clear colour and depth frame."
        return dict(state=scan.phase, message=message, progress=scan.progress, visible_ports=scan.visible_ports,
                    can_anchor_premo=scan.phase == "waiting" and scan.can_anchor_premo)

    def _update(self, scan, phase, message, progress, *, visible=None, anchor=False):
        with self._lock:
            if self._scan is scan and scan.phase in ACTIVE:
                scan.phase, scan.message, scan.progress = phase, message, progress
                if visible is not None:
                    scan.visible_ports = tuple(sorted(visible))
                scan.can_anchor_premo = anchor
                if phase != "waiting":
                    scan.views.clear()

    def process(self, frame, landmarks, hand):
        with self._lock:
            scan = self._scan if self._scan is not None and self._scan.hand == hand else None
            trained = self._trained if self._hand == hand else None
            if scan is not None:
                scan.worker_seen = time.monotonic()
        if scan is None or scan.phase not in ACTIVE or frame.received_at is None:
            return self._track_live(trained, frame, landmarks) if trained is not None else {}
        elapsed = 0. if scan.last_frame is None else max(0., frame.received_at - scan.last_frame)
        scan.last_frame = frame.received_at
        if scan.phase == "waiting":
            scan.waiting_seconds += min(3., elapsed)
            matches = self._initialize(scan, frame, landmarks)
            self._assist_video(scan.tracker, frame, matches)
            with self._lock:
                if self._scan is scan and scan.phase == "waiting" and scan.can_anchor_premo:
                    scan.views.append(frame)
            return matches
        matches = scan.tracker.track(frame, landmarks, learn=scan.phase == "recording")
        self._recognize_receivers(scan.tracker, frame, matches)
        self._assist_video(scan.tracker, frame, matches)
        if scan.phase == "recording":
            scan.recording_seconds += min(1.5, elapsed)
            self._record(scan, frame, landmarks, matches)
        else:
            self._finish(scan)
        return matches

    def _initialize(self, scan, frame, landmarks):
        stamp = frame.received_at
        with self._lock:
            manual, scan.pending_anchor = scan.pending_anchor, None
        scanned = stamp - scan.last_seed >= 0.26
        if scanned:
            scan.last_seed = stamp
        if manual is not None:
            marked_frame, pixel = manual
            marked = self._confirmed_hardware(marked_frame)
            marked[0] = pixel
            confirmed = scan.tracker.seed(marked_frame, {}, marked, tagged_ports=marked.keys())
            scan.manually_seeded = 0 in confirmed
        seen = scan.tracker.track(frame, landmarks)
        if scanned and self._recognition is None:
            self._refresh_hardware(scan.tracker, frame, seen)
        self._recognize_receivers(scan.tracker, frame, seen)
        visible = {port for port, match in seen.items() if match.point_mm is not None}
        ready = 0 in visible and len(visible) >= 2
        scan.visible_since = (scan.visible_since if scan.visible_since is not None else stamp) if ready else None
        known_ports = scan.tracker.seeded_ports()
        target_wait = INITIAL_RECEIVER_WINDOW
        if len(known_ports) >= 4:
            target_wait = 0.55 if 1 in known_ports else 2.6
        has_hold = scan.visible_since is not None and stamp - scan.visible_since >= target_wait
        if ready and (len(seen) == len(TARGETS) or has_hold or scan.manually_seeded):
            self._update(scan, "recording", RECORD_POSE, 0.12, visible=seen)
            return seen

        usable_depth = any(depth_point(frame, point) is not None for name, point in landmarks.items()
                           if name.endswith("Tip") or name == "wrist")
        anchor = scan.waiting_seconds >= 3 and 0 not in visible and bool(visible)
        if manual is not None and not scan.manually_seeded:
            message = "Keep the PREMO face in focus and click it again."
        elif anchor:
            message = "Click the PREMO transmitter in the preview once."
        elif ready and 1 not in visible and len(visible) >= 4:
            message = "Turn the thumb slightly so the small black board faces the camera."
        elif ready:
            message = f"PREMO and {len(visible) - 1} of 5 receivers in view. Keep the boards visible a moment."
        elif 0 in visible or scan.manually_seeded:
            message = "Show one fingertip coil face alongside PREMO."
        elif landmarks and not usable_depth:
            message = "The hand is visible, but its depth is missing. Move the iPhone a little farther back."
        elif self._photos is not None and not self._photos.ready and not visible:
            message = "No known glove hardware in view. Add reference photos of this prototype for recognition."
        else:
            message = "Looking for the prototype’s coil housings. Face the visible hardware toward the iPhone."

        limit = 28 if not anchor else 50
        if scan.waiting_seconds >= limit:
            message = "Scan timed out. " + message.replace("Click the PREMO transmitter in the preview once.",
                                                         "Try again with PREMO in view.")
            self._update(scan, "retry", message, 0., visible=visible)
        else:
            self._update(scan, "waiting", message, min(0.10, len(seen) * 0.016), visible=seen,
                         anchor=anchor)
        return seen

    def _confirmed_hardware(self, frame, tracked=None):
        if self._photos is None or not self._photos.ready:
            return verified_tag_centres(frame)
        marker = find_premo_marker(frame)
        found = self._photos.match(frame, premo=marker)
        if marker is not None:
            found[0] = marker
            if self._receivers is not None and len(found) < len(TARGETS):
                predictions = self._receivers.match(frame, marker)
                found = {**predictions, **found}
        if self._anchor is not None:
            height, width = frame.rgb.shape[:2]
            current = {port: (match.x * (width - 1), match.y * (height - 1))
                       for port, match in (tracked or {}).items() if match.point_mm is not None}
            known = {**found, **current}
            premo = known.get(0)
            if premo is not None:
                for port in FINGERS:
                    if port in current or port != 1 and port in known:
                        continue
                    if sum(other > 1 and other != port for other in known) < 2:
                        continue
                    point = self._anchor.match(frame, premo, known, port=port)
                    if point is not None:
                        known[port] = found[port] = point
                    elif port == 1:
                        known.pop(1, None)
                        found.pop(1, None)
        return found

    def _recognize_receivers(self, tracker, frame, matches):
        if self._recognition is None:
            return
        if 0 not in matches:
            self._refresh_premo(tracker, frame, matches)
        if self._recognition_tracker is not tracker:
            self._recognition.reset()
            self._recognition_tracker = tracker
        hints = tracker.recognition_hints(frame)
        broad = len(hints) < len(FINGERS) or bool(hints.keys() - matches.keys())
        detections = self._recognition.update(frame, hints.values(), global_search=broad)
        if detections and broad and 0 in matches and self._receivers is not None:
            height, width = frame.rgb.shape[:2]
            known = {port: (match.x * (width - 1), match.y * (height - 1))
                     for port, match in matches.items()}
            centres = self._receivers.identify(frame, known[0], detections, known)
            if len(centres) == len(FINGERS):
                corrected = tracker.reidentify_receivers(frame, centres)
                if corrected:
                    matches.update(corrected)
                    return
            fresh = {port: pixel for port, pixel in centres.items() if port not in hints}
            matches.update(tracker.add_seeds(frame, {}, fresh, tagged_ports=fresh.keys()))
        matches.update(tracker.apply_recognition(frame, detections))

    def _assist_video(self, tracker, frame, matches):
        if self._recognition is not None or self._video is None or self._receivers is None:
            return
        if self._video_tracker is not tracker:
            self._video.reset()
            self._video_tracker = tracker
        self._video.observe(frame, matches)
        hints = self._video.hints(frame, matches)
        if hints:
            confirmed = self._receivers.match_near(frame, hints)
            matches.update(tracker.add_seeds(frame, {}, confirmed, tagged_ports=confirmed.keys()))

    def _refresh_hardware(self, tracker, frame, matches):
        if self._receivers is not None:
            hints = tracker.recovery_hints(frame)
            if hints:
                verified = self._receivers.match_near(frame, hints)
                matches.update(tracker.add_seeds(frame, {}, verified, tagged_ports=verified.keys()))
        if len(matches) < len(TARGETS):
            centres = self._confirmed_hardware(frame, matches)
            if tracker.seeded_ports():
                matches.update(tracker.add_seeds(frame, {}, centres, tagged_ports=centres.keys()))
            elif centres:
                matches.update(tracker.seed(frame, {}, centres, tagged_ports=centres.keys()))

    @staticmethod
    def _refresh_premo(tracker, frame, matches):
        marker = find_rgb_premo_marker(frame.rgb)
        if marker is None:
            return
        if tracker.seeded_ports():
            matches.update(tracker.add_seeds(frame, {}, {0: marker}, tagged_ports=(0,)))
        else:
            matches.update(tracker.seed(frame, {}, {0: marker}, tagged_ports=(0,)))
        if 0 not in matches:
            height, width = frame.rgb.shape[:2]
            x, y = marker
            matches[0] = VisualMatch(x / (width - 1), y / (height - 1),
                                     depth_point(frame, (x, y, 1.0)), .90)

    def _record(self, scan, frame, landmarks, matches):
        stamp = frame.received_at
        seeded = set(scan.tracker.seeded_ports())
        if (self._recognition is None and (len(seeded) < len(TARGETS) or not seeded <= matches.keys())
                and stamp - scan.last_seed >= 0.5):
            scan.last_seed = stamp
            self._refresh_hardware(scan.tracker, frame, matches)
        video = self._video is not None and self._video.available()
        train_appearance = not video and self._recognition is None
        if train_appearance and len(matches) >= 2 and stamp - scan.last_crop >= 0.20 and len(scan.crops) < 44:
            scan.last_crop = stamp
            crops = training_crops(frame, matches)
            if len(crops) >= 2:
                scan.crops.append(crops)
        elapsed = scan.recording_seconds
        complete = len(scan.tracker.seeded_ports()) == len(TARGETS)
        if self._recognition is None:
            duration = RECORD_SECONDS if complete else RECORD_SECONDS + EXTRA_SECONDS
        else:
            # Live recognition keeps finding missing boards after setup.
            duration = 2.8 if complete else 5.0
        if elapsed < duration:
            self._update(scan, "recording", RECORD_POSE, 0.12 + 0.76 * min(1., elapsed / duration),
                         visible=matches)
            return
        if train_appearance:
            scan.training = self._training_queue.submit(self._train, scan.crops, scan.tracker.last_point)
        scan.preparation_since = time.monotonic()
        self._update(scan, "preparing", "Checking the receiver tracks.", 0.92)

    def _track_live(self, tracker, frame, landmarks):
        matches = tracker.track(frame, landmarks)
        self._recognize_receivers(tracker, frame, matches)
        self._assist_video(tracker, frame, matches)
        seeds = set(tracker.seeded_ports())
        stamp = frame.received_at
        if (self._recognition is None and (len(seeds) < len(TARGETS) or not seeds <= matches.keys())
                and stamp is not None and stamp - self._live_seed_at >= .65):
            self._live_seed_at = stamp
            self._refresh_hardware(tracker, frame, matches)
            if set(tracker.seeded_ports()) != seeds:
                with self._lock:
                    scan = self._scan
                    if scan is not None and scan.tracker is tracker and scan.phase == "done":
                        scan.message = self._ready_message(len(tracker.seeded_ports()) - 1)
        return matches

    @staticmethod
    def _ready_message(receivers):
        return ("Live tracking is ready." if receivers == len(FINGERS)
                else f"The scan identified {receivers} of {len(FINGERS)} receivers. Show the other coil faces to add them.")

    def _finish(self, scan):
        if scan.training is not None and not scan.training.done() and time.monotonic() - scan.preparation_since < 15:
            return
        detector = None
        if scan.training is not None and scan.training.done():
            try:
                detector = scan.training.result()
            except (CancelledError, ImportError, OSError, ValueError, RuntimeError, cv2.error) as error:
                print(f"Coil keypoint training could not finish: {error}", flush=True)
                detector = None
        if detector is not None:
            scan.tracker.set_detector(detector)
        learned = len(scan.tracker.seeded_ports()) - 1
        with self._lock:
            if self._scan is not scan:
                return
            if not scan.tracker.ready:
                scan.phase, scan.message, scan.progress = "retry", "Try again with PREMO and the receiver faces in view.", 0.
                return
            self._trained, self._hand = scan.tracker, scan.hand
            self._mode = ("receiver-recognition" if self._recognition is not None
                          else "video-assisted" if self._video is not None and self._video.available()
                          else "cnn" if detector is not None else "tracker")
            scan.phase, scan.progress = "done", 1.
            scan.message = self._ready_message(learned)
            scan.crops = []
            scan.training = None
