"""Local iPhone TrueDepth, Apple Vision, and TDK coil-distance comparison."""

import argparse
import base64
import collections
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import copy
from dataclasses import dataclass, field
import json
import math
import threading
import time
from http.server import ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit
from uuid import uuid4

import cv2
import numpy as np

from apple_hand_pose import AppleHandPose, HandCandidate
from camera_tag_check import Handler as LocalHandler
from coil_live_compare import LiveOptics
from glove_benchmark_recording import BenchmarkRecording
from glove_pose_depth_preview import PoseDepthPreview
from glove_pose_profiles import available_profiles, load_profile, receiver_ports, save_profile
from glove_pose_review import frame_review, recordings, review_report, saved_recording
from glove_pose_session import CAPTURING as POSE_CAPTURING, PoseAccuracySession, pose_names
from glove_pose_setup_suggestions import setup_suggestions
from guided_coil_setup import ACTIVE as GUIDE_ACTIVE, COLLECTING as GUIDE_COLLECTING, GuidedCoilSetup
from iphone_coil_geometry import (FINGERS, LANDMARK_PREFIX, TAG_IDS, depth_point,
                                  detect_markers, observe, overlay, separation, visible_markers)
from iphone_depth import DepthFrame, IPhoneDepthError
from iphone_tdk import GloveCapture, TdkReading, TimedTdkCapture, glove_usb_status
from live_coil_glove import LiveGlove
from native_iphone_depth import NativeIPhoneDepth


PAGE = Path(__file__).with_name("iphone-coil-check.html")
LIVE_PAGE = PAGE.with_name("coil-live.html")
POSE_PAGE = PAGE.with_name("glove-pose-accuracy.html")
PREVIEW_PAGE = PAGE.with_name("iphone-rgb-preview.html")
SETTINGS = Path.home() / "Library/Application Support/Mocap Glove/iphone-coil-check.json"
IDLE_SECONDS = 5
PREVIEW_FRESH_SECONDS = 1.5
OVERLAY_MAX_LAG = 0.35
HOLD_SECONDS = 2.5
MIN_HOLD_FRAMES = 5
MAX_TEACH_HOLDS = 12
TAG_SIZE_MM = 8
PREMO_PACKAGE_HEIGHT_MM = 3.0  # 3DC11LP-0720J nominal height
TDK_PACKAGE_HEIGHT_MM = 3.6  # B82453C0270A000 envelope height
MAX_PAIRING_WINDOW = 0.25
SHUTTER_MAX_AGE = 2.0
POSE_PHONE_LEASE = 12.0
POSE_PHONE_ERROR_SECONDS = 6.0
POSE_STARTABLE = frozenset(('idle', 'done', 'error'))


def jpeg_data_url(jpeg):
    return "data:image/jpeg;base64," + base64.b64encode(jpeg).decode()


class VideoPreview:
    """Apple Vision and AprilTags on an ordinary RGB camera, without depth."""

    def __init__(self):
        self.lock = threading.Lock()
        self.hand = None
        self.detector = None
        self.timer = None
        self.generation = 0

    def analyze(self, jpeg):
        if not jpeg.startswith(b"\xff\xd8"):
            raise ValueError("The camera frame is unreadable.")
        bgr = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
        if bgr is None or max(bgr.shape[:2]) > 1920:
            raise ValueError("The camera frame is unreadable or too large.")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        with self.lock:
            self.generation += 1
            if self.timer is not None:
                self.timer.cancel()
            try:
                if self.hand is None:
                    hand = AppleHandPose()
                    self.hand = hand.__enter__()
                if self.detector is None:
                    self.detector = detect_markers()
                landmarks = self.hand.detect(rgb)
                visible = visible_markers(rgb, self.detector)
                count = sum(landmarks.get(prefix + "Tip", (0, 0, 0))[2] >= 0.55
                            for prefix in LANDMARK_PREFIX.values())
                return dict(ok=True, preview=jpeg_data_url(overlay(rgb, landmarks, visible)),
                            tags=sorted(visible), fingertips=count)
            finally:
                self.timer = threading.Timer(IDLE_SECONDS, self.close, args=(self.generation,))
                self.timer.daemon = True
                self.timer.start()

    def close(self, generation):
        with self.lock:
            if self.generation == generation:
                if self.hand is not None:
                    self.hand.__exit__(None, None, None)
                self.hand, self.timer = None, None


def default_config():
    # The 8 mm tags are designed to sit centered on the coil housings.
    # Half the package height estimates the depth of its geometric center.
    tags = {}
    for tag in TAG_IDS:
        height = PREMO_PACKAGE_HEIGHT_MM if tag == 0 else TDK_PACKAGE_HEIGHT_MM
        tags[str(tag)] = {"size_mm": TAG_SIZE_MM, "offset_mm": [0, 0, height / 2]}
    return {"tags": tags, "learned": {}, "tdk_scales": {}, "tdk_identity": None}


def finite_number(value, minimum, maximum):
    return (type(value) in (int, float) and math.isfinite(value)
            and minimum <= value <= maximum)


def glove_landmarks(candidates, side):
    matches = [candidate.landmarks for candidate in candidates if candidate.chirality == side]
    return matches[0] if len(matches) == 1 else {}


def camera_options(data, require_hand=False):
    hand = data.get("hand")
    if hand not in ("left", "right") and (require_hand or hand is not None):
        raise ValueError("Choose which hand is wearing the glove.")
    return hand, data.get("tags") is True


@dataclass
class CameraSample:
    frame: DepthFrame
    candidates: list[HandCandidate] | None = None
    raw_preview: str | None = None


def window_midpoint(window):
    return sum(window) / 2


def pairing_rank(camera_window, glove_window):
    span = max(camera_window[1], glove_window[1]) - min(camera_window[0], glove_window[0])
    middle_gap = abs(window_midpoint(camera_window) - window_midpoint(glove_window))
    return span, middle_gap


def match_camera_sample(samples, glove_window):
    closest = None
    for sample in samples:
        window = sample.frame.capture_window
        if window is None:
            continue
        rank = pairing_rank(window, glove_window)
        if closest is None or rank < closest[0]:
            closest = rank, sample
    if closest is None or closest[0][0] > MAX_PAIRING_WINDOW:
        return None, None
    return closest[1], 1000 * closest[0][0]


@dataclass(frozen=True)
class SnapshotGlove:
    state: str
    message: str
    skew_ms: float | None = None
    readings: dict[int, TdkReading] = field(default_factory=dict)
    metric: dict[int, float] = field(default_factory=dict)
    identity: dict | None = None


def paired_glove(capture: TimedTdkCapture, identity, config, skew_ms):
    readings = capture.readings
    if not any(reading.native_range is not None or reading.range_mm is not None for reading in readings.values()):
        return SnapshotGlove("unavailable", "The hub captured, but no receiver returned a usable position.")
    scales = config["tdk_scales"] if identity == config["tdk_identity"] else {}
    metric = {}
    for port, reading in readings.items():
        if reading.range_mm is not None:
            metric[port] = reading.range_mm
        elif reading.native_range is not None:
            scale = median(scales.get(str(port), []))
            if finite_number(scale, 0, float("inf")) and scale > 0:
                distance = scale * reading.native_range
                if math.isfinite(distance):
                    metric[port] = distance
    count = len(metric)
    message = "Inductor and camera readings paired."
    if count < len(FINGERS):
        message += f" {count} of 5 receivers have distances in mm. Relative readings need a scale."
    return SnapshotGlove("captured", message, skew_ms, readings, metric, identity)


class CameraSnapshot:
    def __init__(self, sample: CameraSample, side: str, tags_enabled: bool, mounts, glove=None):
        self.id = uuid4().hex
        self.frame = sample.frame
        self.height, self.width = self.frame.rgb.shape[:2]
        self.side = side
        self.tags_enabled = tags_enabled
        self.glove = glove or SnapshotGlove("off", "Camera-only capture.")
        landmarks = glove_landmarks(sample.candidates or [], side)
        self.tracked = bool(landmarks)
        self.tips = {port: depth_point(self.frame, landmarks.get(prefix + "Tip"))
                     for port, prefix in LANDMARK_PREFIX.items()}
        visible = visible_markers(self.frame.rgb, detect_markers()) if tags_enabled else {}
        self.tags = observe(self.frame, {}, mounts, visible) if visible else None
        self.preview = jpeg_data_url(overlay(self.frame.rgb, landmarks, visible))
        self.marks = {}

    def mark(self, port, x, y):
        point = depth_point(self.frame, (x * (self.width - 1), y * (self.height - 1), 1))
        if point is None:
            raise ValueError("No clear depth there. Click near the middle of the coil housing.")
        self.marks[port] = ({"x": x, "y": y}, point)

    def result(self):
        transmitter, source = self.marks.get(0, (None, None))
        fingers = []
        for port, name in FINGERS.items():
            mark, point = self.marks.get(port, (None, self.tips[port]))
            optical_mm = separation(source, point)
            tdk_mm = self.glove.metric.get(port)
            reading = self.glove.readings.get(port)
            fingers.append(dict(port=port, name=name, mark=mark,
                                camera_mm=float(np.linalg.norm(point)) if point is not None else None,
                                transmitter_mm=optical_mm, tdk_mm=tdk_mm,
                                tdk_difference_mm=(tdk_mm - optical_mm
                                                   if tdk_mm is not None and optical_mm is not None else None),
                                tdk_native=reading.native_range if reading is not None else None,
                                tag_mm=self.tags.tag_distance(port) if self.tags is not None else None))
        return dict(id=self.id, preview=self.preview, width=self.width, height=self.height,
                    hand=self.side, tracked=self.tracked, transmitter=transmitter,
                    fingers=fingers, tags_enabled=self.tags_enabled,
                    glove=dict(state=self.glove.state, message=self.glove.message, skew_ms=self.glove.skew_ms))

    def reference_scales(self):
        if self.glove.state != "captured" or self.glove.identity is None or 0 not in self.marks:
            return {}
        _, source = self.marks[0]
        scales = {}
        for port, reading in self.glove.readings.items():
            native = reading.native_range
            if port in self.glove.metric or port not in self.marks or native is None or native <= 0:
                continue
            _, point = self.marks[port]
            scale = separation(source, point) / native
            if math.isfinite(scale) and scale > 0:
                scales[port] = scale
        return scales


def validate_mounts(values):
    if not isinstance(values, dict):
        raise ValueError("Enter the measured coil offsets.")
    result = default_config()["tags"]
    for tag, blank in result.items():
        entry = values.get(tag, blank)
        if not isinstance(entry, dict):
            raise ValueError(f"Check the numbers for tag {tag}.")
        offset = entry.get("offset_mm")
        if offset is None:
            continue
        if not isinstance(offset, list) or len(offset) != 3 or not all(finite_number(n, -200, 200) for n in offset):
            raise ValueError(f"Tag {tag} needs all three coil offsets in mm.")
        blank["offset_mm"] = offset
    return result


def apply_mounts(config, mounts):
    changed = {tag for tag, mount in mounts.items() if mount != config["tags"].get(tag)}
    config["tags"] = mounts
    config["learned"] = {port: holds for port, holds in config["learned"].items() if port not in changed}
    config["tdk_scales"] = {port: scales for port, scales in config["tdk_scales"].items()
                            if port not in changed and "0" not in changed}


def median(values):
    return float(np.median(values)) if len(values) else None


def stable_points(values, tolerance_mm, minimum=MIN_HOLD_FRAMES):
    if len(values) < minimum:
        return None
    center = np.median(values, axis=0)
    errors = np.linalg.norm(np.asarray(values) - center, axis=1)
    if np.quantile(errors, 0.8) > tolerance_mm:
        return None
    return center


def tag_hold(port, frames):
    relative = [obs.tags[port] - obs.tags[0] for obs in frames if 0 in obs.tags and port in obs.tags]
    if stable_points(relative, 4) is None:
        return None
    return median([np.linalg.norm(point) for point in relative])


def vision_offset(config, port):
    entries = config["learned"].get(str(port), [])
    return stable_points(entries, 8, minimum=2)


def ratio_for(pairs):
    if len(pairs) < 3:
        return None
    relative = [(tag_mm, point.native_range) for tag_mm, point in pairs
                if point.range_mm is None and point.native_range is not None and point.native_range > 0]
    native = [value for _, value in relative]
    tag_range = median([tag_mm for tag_mm, _ in relative])
    if tag_range is None or tag_range <= 0 or len(native) < 3:
        return None
    center = median(native)
    spread = np.quantile(native, 0.8) - np.quantile(native, 0.2)
    if spread / center > 0.08:
        return None
    return tag_range / center


def paired_tag_tdk(port, samples, ranges):
    """Match each hub cycle to nearby optical frames during the same stationary hold."""
    observations = [obs for _, obs in samples]
    if tag_hold(port, observations) is None:
        return []
    paired = []
    for start, end, cycle in ranges:
        if port not in cycle:
            continue
        before = [item for item in samples if item[0] <= start]
        after = [item for item in samples if item[0] >= end]
        if not before or not after or start - before[-1][0] > 0.55 or after[0][0] - end > 0.55:
            continue
        nearby = [obs for ts, obs in samples if before[-1][0] <= ts <= after[0][0]]
        distances = [d for obs in nearby if (d := obs.tag_distance(port)) is not None]
        if len(distances) < 2 or max(distances) - min(distances) > 6:
            continue
        paired.append((median(distances), cycle[port]))
    return paired


@dataclass(frozen=True)
class PosePhoneArm:
    hand: str
    labels: tuple[str, ...]
    started_at: float
    expires_at: float
    profile_id: str | None = None


class Session:
    def __init__(self, settings, benchmark=None):
        self.settings = settings
        self.benchmark = benchmark
        self.config = default_config()
        if settings.is_file():
            self.config.update(json.loads(settings.read_text()))
            apply_mounts(self.config, validate_mounts(self.config["tags"]))
        self.lock = threading.RLock()
        self.frame_ready = threading.Condition(self.lock)
        self.operation = threading.Lock()
        self.pose_accuracy = PoseAccuracySession(settings.with_name("pose-recordings"), self.operation,
                                                 self.pose_camera_is_live)
        self.pose_profiles = settings.with_name('pose-hardware-profiles')
        self.pose_depth_preview = PoseDepthPreview(self.pose_profiles)
        self.pose_setup_drafts = {}
        self.live_glove = LiveGlove(self.operation)
        self.live_optics = LiveOptics(settings.with_name("coil-visual-references.npz"), glove_landmarks)
        self.guide = GuidedCoilSetup(self.live_optics.model)
        self.worker = None
        self.last_request = 0
        self.pose_preview_until = 0.
        self.pose_usb_checked = float('-inf')
        self.pose_usb_status = None
        self.pose_phone_arm = None
        self.pose_phone_revision = 0
        self.pose_phone_starting = False
        self.pose_phone_feedback = None
        self.revision = 0
        self.phase = "connecting"
        self.message = "Looking for the iPhone TrueDepth stream."
        self.latest = None
        self.camera_sample = None
        self.last_analyzed_sample = None
        self.analysis_target = None
        self.sync_samples = None
        self.last_shutter = None
        self.shutter_expires = 0
        self.frozen = None
        self.glove_hand = None
        self.show_tags = False
        self.samples = collections.deque(maxlen=280)
        self.tdk_status = {"state": "off", "message": "Glove readings are optional for each hold."}

    def save_config(self, saved):
        with self.lock:
            self.settings.parent.mkdir(parents=True, exist_ok=True)
            temp = self.settings.with_suffix(".tmp")
            temp.write_text(json.dumps(saved, indent=2, allow_nan=False) + "\n")
            temp.replace(self.settings)
            self.config = saved

    def settings_for_page(self):
        with self.lock:
            return {"tags": copy.deepcopy(self.config["tags"])}

    def configure(self, values):
        mounts = validate_mounts(values)
        with self.hold_access(), self.lock:
            if mounts != self.config["tags"]:
                saved = copy.deepcopy(self.config)
                apply_mounts(saved, mounts)
                self.save_config(saved)
                self.revision += 1
                self.samples.clear()
                self.latest = None
                self.phase, self.message = "waiting", "Coil offsets saved. Waiting for the next frame."
        return {"ok": True, "config": self.settings_for_page(), "message": "Coil offsets saved."}

    def hold_access(self):
        return _HoldLock(self.operation)

    def active(self):
        with self.lock:
            now = time.monotonic()
            return (now - self.last_request < IDLE_SECONDS or self.pose_accuracy.capturing
                    or self.pose_phone_arm is not None and now < self.pose_phone_arm.expires_at)

    def pose_camera_is_live(self):
        with self.lock:
            return (self.phase == 'live' and self.camera_sample is not None
                    and time.monotonic() - self.camera_sample.frame.received_at < PREVIEW_FRESH_SECONDS)

    def pose_state(self, data):
        run, report = self.pose_accuracy.status()
        now = time.monotonic()
        with self.lock:
            self.pose_preview_until = now + 1.5
            phone_revision = self.pose_phone_revision
            if 'phone_control' in data:
                self.pose_phone_revision += 1
                phone_revision = self.pose_phone_revision
                if data['phone_control'] is None:
                    self.pose_phone_arm = None
        if run['state'] == 'processing':
            camera = dict(state='paused', message='Recording saved · analyzing offline.', preview=None)
        else:
            camera_state = self.requested({'shutter': data.get('shutter') is True})
            camera = {key: camera_state[key] for key in ('state', 'message', 'preview', 'shutter_origin',
                                                         'shutter_sequence', 'shutter_recent')}
        with self.lock:
            sample = self.camera_sample if camera['state'] == 'live' else None
            if sample is not None:
                camera['preview'] = sample.raw_preview
            if 'preview_profile' in data:
                profile_id = data['preview_profile']
                if profile_id is not None and run['state'] in POSE_CAPTURING:
                    profile_id = run['profile_id']
                camera['depth_hint'] = self.pose_depth_preview.update(
                    profile_id, sample.frame if sample is not None else None, time.monotonic())
            glove = self.pose_usb_status if now - self.pose_usb_checked < 1.5 else None
        if glove is None:
            glove = glove_usb_status()
            with self.lock:
                self.pose_usb_checked, self.pose_usb_status = now, glove
        phone_control = self.update_pose_phone_control(data, run, camera, glove, revision=phone_revision)
        response = dict(camera=camera, glove=glove, run=run, phone_control=phone_control,
                        runs=recordings(self.pose_accuracy.root), profiles=available_profiles(self.pose_profiles))
        if report is not None and data.get('report_run') != run['run_id']:
            response['report'] = report
        return response

    def capture_pose_setup(self, data):
        hand, _ = camera_options(data, require_hand=True)
        ports = receiver_ports(data.get('ports'))
        with self.hold_access(), self.frame_ready:
            run, _ = self.pose_accuracy.status()
            if run['state'] not in POSE_STARTABLE:
                raise ValueError('Finish the current recording before setting up a different glove.')
            if not self.pose_camera_is_live():
                raise ValueError('Start Glove Depth and wait for a fresh view of the open glove.')
            sample = self.camera_sample
            frame = sample.frame
            if not frame.color_jpeg or frame.rgb is None or min(frame.rgb.shape[:2]) < 2:
                raise ValueError('Wait for a fresh color and depth frame from the iPhone.')
            self.pose_phone_arm = None
            self.pose_phone_revision += 1
            if sample.candidates is None and self.worker is not None:
                self.analysis_target = sample
                self.frame_ready.notify_all()
                try:
                    self.frame_ready.wait_for(lambda: sample.candidates is not None, timeout=1.5)
                finally:
                    self.analysis_target = None
            ident = uuid4().hex
            self.pose_setup_drafts[ident] = (hand, ports, frame.color_jpeg)
            if len(self.pose_setup_drafts) > 4:
                self.pose_setup_drafts.pop(next(iter(self.pose_setup_drafts)))
        height, width = frame.rgb.shape[:2]
        suggestions = setup_suggestions(frame, hand, candidates=sample.candidates or [])
        suggestions = {str(port): suggestions[str(port)] for port in ports if str(port) in suggestions}
        return dict(ok=True, setup=dict(id=ident, width=width, height=height, ports=list(ports), suggestions=suggestions,
                                        preview=jpeg_data_url(frame.color_jpeg)))

    def save_pose_setup(self, data):
        ident = data.get('id')
        if not isinstance(ident, str):
            raise ValueError('Capture an open-glove photo before marking its parts.')
        with self.lock:
            draft = self.pose_setup_drafts.get(ident)
            if draft is None:
                profile = load_profile(self.pose_profiles, ident)
                if profile is not None:
                    return dict(ok=True, profile=profile.summary)
                raise ValueError('That setup photo is no longer available. Capture it again.')
            hand, ports, jpeg = draft
            profile = save_profile(self.pose_profiles, ident, hand, data.get('name', ''), data.get('points'), jpeg,
                                   ports=ports)
            self.pose_setup_drafts.pop(ident)
        return dict(ok=True, profile=profile.summary)

    def _pose_hardware_profile(self, ident, hand):
        if ident is None:
            return None
        profile = load_profile(self.pose_profiles, ident)
        if profile is None or profile.data['hand'] != hand:
            raise ValueError('Choose a saved hardware setup for the selected glove hand.')
        return profile

    def update_pose_phone_control(self, data, run, camera, glove, *, revision=None):
        """Arm a short lease with the active pose page's current options."""
        requested = data.get('phone_control')
        options = None
        error = None
        if requested is not None:
            try:
                if not isinstance(requested, dict):
                    raise ValueError('Choose the glove hand on the pose page.')
                hand, _ = camera_options(requested, require_hand=True)
                profile_id = requested.get('profile_id')
                self._pose_hardware_profile(profile_id, hand)
                options = hand, pose_names(requested.get('poses')), profile_id
            except ValueError as problem:
                error = str(problem)

        with self.lock:
            now = time.monotonic()
            if self.pose_phone_starting:
                return dict(state='starting', message='iPhone press received. Starting recording.')
            if revision is not None and revision != self.pose_phone_revision:
                return dict(state='off', message='')
            if run['state'] not in POSE_STARTABLE:
                self.pose_phone_arm = None
                return dict(state='off', message='')
            if 'phone_control' not in data:
                return dict(state='off', message='')
            if options is None:
                self.pose_phone_arm = None
                if error is not None:
                    return dict(state='error', message=error)
                return dict(state='off', message='')
            if camera.get('state') != 'live':
                self.pose_phone_arm = None
                return dict(state='waiting', message='Start Glove Depth and wait for the iPhone preview.')
            if not camera.get('shutter_origin'):
                self.pose_phone_arm = None
                return dict(state='waiting', message='Update Glove Depth on the iPhone to enable its capture controls.')
            if glove.get('state') != 'connected':
                self.pose_phone_arm = None
                return dict(state='waiting', message='Connect one glove hub to use the iPhone controls.')
            if self.operation.locked():
                self.pose_phone_arm = None
                return dict(state='waiting', message='Finish the current glove measurement first.')

            hand, labels, profile_id = options
            previous = self.pose_phone_arm
            same_arm = (previous is not None and now < previous.expires_at
                        and options == (previous.hand, previous.labels, previous.profile_id))
            armed_at = previous.started_at if same_arm else now
            self.pose_phone_arm = PosePhoneArm(hand, labels, armed_at, now + POSE_PHONE_LEASE, profile_id)
            feedback = self.pose_phone_feedback
            if feedback is not None and now < feedback[0]:
                return dict(state='error', message=feedback[1])
            return dict(state='armed', message='iPhone ready. Press Volume or tap Capture on Mac.')

    def claim_pose_phone_press(self, frame):
        """Reserve a new press before any preview page can consume it."""
        arm = self.pose_phone_arm
        event = frame.shutter
        now = time.monotonic()
        if (arm is None or self.pose_phone_starting or now >= arm.expires_at
                or now >= self.shutter_expires or event is None or event.age_ms is None
                or frame.received_at - event.age_ms / 1000 < arm.started_at):
            return None
        self.shutter_expires = 0
        self.pose_phone_arm = None
        self.pose_phone_starting = True
        return arm

    def start_phone_pose(self, arm):
        try:
            self._start_pose_accuracy(arm.hand, arm.labels, arm.profile_id)
        except (ValueError, RuntimeError) as error:
            with self.lock:
                self.pose_phone_feedback = (time.monotonic() + POSE_PHONE_ERROR_SECONDS, str(error))
        else:
            with self.lock:
                self.pose_phone_feedback = None
        finally:
            with self.lock:
                self.pose_phone_starting = False

    def review_pose_recording(self, data, *, include_frame=False):
        run_id = data.get('run_id')
        folder, metadata = saved_recording(self.pose_accuracy.root, run_id)
        if folder is None:
            raise ValueError('That saved recording is unavailable.')
        if not include_frame:
            return dict(ok=True, run_id=run_id, report=review_report(folder))
        index = data.get('frame')
        if type(index) is not int or not 0 <= index < metadata['frame_count']:
            raise ValueError('That frame is unavailable in the saved recording.')
        jpeg, overlays = frame_review(folder, index)
        return dict(ok=True, run_id=run_id, frame=index, image=jpeg_data_url(jpeg), **overlays)

    def start_pose_accuracy(self, data):
        hand, _ = camera_options(data, require_hand=True)
        self._start_pose_accuracy(hand, pose_names(data.get('poses')), data.get('profile_id'))
        return {'ok': True}

    def _start_pose_accuracy(self, hand, labels, profile_id=None):
        if not self.pose_camera_is_live():
            raise ValueError('Start Glove Depth and wait for the iPhone preview.')
        profile = self._pose_hardware_profile(profile_id, hand)
        with self.lock:
            self.pose_phone_arm = None
            self.pose_phone_revision += 1
            config = self.config
        if profile is None:
            self.pose_accuracy.start(hand, labels, config)
        else:
            self.pose_accuracy.start(hand, labels, config, hardware_profile=profile)

    def set_state(self, phase, message):
        with self.lock:
            self.phase = phase
            self.message = message
            if phase == "unavailable":
                self.pose_phone_arm = None
                self.pose_phone_revision += 1
                self.latest = None
                self.camera_sample = None
                self.last_analyzed_sample = None
                self.samples.clear()

    def set_tdk(self, state, message):
        with self.lock:
            self.tdk_status = {"state": state, "message": message}

    def requested(self, data=None):
        with self.lock:
            if data is not None and ("hand" in data or "tags" in data):
                hand, tags = camera_options({"hand": data.get("hand", self.glove_hand),
                                             "tags": data.get("tags", self.show_tags)})
                if (hand, tags) != (self.glove_hand, self.show_tags):
                    self.glove_hand, self.show_tags = hand, tags
                    self.revision += 1
                    self.latest = None
                    self.samples.clear()
            now = time.monotonic()
            self.last_request = now
            if self.worker is None:
                self.phase = "connecting"
                self.message = "Looking for the iPhone TrueDepth stream."
                self.worker = threading.Thread(target=self.run, daemon=True)
                self.worker.start()
            raw = self.camera_sample
            raw_at = raw.frame.received_at if raw is not None else None
            if (self.latest is not None and now - self.latest[0] < PREVIEW_FRESH_SECONDS
                    and (raw_at is None or raw_at - self.latest[0] < OVERLAY_MAX_LAG)):
                _, observation, visible, preview, tracked = self.latest
            else:
                observation, visible, preview, tracked = None, {}, None, False
            if preview is None and raw_at is not None and now - raw_at < PREVIEW_FRESH_SECONDS:
                preview = raw.raw_preview
            state, message = self.phase, self.message
            if state == "live" and preview is None:
                state, message = "waiting", "Waiting for a fresh iPhone frame."
            shutter = None
            if state == "live" and self.camera_sample is not None and self.camera_sample.frame.shutter is not None:
                shutter = self.last_shutter
            shutter_recent = (shutter is not None and data is not None
                              and data.get("shutter") is True and now < self.shutter_expires)
            if shutter_recent:
                self.shutter_expires = 0
            fingers = []
            for port, name in FINGERS.items():
                tag_mm = observation.tag_distance(port) if observation else None
                vision_mm = (observation.vision_distance(port, vision_offset(self.config, port))
                             if observation else None)
                error = vision_mm - tag_mm if vision_mm is not None and tag_mm is not None else None
                fingers.append({"port": port, "name": name, "vision_mm": vision_mm,
                                "tag_mm": tag_mm, "difference_mm": error,
                                "tag_visible": port in visible,
                                "landmark_depth": observation is not None and port in observation.hands,
                                "learned_samples": len(self.config["learned"].get(str(port), []))})
            return dict(state=state, message=message, preview=preview, fingers=fingers,
                        glove_hand=self.glove_hand, glove_tracked=tracked,
                        shutter_origin=shutter.origin if shutter is not None else None,
                        shutter_sequence=shutter.sequence if shutter is not None else None,
                        shutter_recent=shutter_recent,
                        transmitter_visible=0 in visible,
                        transmitter_measured=observation is not None and 0 in observation.tags,
                        config=self.settings_for_page(), tdk=self.tdk_status)

    def record_shutter(self, frame):
        event = frame.shutter
        if event is None:
            return False
        previous = self.last_shutter
        if previous is not None and previous.origin == event.origin and previous.sequence >= event.sequence:
            return False
        self.last_shutter = event
        self.shutter_expires = 0
        if event.sequence > 0 and event.age_ms is not None:
            self.shutter_expires = frame.received_at + SHUTTER_MAX_AGE - event.age_ms / 1000
            return True
        return False

    def live_frame(self, data):
        hand, _ = camera_options(data)
        clip = self.live_optics.clip
        if clip.active or self.guide.status()["state"] not in GUIDE_COLLECTING and data.get("teaching") is not True:
            self.live_optics.watch(hand)
        state = self.requested({"hand": hand, "tags": False, "shutter": data.get("shutter") is True})
        live = state["state"] == "live"
        glove_state = self.live_glove.heartbeat() if live else self.live_glove.state()
        magnetic = self.live_glove.recent() if live else ()
        with self.lock:
            current = self.camera_sample
            analyzed = self.last_analyzed_sample
            config = self.config
        if live and current is not None and hand == self.guide.hand:
            teaching_sample = current
            if (current.candidates is None and analyzed is not None
                    and 0 <= current.frame.received_at - analyzed.frame.received_at <= 0.2):
                teaching_sample = analyzed
            landmarks = glove_landmarks(teaching_sample.candidates or [], hand)
            if self.guide.advance(teaching_sample.frame, landmarks):
                self.live_optics.invalidate()
        optical, error = self.live_optics.reading() if live else (None, None)
        self.guide.observe_wide_view(optical)
        guide = self.guide.status(live)
        preview = state["preview"]
        teaching = guide["state"] in GUIDE_COLLECTING or (
            data.get("teaching") is True and guide["state"] != "widening"
        )
        if teaching and live and current is not None and current.raw_preview is not None:
            preview = current.raw_preview
        elif optical is not None and optical.preview is not None:
            preview = optical.preview

        magnetic_sample = magnetic[-1] if magnetic else None
        pairing_ms = None
        matches = optical.matches if optical is not None else {}
        source = matches.get(0)
        source_point = source.point_mm if source is not None else None
        if source_point is not None and optical.window is not None and magnetic:
            candidate = min(magnetic, key=lambda item: pairing_rank(optical.window, item.capture.window))
            span, _ = pairing_rank(optical.window, candidate.capture.window)
            if span <= MAX_PAIRING_WINDOW:
                magnetic_sample = candidate
                pairing_ms = span * 1000
        glove = (paired_glove(magnetic_sample.capture, magnetic_sample.identity, config, pairing_ms)
                 if magnetic_sample is not None else None)
        rows = []
        for port, name in FINGERS.items():
            found = matches.get(port)
            point = found.point_mm if found is not None else None
            camera_mm = separation(source_point, point)
            tdk_mm = glove.metric.get(port) if glove is not None else None
            reading = glove.readings.get(port) if glove is not None else None
            difference = tdk_mm - camera_mm if pairing_ms is not None and tdk_mm is not None and camera_mm is not None else None
            rows.append(dict(port=port, name=name, visible=point is not None, board_seen=found is not None,
                             camera_mm=camera_mm, tdk_mm=tdk_mm, difference_mm=difference,
                             confidence=found.confidence if found is not None else None,
                             tdk_native=reading.native_range if reading is not None else None))
        if not any(row["difference_mm"] is not None for row in rows):
            pairing_ms = None
        counts = self.live_optics.model.counts()
        mode = clip.mode(hand)
        clip_status = clip.status(hand, live)
        if clip_status.get("can_anchor_premo") and not teaching and optical is not None and optical.preview is not None:
            clip_status["anchor_frame"] = optical.received_at
        return dict(state=state["state"], message=error or state["message"], preview=preview,
                    hand=hand, shutter_origin=state["shutter_origin"], shutter_sequence=state["shutter_sequence"],
                    shutter_recent=state["shutter_recent"], counts=counts, guide=guide, clip=clip_status,
                    hybrid_ready=mode != "none",
                    tracking_mode="references" if mode == "none" and any(counts.values()) else mode,
                    target_seen=source is not None, target_visible=source_point is not None,
                    glove=glove_state, fingers=rows, pairing_ms=pairing_ms)

    def change_live_clip(self, data):
        clip = self.live_optics.clip
        action = data.get("action")
        if action == "cancel":
            status = clip.cancel()
        elif action == "anchor":
            hand, _ = camera_options(data, require_hand=True)
            x, y, stamp = data.get("x"), data.get("y"), data.get("frame")
            if not (finite_number(x, 0, 1) and finite_number(y, 0, 1)
                    and finite_number(stamp, 0, time.monotonic() + 1)):
                raise ValueError("Click PREMO on the current camera preview.")
            return {"ok": True, "clip": clip.anchor(hand, stamp, x, y)}
        elif action == "start":
            hand, _ = camera_options(data, require_hand=True)
            with self.lock:
                sample = self.camera_sample
                if (self.phase != "live" or sample is None
                        or time.monotonic() - sample.frame.received_at >= PREVIEW_FRESH_SECONDS):
                    raise ValueError("Start the iPhone preview and wait for a fresh frame.")
            self.live_glove.stop()
            self.guide.cancel()
            self.live_optics.watch(hand)
            status = clip.start(hand)
        else:
            raise ValueError("Choose Start or Cancel glove scan.")
        self.live_optics.invalidate()
        return {"ok": True, "clip": status}

    def change_live_guide(self, data):
        action = data.get("action")
        if action == "cancel":
            return {"ok": True, "guide": self.guide.cancel()}
        if action != "start":
            raise ValueError("Choose Start or Cancel guided setup.")
        if self.live_optics.clip.active:
            raise ValueError("Finish or cancel the glove scan first.")
        with self.lock:
            hand = data.get("hand", self.glove_hand)
        if hand not in ("left", "right"):
            raise ValueError("Choose which hand is wearing the glove.")
        self.live_glove.stop()
        return {"ok": True, "guide": self.guide.start(hand)}

    def teach_live(self, data):
        if self.live_optics.clip.active or self.guide.status()["state"] in GUIDE_ACTIVE:
            raise ValueError("Finish or cancel setup to capture an individual view.")
        port = data.get("port")
        if type(port) is not int or port not in TAG_IDS:
            raise ValueError("Choose the PREMO or a fingertip coil to photograph.")
        with self.lock:
            sample = self.camera_sample
            if (self.phase != "live" or sample is None
                    or time.monotonic() - sample.frame.received_at >= PREVIEW_FRESH_SECONDS):
                raise ValueError("Start the iPhone stream and wait for the live preview.")
        counts = self.live_optics.model.teach(port, sample.frame)
        self.live_optics.invalidate()
        name = "PREMO" if port == 0 else FINGERS[port]
        return {"ok": True, "counts": counts, "message": f"Reference saved for {name}."}

    def set_live_glove(self, data):
        enabled = data.get("enabled")
        if type(enabled) is not bool:
            raise ValueError("Choose Start or Stop live inductor readings.")
        if not enabled:
            return {"ok": True, "glove": self.live_glove.stop()}
        if self.live_optics.clip.active or self.guide.status()["state"] in GUIDE_ACTIVE:
            raise ValueError("Finish setup before starting live inductor readings.")
        counts = self.live_optics.model.counts()
        with self.lock:
            sample = self.camera_sample
            hand = self.glove_hand
            if (self.phase != "live" or sample is None
                    or time.monotonic() - sample.frame.received_at >= PREVIEW_FRESH_SECONDS):
                raise ValueError("Wait for the live iPhone preview before starting.")
        if self.live_optics.clip.mode(hand) == "none" and (
                not counts["0"] or not any(counts[str(port)] for port in FINGERS)):
            raise ValueError("Scan the glove or photograph PREMO and a receiver before starting.")
        return {"ok": True, "glove": self.live_glove.start()}

    def snapshot(self, data):
        started = time.monotonic()
        hand, tags = camera_options(data, require_hand=True)
        with self.hold_access():
            with self.frame_ready:
                if not self.active() or self.worker is None:
                    raise ValueError("Start the iPhone stream and wait for the live preview.")
                ready = self.frame_ready.wait_for(
                    lambda: self.camera_sample is not None and self.camera_sample.frame.received_at >= started,
                    timeout=2,
                )
                if not ready:
                    raise ValueError("No fresh colour and depth frame arrived. Keep Glove Depth streaming and try again.")
                sample = self.camera_sample
                mounts = self.config["tags"]
            glove = None
            if data.get("tdk") is True:
                sample, glove = self.capture_snapshot_glove(sample)
            with self.frame_ready:
                if sample.candidates is None:
                    self.analysis_target = sample
                    self.frame_ready.notify_all()
                    try:
                        self.frame_ready.wait_for(lambda: sample.candidates is not None, timeout=OVERLAY_MAX_LAG)
                    finally:
                        self.analysis_target = None
            self.frozen = CameraSnapshot(sample, hand, tags, mounts, glove)
            return {"ok": True, "snapshot": self.frozen.result()}

    def capture_snapshot_glove(self, fallback):
        self.set_tdk("connecting", "Getting the glove ready. Keep the pose still.")
        try:
            with GloveCapture() as glove:
                with self.frame_ready:
                    self.sync_samples = collections.deque(maxlen=8)
                    if self.camera_sample is not None:
                        self.sync_samples.append(self.camera_sample)
                self.set_tdk("capturing", "Reading camera and inductors. Hold still.")
                capture = glove.capture_timed()
                identity = glove.identity
                target = window_midpoint(capture.window)
                with self.frame_ready:
                    self.frame_ready.wait_for(
                        lambda: self.sync_samples
                        and (window := self.sync_samples[-1].frame.capture_window) is not None
                        and window_midpoint(window) >= target,
                        timeout=0.6,
                    )
                    camera, span_ms = match_camera_sample(self.sync_samples, capture.window)
        except (RuntimeError, OSError, ValueError) as error:
            return fallback, SnapshotGlove("unavailable", str(error))
        finally:
            with self.frame_ready:
                self.sync_samples = None
            self.set_tdk("off", "The capture is finished.")
        if camera is None:
            message = "The camera and inductor readings were too far apart. Hold the pose and try again."
            return fallback, SnapshotGlove("unpaired", message)
        return camera, paired_glove(capture, identity, self.config, span_ms)

    def mark_snapshot(self, data):
        port = data.get("port")
        x, y = data.get("x"), data.get("y")
        if type(port) is not int or port not in TAG_IDS or not all(finite_number(v, 0, 1) for v in (x, y)):
            raise ValueError("Click on a coil in the frozen picture.")
        with self.hold_access():
            if self.frozen is None or self.frozen.id != data.get("id"):
                raise ValueError("This picture is out of date. Take another capture to mark it.")
            self.frozen.mark(port, x, y)
            return {"ok": True, "snapshot": self.frozen.result()}

    def scale_snapshot(self, data):
        with self.hold_access():
            if self.frozen is None or self.frozen.id != data.get("id"):
                raise ValueError("Take another paired capture to set the inductor scale.")
            scales = self.frozen.reference_scales()
            if not scales:
                raise ValueError("Mark PREMO and an unscaled receiver with a usable inductor reading in this photo.")
            saved = copy.deepcopy(self.config)
            identity = self.frozen.glove.identity
            if identity != saved["tdk_identity"]:
                saved["tdk_identity"], saved["tdk_scales"] = identity, {}
            saved["tdk_scales"].update({str(port): [scale] for port, scale in scales.items()})
            self.save_config(saved)
            return {"ok": True, "ports": sorted(scales),
                    "message": "Scale saved. Capture a different pose to compare the distances."}

    def run(self):
        try:
            detector = detect_markers()
            with ExitStack() as resources:
                hand = None

                def detect_hand(frame):
                    nonlocal hand
                    if hand is None:
                        hand = resources.enter_context(AppleHandPose())
                    return hand.detect_hands(frame.rgb, jpeg=frame.color_jpeg)

                self.set_state("waiting", "Waiting for iPhone colour and depth.")
                while self.active():
                    try:
                        with NativeIPhoneDepth() as phone:
                            self.read_frames(phone, detect_hand, detector)
                    except (IPhoneDepthError, RuntimeError, OSError, ValueError, cv2.error) as error:
                        self.set_state("unavailable", str(error))
                        if self.benchmark is not None:
                            self.benchmark.finish_if_elapsed(time.monotonic())
                        if self.active():
                            time.sleep(0.8)
        except (RuntimeError, cv2.error) as error:
            self.set_state("unavailable", str(error))
        finally:
            if self.benchmark is not None:
                self.benchmark.finish()
            with self.lock:
                self.latest = None
                self.camera_sample = None
                self.last_analyzed_sample = None
                self.samples.clear()
                self.worker = None

    def read_frames(self, phone, detect_hand, detector):
        stop = threading.Event()
        with ThreadPoolExecutor(max_workers=1, thread_name_prefix="iphone-preview") as workers:
            reader = workers.submit(self.read_camera, phone, stop)
            try:
                while self.active() and not reader.done():
                    with self.frame_ready:
                        sample = self.frame_ready.wait_for(self.next_analysis_sample, timeout=0.3)
                        if sample is None or reader.done():
                            continue
                        mounts, revision = self.config["tags"], self.revision
                        side, show_tags = self.glove_hand, self.show_tags
                    frame = sample.frame
                    try:
                        candidates = detect_hand(frame)
                    except RuntimeError:
                        # The depth frame still supports manual coil measurements.
                        candidates = []
                    visible = visible_markers(frame.rgb, detector) if show_tags else {}
                    landmarks = glove_landmarks(candidates, side)
                    observation = observe(frame, landmarks, mounts, visible)
                    preview = jpeg_data_url(overlay(frame.rgb, landmarks, visible))
                    with self.frame_ready:
                        sample.candidates = candidates
                        self.frame_ready.notify_all()
                        if (self.last_analyzed_sample is None
                                or frame.received_at > self.last_analyzed_sample.frame.received_at):
                            self.last_analyzed_sample = sample
                        if revision == self.revision and (self.latest is None or frame.received_at > self.latest[0]):
                            self.latest = (frame.received_at, observation, visible, preview, bool(landmarks))
                            self.samples.append((frame.received_at, observation))
                    self.live_optics.offer(frame, candidates)
            finally:
                stop.set()
            reader.result()

    def next_analysis_sample(self):
        if self.analysis_target is None and (
                time.monotonic() < self.pose_preview_until or self.pose_accuracy.capturing):
            return None
        for sample in (self.analysis_target, self.camera_sample):
            if sample is not None and sample.candidates is None:
                return sample
        return None

    def read_camera(self, phone, stop):
        # Keep the shutter and preview independent of the speed of Apple Vision.
        timeout = 5
        while self.active() and not stop.is_set():
            frame = phone.next_frame(timeout=timeout)
            timeout = 2.5
            if stop.is_set():
                break
            if self.benchmark is not None:
                self.benchmark.offer(frame)
            self.pose_accuracy.offer_frame(frame)
            jpeg = frame.color_jpeg if frame.color_jpeg is not None else overlay(frame.rgb, {}, {})
            sample = CameraSample(frame, raw_preview=jpeg_data_url(jpeg))
            with self.frame_ready:
                self.camera_sample = sample
                if self.sync_samples is not None:
                    self.sync_samples.append(sample)
                self.phase, self.message = "live", "iPhone colour and TrueDepth are live."
                new_press = self.record_shutter(frame)
                arm = self.claim_pose_phone_press(frame) if new_press else None
                self.frame_ready.notify_all()
            if arm is not None:
                self.start_phone_pose(arm)
            self.live_optics.offer(frame)

    def hold_frames(self, data):
        use_tdk = data.get("tdk") is True
        if use_tdk and data.get("bench_ready") is not True:
            raise ValueError("Confirm the glove wiring is ready before taking glove readings.")
        self.require_preview()
        intervals, identity = [], None
        if use_tdk:
            try:
                self.set_tdk("connecting", "Checking the glove and all five receiver ports.")
                with GloveCapture() as glove:
                    self.set_tdk("capturing", "Capturing the five receivers. Hold the pose still.")
                    identity = glove.identity
                    start = self.wait_for_sample(time.monotonic())
                    while len(intervals) < 16 and time.monotonic() - start < HOLD_SECONDS:
                        self.require_preview()
                        begin = time.monotonic()
                        readings = glove.capture()
                        intervals.append((begin, time.monotonic(), readings))
                        time.sleep(0.10)
                    remaining = HOLD_SECONDS - (time.monotonic() - start)
                    if remaining > 0:
                        time.sleep(remaining)
                    stop = self.wait_for_sample(time.monotonic())
                self.set_tdk("off", "Glove readings captured for this hold.")
            except (RuntimeError, OSError, ValueError) as error:
                self.set_tdk("unavailable", str(error))
                intervals, identity = [], None
                start, stop = self.optical_hold()
        else:
            self.set_tdk("off", "This hold is using the iPhone only.")
            start, stop = self.optical_hold()
        # Allow the final optical frame already received during the hold to finish decoding.
        time.sleep(0.23)
        with self.lock:
            samples = [(ts, obs) for ts, obs in self.samples if start <= ts <= stop]
        if len(samples) < MIN_HOLD_FRAMES:
            raise ValueError("Too few fresh iPhone frames. Keep the USB depth stream and preview open.")
        frames = [obs for _, obs in samples]
        if sum(0 in obs.tags for obs in frames) < MIN_HOLD_FRAMES:
            raise ValueError("Hold the PREMO tag still and face it toward the iPhone.")
        return samples, frames, intervals, identity

    def require_preview(self):
        with self.lock:
            if (not self.active() or self.phase != "live" or self.latest is None
                    or time.monotonic() - self.latest[0] > 0.9):
                raise ValueError("Start the iPhone preview and wait for a fresh frame.")

    def wait_for_sample(self, after):
        deadline = time.monotonic() + 0.75
        while time.monotonic() < deadline:
            self.require_preview()
            with self.lock:
                if self.latest is not None and self.latest[0] >= after:
                    return self.latest[0]
            time.sleep(0.03)
        raise ValueError("The iPhone stream did not deliver a fresh frame during the hold.")

    def optical_hold(self):
        self.require_preview()
        start = time.monotonic()
        time.sleep(HOLD_SECONDS)
        return start, time.monotonic()

    def learn(self, data):
        with self.hold_access():
            samples, frames, intervals, identity = self.hold_frames(data)
            config = copy.deepcopy(self.config)
            if identity is not None and identity != config["tdk_identity"]:
                config["tdk_identity"], config["tdk_scales"] = identity, {}
            learned, scaled = [], []
            for port in FINGERS:
                reference = tag_hold(port, frames)
                if reference is None:
                    continue
                offsets = [obs.hands[port].offset_to(obs.tags[port]) for obs in frames
                           if 0 in obs.tags and port in obs.tags and port in obs.hands]
                offset = stable_points(offsets, 8)
                if offset is not None and np.linalg.norm(offset) <= 70:
                    old = config["learned"].get(str(port), [])
                    config["learned"][str(port)] = (old + [offset.tolist()])[-MAX_TEACH_HOLDS:]
                    learned.append(f"J{port}")
                scale = ratio_for(paired_tag_tdk(port, samples, intervals))
                if scale is not None:
                    old = config["tdk_scales"].get(str(port), [])
                    config["tdk_scales"][str(port)] = (old + [scale])[-MAX_TEACH_HOLDS:]
                    scaled.append(f"J{port}")
            if not learned and not scaled:
                raise ValueError("No coil had a steady AprilTag and enough matching hand or glove readings. Try a clear open pose.")
            self.save_config(config)
            message = []
            if learned:
                message.append("Vision reference saved for " + ", ".join(learned) + ".")
            if scaled:
                message.append("Glove distance scale reference saved for " + ", ".join(scaled) + ".")
            message.append("Use another held pose for the next check.")
            return dict(ok=True, config=self.settings_for_page(), message=" ".join(message))

    def measure(self, data):
        with self.hold_access():
            samples, frames, intervals, identity = self.hold_frames(data)
            config = self.config
            fingers = []
            for port, name in FINGERS.items():
                offset = vision_offset(config, port)
                tag_mm = tag_hold(port, frames)
                vision_values = [v for obs in frames if (v := obs.vision_distance(port, offset)) is not None]
                vision_mm = None
                if len(vision_values) >= MIN_HOLD_FRAMES and np.ptp(np.quantile(vision_values, [0.1, 0.9])) <= 8:
                    vision_mm = median(vision_values)
                residuals = []
                if tag_mm is not None and vision_mm is not None:
                    for obs in frames:
                        first, second = obs.vision_distance(port, offset), obs.tag_distance(port)
                        if first is not None and second is not None:
                            residuals.append(first - second)
                pairs = paired_tag_tdk(port, samples, intervals)
                scales = config["tdk_scales"].get(str(port), [])
                scale = median(scales) if identity is not None and identity == config["tdk_identity"] else None
                available = []
                for reference, point in pairs:
                    value = point.range_mm
                    if value is None and point.native_range is not None and scale is not None:
                        value = point.native_range * scale
                    if value is not None:
                        available.append((value, value - reference))
                tdk_mm = median([value for value, _ in available]) if len(available) >= 3 else None
                tdk_error = median([error for _, error in available]) if tdk_mm is not None else None
                fingers.append(dict(port=port, name=name, vision_mm=vision_mm, tag_mm=tag_mm,
                                    difference_mm=median(residuals) if len(residuals) >= MIN_HOLD_FRAMES else None,
                                    tdk_mm=tdk_mm, tdk_error_mm=tdk_error,
                                    matched_frames=len(residuals), tdk_cycles=len(available)))
            if not any(row["tag_mm"] is not None or row["vision_mm"] is not None for row in fingers):
                raise ValueError("No coil had enough steady readings. Check tag visibility, then hold still and retry.")
            tdk_message = self.tdk_status["message"]
            if intervals and not any(row["tdk_mm"] is not None for row in fingers):
                tdk_message = "No paired metric glove readings. Check the saved receiver profiles and teach a glove distance scale if needed."
            label = data.get("pose")
            label = label.strip()[:70] if isinstance(label, str) and label.strip() else "Held pose"
            return dict(ok=True, message="Comparison captured.", result=dict(
                fingers=fingers, label=label, frames=len(frames), tdk_message=tdk_message))


class _HoldLock:
    def __init__(self, lock):
        self.lock = lock

    def __enter__(self):
        if not self.lock.acquire(blocking=False):
            raise ValueError("A hold is already in progress.")

    def __exit__(self, *_):
        self.lock.release()


class Handler(LocalHandler):
    def json(self, data):
        self.reply(json.dumps(data, allow_nan=False).encode(), "application/json")

    def do_GET(self):
        if not self.valid_host():
            return self.send_error(403)
        if self.path == "/":
            return self.reply(PAGE.read_bytes(), "text/html; charset=utf-8")
        if self.path == "/live":
            return self.reply(LIVE_PAGE.read_bytes(), "text/html; charset=utf-8")
        if self.path == "/pose-accuracy":
            return self.reply(POSE_PAGE.read_bytes(), "text/html; charset=utf-8")
        route = urlsplit(self.path)
        if route.path == "/pose-accuracy/image":
            fields = parse_qs(route.query)
            run_id = fields.get('run', [''])[0]
            frame = fields.get('frame', [''])[0]
            if not (frame.isascii() and frame.isdecimal() and len(frame) <= 5):
                return self.send_error(400)
            image = self.server.coils.pose_accuracy.image(run_id, int(frame))
            return self.reply(image, 'image/jpeg') if image is not None else self.send_error(404)
        if self.path == "/preview":
            return self.reply(PREVIEW_PAGE.read_bytes(), "text/html; charset=utf-8")
        if self.path == "/settings":
            return self.json({"config": self.server.coils.settings_for_page()})
        if self.path == "/glove-status":
            return self.json(glove_usb_status())
        return self.send_error(404)

    def do_POST(self):
        if not self.valid_host() or self.headers.get("Origin") != f"http://{self.headers.get('Host')}":
            return self.send_error(403)
        session = self.server.coils
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if self.path == "/rgb-frame":
                if self.headers.get_content_type() != "image/jpeg" or not 0 < size <= 1500000:
                    raise ValueError("Expected a small JPEG camera frame.")
                return self.json(self.server.video.analyze(self.rfile.read(size)))
            if not 0 <= size <= 16000:
                raise ValueError("Request is too large.")
            data = json.loads(self.rfile.read(size)) if size else {}
            if not isinstance(data, dict):
                raise ValueError("Invalid request.")
            if self.path == "/frame":
                return self.json(session.requested(data))
            if self.path == "/live/frame":
                return self.json(session.live_frame(data))
            if self.path == "/pose-accuracy/state":
                return self.json(session.pose_state(data))
            if self.path == "/pose-accuracy/setup/capture":
                return self.json(session.capture_pose_setup(data))
            if self.path == "/pose-accuracy/setup/save":
                return self.json(session.save_pose_setup(data))
            if self.path == "/pose-accuracy/report":
                return self.json(session.review_pose_recording(data))
            if self.path == "/pose-accuracy/frame":
                return self.json(session.review_pose_recording(data, include_frame=True))
            if self.path == "/pose-accuracy/start":
                return self.json(session.start_pose_accuracy(data))
            if self.path == "/pose-accuracy/stop":
                session.pose_accuracy.stop()
                return self.json({'ok': True})
            if self.path == "/pose-accuracy/retry":
                session.pose_accuracy.retry()
                return self.json({'ok': True})
            if self.path == "/live/teach":
                return self.json(session.teach_live(data))
            if self.path == "/live/glove":
                return self.json(session.set_live_glove(data))
            if self.path == "/live/guide":
                return self.json(session.change_live_guide(data))
            if self.path == "/live/clip":
                return self.json(session.change_live_clip(data))
            if self.path == "/snapshot":
                return self.json(session.snapshot(data))
            if self.path == "/snapshot-point":
                return self.json(session.mark_snapshot(data))
            if self.path == "/snapshot-scale":
                return self.json(session.scale_snapshot(data))
            if self.path == "/settings":
                return self.json(session.configure(data.get("tags")))
            if self.path == "/learn":
                return self.json(session.learn(data))
            if self.path == "/measure":
                return self.json(session.measure(data))
            return self.send_error(404)
        except (ValueError, OSError, RuntimeError, cv2.error) as error:
            return self.json({"ok": False, "message": str(error)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8777)
    parser.add_argument("--settings", type=Path, default=SETTINGS)
    parser.add_argument("--benchmark-dir", type=Path)
    args = parser.parse_args()
    cv2.setNumThreads(2)
    with ThreadingHTTPServer(("127.0.0.1", args.port), Handler) as server:
        benchmark = BenchmarkRecording(args.benchmark_dir) if args.benchmark_dir else None
        server.coils = Session(args.settings, benchmark)
        server.video = VideoPreview()
        print(f"iPhone coil check listening on http://127.0.0.1:{server.server_port}/", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
