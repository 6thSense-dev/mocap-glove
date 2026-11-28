"""Latest-only optical recognition for the live coil comparison."""

import base64
from dataclasses import dataclass, replace
import math
import threading
import time

import cv2

from coil_visual_model import VisualMatch, VisualModel
from coil_clip import ClipCoils
from glove_photo_reference import GlovePhotoReference
from glove_video_assist import VideoReceiverAssist
from independent_receiver_detection import IndependentReceiverDetector
from iphone_coil_geometry import FINGERS
from receiver_photo_anchor import ReceiverPhotoAnchor
from receiver_photo_model import ReceiverPhotoModel
from receiver_recognition import ReceiverRecognition
from tapnext_glove_backend import BootsTapirBackend


VIEWER_TIMEOUT = 3.0
MEASUREMENT_AGE = 0.8
PREVIEW_POINT_HOLD = 0.18


@dataclass(frozen=True)
class OpticalReading:
    received_at: float
    window: tuple[float, float] | None
    matches: dict[int, VisualMatch]
    preview: str | None


class PreviewPoints:
    """Smooth the drawing while leaving timestamped depth measurements untouched."""

    def __init__(self):
        self.points = {}

    def draw(self, matches, stamp):
        shown = {}
        for port, found in matches.items():
            prior, seen = self.points.get(port, (found, stamp))
            gap = stamp - seen
            distance = math.hypot(found.x - prior.x, found.y - prior.y)
            if 0 < gap <= PREVIEW_POINT_HOLD and distance < 0.06:
                gain = min(0.95, 0.56 + 12 * distance + 0.95 * gap)
                found = replace(found, x=prior.x + gain * (found.x - prior.x),
                                y=prior.y + gain * (found.y - prior.y))
            self.points[port] = found, stamp
            shown[port] = found
        for port, (prior, seen) in tuple(self.points.items()):
            if port in shown:
                continue
            if 0 <= stamp - seen <= PREVIEW_POINT_HOLD:
                shown[port] = replace(prior, point_mm=None)
            else:
                del self.points[port]
        return shown


def marked_preview(rgb, matches):
    height, width = rgb.shape[:2]
    scale = min(1, 1000 / width, 720 / height)
    view = cv2.resize(rgb, (round(width * scale), round(height * scale)), interpolation=cv2.INTER_AREA)
    view = cv2.cvtColor(view, cv2.COLOR_RGB2BGR)
    for port, found in matches.items():
        x = round(found.x * (view.shape[1] - 1))
        y = round(found.y * (view.shape[0] - 1))
        label = "PREMO" if port == 0 else FINGERS[port]
        measured = found.point_mm is not None
        color = (100, 232, 165) if measured else (86, 162, 204)
        cv2.circle(view, (x, y), 6, (20, 36, 30), 4, cv2.LINE_AA)
        if measured:
            cv2.circle(view, (x, y), 6, color, 2, cv2.LINE_AA)
        else:
            for angle in range(0, 360, 90):
                cv2.ellipse(view, (x, y), (6, 6), 0, angle, angle + 50, color, 2, cv2.LINE_AA)
        anchor = (max(3, min(x + 9, view.shape[1] - 70)), max(14, y - 7))
        cv2.putText(view, label, anchor, cv2.FONT_HERSHEY_SIMPLEX, 0.47, (20, 36, 30), 3, cv2.LINE_AA)
        cv2.putText(view, label, anchor, cv2.FONT_HERSHEY_SIMPLEX, 0.47, color, 1, cv2.LINE_AA)
    ok, jpeg = cv2.imencode(".jpg", view, [cv2.IMWRITE_JPEG_QUALITY, 78])
    return "data:image/jpeg;base64," + base64.b64encode(jpeg).decode() if ok else None


class LiveOptics:
    def __init__(self, path, select_landmarks):
        self.model = VisualModel(path)
        gallery = path.with_name("glove-photo-references")
        video = VideoReceiverAssist(BootsTapirBackend(path.with_name("bootstapir-runtime")))
        receivers = ReceiverPhotoModel(gallery)
        detector = IndependentReceiverDetector(gallery, receivers)
        recognition = ReceiverRecognition(detector) if detector.available() else None
        self.clip = ClipCoils(photos=GlovePhotoReference(gallery), receivers=receivers,
                              anchor=ReceiverPhotoAnchor(gallery), video=video,
                              recognition=recognition)
        threading.Thread(target=receivers.prewarm, name="receiver-verifier", daemon=True).start()
        self.select_landmarks = select_landmarks
        self.condition = threading.Condition()
        self.last_view = 0
        self.hand = None
        self.revision = 0
        self.pending = None
        self.worker = None
        self.latest = None
        self.error = None
        self.has_references = any(self.model.counts().values())

    def watch(self, hand):
        with self.condition:
            self.last_view = time.monotonic()
            if hand != self.hand:
                self.hand = hand
                self.invalidate()

    def invalidate(self):
        with self.condition:
            self.revision += 1
            self.pending = self.latest = self.error = None
            self.has_references = any(self.model.counts().values())

    def offer(self, frame, candidates=None):
        with self.condition:
            prototype = self.clip.wants_frames(self.hand)
            # The prototype tracks hardware in RGB-D directly. The legacy
            # reference mode still uses same-frame hand landmarks.
            if (prototype != (candidates is None) or not (prototype or self.has_references)
                    or time.monotonic() - self.last_view >= VIEWER_TIMEOUT):
                return
            if self.pending is not None and self.pending[0].received_at >= frame.received_at:
                return
            landmarks = {} if prototype else self.select_landmarks(candidates, self.hand)
            self.pending = (frame, landmarks, self.hand, self.revision, prototype)
            if self.worker is None:
                self.worker = threading.Thread(target=self.run, name="coil-visual-match", daemon=True)
                self.worker.start()
            self.condition.notify()

    def reading(self):
        with self.condition:
            if self.latest is None or time.monotonic() - self.latest.received_at > MEASUREMENT_AGE:
                return None, self.error
            return self.latest, self.error

    def run(self):
        canvas = PreviewPoints()
        canvas_key = None
        try:
            while True:
                with self.condition:
                    remaining = VIEWER_TIMEOUT - (time.monotonic() - self.last_view)
                    if remaining <= 0:
                        self.pending = None
                        self.worker = None
                        return
                    if self.pending is None:
                        self.condition.wait(remaining)
                        continue
                    frame, landmarks, hand, revision, prototype = self.pending
                    self.pending = None
                try:
                    matches = (self.clip.process(frame, landmarks, hand) if prototype
                               else self.model.track(frame, landmarks))
                    key = (revision, frame.rgb.shape, prototype)
                    if key != canvas_key:
                        canvas.points.clear()
                        canvas_key = key
                    artwork = canvas.draw(matches, frame.received_at) if prototype else matches
                    preview = marked_preview(frame.rgb, artwork) if artwork else frame.color_jpeg
                    if isinstance(preview, bytes):
                        preview = "data:image/jpeg;base64," + base64.b64encode(preview).decode()
                    sample = OpticalReading(frame.received_at, frame.capture_window, matches, preview)
                    error = None
                except (ValueError, RuntimeError, cv2.error):
                    sample, error = None, "Could not match the current camera frame."
                with self.condition:
                    if revision == self.revision:
                        self.latest, self.error = sample, error
        finally:
            with self.condition:
                if self.worker is threading.current_thread():
                    self.worker = None
