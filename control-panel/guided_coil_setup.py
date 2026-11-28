"""Collect centred, steady and distinct RGB-D references in a guided pass."""

from dataclasses import dataclass
import threading

import cv2
import numpy as np

from coil_visual_model import finger_at_center, reference_view
from iphone_coil_geometry import FINGERS


TARGETS = {0: "PREMO transmitter", **{port: f"{name.lower()} receiver" for port, name in FINGERS.items()}}
VIEWS_PER_TARGET = 2
STEADY_SECONDS = 0.45
RELEASE_SECONDS = 0.16
MAX_FRAME_GAP = 0.40
MAX_TEACH_DEPTH_MM = 350
COLLECTING = {"seeking", "steady", "changing_angle", "moving"}
ACTIVE = COLLECTING | {"widening"}


def signature(image):
    return cv2.resize(image, (64, 64), interpolation=cv2.INTER_AREA)


def similarity(first, second):
    # Allow small alignment changes without counting them as a different view.
    interior = first[3:-3, 3:-3]
    return float(cv2.matchTemplate(second, interior, cv2.TM_CCOEFF_NORMED).max())


@dataclass(frozen=True)
class Example:
    image: np.ndarray
    depth_mm: float | None
    received_at: float


class GuidedCoilSetup:
    def __init__(self, model):
        self.model = model
        self.lock = threading.Lock()
        self.phase = "idle"
        self.message = "Start guided setup to collect reference views."
        self.port = None
        self.hand = None
        self.plan = {}
        self.total = 0
        self.saved = 0
        self.views_left = 0
        self.examples = []
        self.baseline = None
        self.steady_count = 0
        self.departed_at = None
        self.previous_target = None
        self.last_frame = None
        self.entry = None
        self.arrived = False
        self.saw_open_center = False

    def start(self, hand):
        with self.lock:
            if self.phase in ACTIVE and self.hand == hand:
                return self._status()
            counts = self.model.counts()
            self.plan = {port: VIEWS_PER_TARGET - counts[str(port)] for port in TARGETS
                         if counts[str(port)] < VIEWS_PER_TARGET}
            if not self.plan:
                self.plan = dict.fromkeys(TARGETS, VIEWS_PER_TARGET)
            self.total = sum(self.plan.values())
            self.saved = 0
            self.hand = hand
            self.last_frame = None
            self.previous_target = None
            self._choose_next()
            return self._status()

    def cancel(self):
        with self.lock:
            if self.phase in ACTIVE:
                self.phase, self.message = "idle", "Setup paused. Saved views will be used when you start again."
                self.port = None
                self._reset_stability()
            return self._status()

    def status(self, camera_live=True):
        with self.lock:
            return self._status(camera_live)

    def _status(self, camera_live=True):
        paused = not camera_live and self.phase in ACTIVE
        return dict(state="paused" if paused else self.phase, port=self.port,
                    view=VIEWS_PER_TARGET - self.views_left + 1 if self.port is not None else 0,
                    views_per_target=VIEWS_PER_TARGET, progress=self.saved / self.total if self.total else 0,
                    message="Waiting for the iPhone camera. Setup will resume when the preview returns."
                    if paused else self.message)

    def _reset_stability(self):
        self.baseline = None
        self.steady_count = 0
        self.departed_at = None

    def _choose_next(self):
        self._reset_stability()
        self.entry = None
        self.arrived = self.saw_open_center = False
        if not self.plan:
            self.port = None
            self.phase, self.message = "widening", "Pull back to show PREMO and the whole glove."
            return
        self.port = next(iter(self.plan))
        self.views_left = self.plan.pop(self.port)
        self.examples = []
        if self.views_left < VIEWS_PER_TARGET:
            self.examples = [Example(signature(image), None, 0) for image in self.model.reference_images(self.port)[-1:]]
        self.phase = "moving" if self.previous_target is not None else "seeking"
        if self.phase == "moving":
            self.message = f"Pull away from the last part, then centre the {TARGETS[self.port]}."
        elif self.examples:
            self.phase, self.message = "changing_angle", f"Centre the {TARGETS[self.port]} from a slightly different angle."
        else:
            self.message = f"Centre the {TARGETS[self.port]} in the circle."

    def advance(self, frame, landmarks):
        """Return whether this frame added a persisted reference."""
        with self.lock:
            if self.phase not in COLLECTING or frame.received_at is None:
                return False
            stamp = frame.received_at
            if self.last_frame is not None:
                if stamp <= self.last_frame:
                    return False
                if stamp - self.last_frame > MAX_FRAME_GAP:
                    self._reset_stability()
            self.last_frame = stamp
            try:
                view = reference_view(self.port, frame)
                example = Example(signature(view.image), view.depth_mm, stamp)
            except ValueError as error:
                view = None
                example = None
                guidance = str(error)
            finger = finger_at_center(frame, landmarks) if self.port and landmarks else None

            if self.phase == "moving":
                previous = self.previous_target
                departed = finger == self.port or example is None or (
                    abs(example.depth_mm - previous.depth_mm) >= 25
                    or similarity(previous.image, example.image) < 0.55)
                if not departed:
                    self.departed_at = None
                elif self.departed_at is None:
                    self.departed_at = stamp
                elif stamp - self.departed_at >= RELEASE_SECONDS:
                    self.phase, self.message = "seeking", f"Move in and centre the {TARGETS[self.port]}."
                    self._reset_stability()
                    self.entry = example
                    self.saw_open_center = example is None or example.depth_mm > MAX_TEACH_DEPTH_MM
                return False

            if finger is not None and finger != self.port:
                self.phase, self.message = "seeking", f"Move the circle to the {TARGETS[self.port]}."
                self._reset_stability()
                return False
            if example is None or example.depth_mm > MAX_TEACH_DEPTH_MM:
                self.phase = "seeking"
                self.message = guidance if example is None else f"Move closer to the {TARGETS[self.port]}."
                self._reset_stability()
                if not self.arrived:
                    self.saw_open_center = True
                return False
            if not self.arrived:
                moved = self.entry is not None and (
                    self.entry.depth_mm - example.depth_mm >= 14
                    or similarity(self.entry.image, example.image) < 0.67)
                self.arrived = self.saw_open_center or finger == self.port or moved
                if not self.arrived:
                    self.entry = self.entry or example
                    self.phase, self.message = "seeking", f"Move in toward the {TARGETS[self.port]}, then hold it centred."
                    return False
            if self.examples:
                scores = [similarity(old.image, example.image) for old in self.examples]
                repeats = any(score > 0.91 and (old.depth_mm is None or abs(old.depth_mm - example.depth_mm) < 18)
                              for score, old in zip(scores, self.examples))
                if repeats or (max(scores) < 0.30 and finger != self.port):
                    self.phase, self.message = "changing_angle", f"Tilt slightly while keeping the same {TARGETS[self.port]} centred."
                    self._reset_stability()
                    return False
            if self.baseline is None or (
                abs(self.baseline.depth_mm - example.depth_mm) > max(5, example.depth_mm * 0.025)
                or similarity(self.baseline.image, example.image) < 0.93
            ):
                self.baseline, self.steady_count = example, 0
            self.steady_count += 1
            self.phase, self.message = "steady", "Hold still. Saving this view automatically."
            if self.steady_count < 3 or stamp - self.baseline.received_at < STEADY_SECONDS:
                return False
            try:
                self.model.teach_view(self.port, view)
            except (OSError, ValueError, cv2.error):
                self.phase, self.message = "seeking", "Could not save this view. Hold the part in focus to retry."
                self._reset_stability()
                return False
            self.saved += 1
            self.views_left -= 1
            self._reset_stability()
            if self.views_left:
                self.examples.append(example)
                self.phase, self.message = "changing_angle", f"View saved. Tilt slightly while keeping the {TARGETS[self.port]} centred."
            else:
                self.previous_target = example
                self._choose_next()
            return True

    def observe_wide_view(self, optical):
        with self.lock:
            if (self.phase != "widening" or optical is None or self.previous_target is None
                    or optical.received_at <= self.previous_target.received_at):
                return
            valid = {port for port, match in optical.matches.items() if match.point_mm is not None}
            if 0 in valid and any(port in FINGERS for port in valid):
                self.phase, self.message = "done", "Setup complete. Tracking the housings in view."
