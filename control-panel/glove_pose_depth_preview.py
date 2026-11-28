"""Sample live depth guidance without delaying the camera or recording."""

from concurrent.futures import ThreadPoolExecutor
import logging

from glove_pose_depth_guidance import PoseDepthDetector
from glove_pose_profiles import load_profile


_SAMPLE_INTERVAL = 0.5
_HINT_MAX_AGE = 1.5
_LOG = logging.getLogger(__name__)


class PoseDepthPreview:
    """Keep at most one optical check in flight and require two agreeing frames."""

    def __init__(self, profiles):
        self._profiles = profiles
        self._worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix='pose-depth')
        self._profile_id = None
        self._generation = 0
        self._job = None
        self._submitted_at = float('-inf')
        self._result_at = float('-inf')
        self._candidate_kind = None
        self._hint = None
        self._detector_id = None
        self._detector = None

    def _inspect(self, generation, profile_id, frame):
        if self._detector_id != profile_id:
            profile = load_profile(self._profiles, profile_id)
            self._detector = PoseDepthDetector(profile) if profile is not None else None
            self._detector_id = profile_id if self._detector is not None else None
        hint = self._detector.inspect(frame) if self._detector is not None else None
        return generation, frame.received_at, hint

    def update(self, profile_id, frame, now):
        """Called with the session lock held. Return an advisory for fresh frames."""
        if (not isinstance(profile_id, str) or frame is None or frame.received_at is None
                or now - frame.received_at >= _HINT_MAX_AGE):
            profile_id = None
        if profile_id != self._profile_id:
            self._profile_id = profile_id
            self._generation += 1
            self._submitted_at = self._result_at = float('-inf')
        if now - self._result_at >= _HINT_MAX_AGE:
            self._candidate_kind = self._hint = None

        if self._job is not None and self._job.done():
            job, self._job = self._job, None
            try:
                generation, at, hint = job.result()
            except Exception:
                # Depth guidance is optional. Keep the live preview and capture usable.
                _LOG.exception('Could not check live pose depth')
                self._candidate_kind = self._hint = None
            else:
                if generation == self._generation and now - at < _HINT_MAX_AGE:
                    kind = hint['kind'] if hint is not None else None
                    self._hint = hint if kind == self._candidate_kind else None
                    self._candidate_kind, self._result_at = kind, at

        if (self._job is None and profile_id is not None
                and frame.received_at - self._submitted_at >= _SAMPLE_INTERVAL):
            self._submitted_at = frame.received_at
            self._job = self._worker.submit(self._inspect, self._generation, profile_id, frame)
        return self._hint
