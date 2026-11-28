"""Schedule direct receiver recognition on the frame being measured."""


class ReceiverRecognition:
    def __init__(self, detector):
        self.detector = detector
        self.reset()

    def reset(self):
        self._last = None

    def update(self, frame, hints, *, global_search=False):
        stamp = frame.received_at
        interval = 0.19 if global_search else 0.32
        if stamp is None or self._last is not None and stamp - self._last < interval:
            return ()
        self._last = stamp
        # The live image worker already keeps a single latest frame in its
        # queue. Use this same frame for recognition, identity, and depth.
        return self.detector.detect(frame, hints, global_search=global_search)
