"""Train a small, local coil centre detector from verified clip tracks."""

from dataclasses import dataclass
import math

import cv2
import numpy as np

from coil_visual_model import DEFAULT_WIDTH_MM, _finger_regions
from iphone_coil_geometry import depth_point


CONTEXT_SIDE = 104
INPUT_SIDE = 44
MIN_CONFIDENCE = 0.77


@dataclass(frozen=True)
class Crop:
    port: int
    image: np.ndarray
    neighbours: tuple[tuple[float, float], ...]


def _window_side(frame, port, depth):
    focal = math.sqrt(float(frame.K[0, 0] * frame.K[1, 1]))
    return max(20., 2.65 * DEFAULT_WIDTH_MM[port] * focal / depth)


def _crop(rgb, centre, source_side, output_side):
    side = max(1, round(source_side))
    radius = (side - 1) / 2
    x, y = centre
    h, w = rgb.shape[:2]
    if not (radius <= x < w - radius and radius <= y < h - radius):
        return None
    return cv2.resize(cv2.getRectSubPix(rgb, (side, side), (float(x), float(y))),
                      (output_side, output_side), interpolation=cv2.INTER_AREA)


def training_crops(frame, matches, *, minimum=0.82):
    h, w = frame.rgb.shape[:2]
    points = {port: (match.x * (w - 1), match.y * (h - 1))
              for port, match in matches.items() if match.point_mm is not None}
    crops = []
    for port, pixel in points.items():
        match = matches[port]
        if match.confidence < minimum:
            continue
        scale = _window_side(frame, port, float(match.point_mm[2])) / INPUT_SIDE
        image = _crop(frame.rgb, pixel, CONTEXT_SIDE * scale, CONTEXT_SIDE)
        if image is None:
            continue
        x, y = pixel
        neighbours = tuple(((u - x) / scale, (v - y) / scale)
                           for other, (u, v) in points.items() if other != port and other != 0 and port != 0)
        crops.append(Crop(port, image, neighbours))
    return tuple(crops)


def _image_input(image, port):
    # A fourth channel tells the shared detector which of the two housing types to look for.
    channels = np.empty((*image.shape[:2], 4), dtype=np.float32)
    channels[..., :3] = image.astype(np.float32) / 127.5 - 1
    channels[..., 3] = -1. if port == 0 else 1.
    return channels


def _examples(frames, rng, count):
    images, labels = [], []
    patch_center = (CONTEXT_SIDE - 1) / 2
    for views in frames:
        for view in views:
            for _ in range(count):
                x, y = rng.uniform(-0.25, 0.25, size=2)
                side = INPUT_SIDE * rng.uniform(0.87, 1.15)
                image = _crop(view.image, (patch_center + x * side, patch_center + y * side), side, INPUT_SIDE)
                if image is None:
                    continue
                image = _image_input(image, view.port)
                image[..., :3] = np.clip(image[..., :3] * rng.uniform(0.84, 1.16)
                                         + rng.uniform(-0.12, 0.12), -1, 1)
                images.append(image)
                labels.append((-x, -y, 1))
            for x, y in rng.permutation([(29, 0), (-29, 0), (0, -29), (0, 29), (28, 28), (-28, -28)]):
                if any(abs(x - u) < 26 and abs(y - v) < 26 for u, v in view.neighbours):
                    continue
                image = _crop(view.image, (patch_center + x, patch_center + y), INPUT_SIDE, INPUT_SIDE)
                if image is not None:
                    images.append(_image_input(image, view.port))
                    labels.append((0, 0, 0))
                    break
    return np.asarray(images, dtype=np.float32), np.asarray(labels, dtype=np.float32)


def _predict(mx, model, images):
    output = model(mx.array(images))
    scores = mx.sigmoid(output[:, 2:3])
    return np.asarray(mx.concatenate([output[:, :2], scores], axis=1))


def train_keypoints(frames, last_point):
    """Fit a local CNN only if it locates held-out clip examples reliably."""
    useful = [frame for frame in frames if len(frame) >= 2]
    if len(useful) < 9 or sum(any(crop.port == 0 for crop in frame) for frame in useful) < 5:
        return None
    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim

    rng = np.random.default_rng(51)
    # Hold back the last contiguous section to avoid validation on adjacent frames.
    split = max(6, int(len(useful) * 0.75))
    train_x, train_y = _examples(useful[:split], rng, 4)
    test_x, test_y = _examples(useful[split:], rng, 3)
    if min(len(train_y), len(test_y)) < 24 or not np.any(test_y[:, 2] == 0):
        return None
    model = nn.Sequential(
        nn.Conv2d(4, 12, 5, stride=2), nn.ReLU(),
        nn.Conv2d(12, 20, 3, stride=2), nn.ReLU(),
        nn.Conv2d(20, 24, 3, stride=2), nn.ReLU(),
        lambda values: mx.flatten(values, start_axis=1), nn.Linear(384, 48), nn.ReLU(), nn.Linear(48, 3),
    )
    optimizer = optim.Adam(learning_rate=0.002)

    def loss(network, x, y):
        pred = network(x)
        seen = y[:, 2]
        offset = mx.sum(mx.square(pred[:, :2] - y[:, :2]), axis=1)
        confidence = nn.losses.binary_cross_entropy(pred[:, 2], seen, with_logits=True, reduction="mean")
        return 9 * mx.mean(seen * offset) + confidence

    value_and_grad = nn.value_and_grad(model, loss)
    for _ in range(160):
        subset = rng.choice(len(train_y), size=min(48, len(train_y)), replace=False)
        _, grads = value_and_grad(model, mx.array(train_x[subset]), mx.array(train_y[subset]))
        optimizer.update(model, grads)
        mx.eval(model.parameters(), optimizer.state)
    predicted = _predict(mx, model, test_x)
    visible = test_y[:, 2] == 1
    error = np.linalg.norm(predicted[visible, :2] - test_y[visible, :2], axis=1)
    if (not np.isfinite(predicted).all()
            or np.mean(predicted[visible, 2] >= MIN_CONFIDENCE) < 0.68
            or np.mean(predicted[~visible, 2] >= MIN_CONFIDENCE) > 0.24
            or np.quantile(error, 0.8) > 0.12):
        return None
    return KeypointDetector(mx, model, last_point)


class KeypointDetector:
    def __init__(self, mx, model, last_point):
        self.mx = mx
        self.model = model
        self.last_point = last_point

    def __call__(self, frame, landmarks):
        regions = _finger_regions(frame, landmarks, np.ones(2))
        inputs, proposals = [], []
        for port in DEFAULT_WIDTH_MM:
            last = self.last_point(port)
            if port == 0:
                centres = [last] if last is not None else []
            elif port in regions:
                region = regions[port]
                centres = [region.joint * 0.43 + region.tip * 0.57]
                if last is not None and np.linalg.norm(last - centres[0]) >= 5:
                    centres.append(last)
            else:
                continue
            for centre in centres:
                point = depth_point(frame, (*centre, 1.0))
                depth = float(point[2]) if point is not None else regions[port].depth_mm if port in regions else None
                if depth is None:
                    continue
                side = _window_side(frame, port, depth)
                image = _crop(frame.rgb, centre, side, INPUT_SIDE)
                if image is not None:
                    inputs.append(_image_input(image, port))
                    proposals.append((port, centre, side))
        if not inputs:
            return {}

        predictions = _predict(self.mx, self.model, np.stack(inputs))
        results = {}
        for (port, centre, side), (dx, dy, score) in zip(proposals, predictions):
            if not (score >= MIN_CONFIDENCE and max(abs(dx), abs(dy)) <= 0.32):
                continue
            candidate = (float(centre[0] + side * dx), float(centre[1] + side * dy), float(score))
            if port not in results or score > results[port][2]:
                results[port] = candidate
        return results
