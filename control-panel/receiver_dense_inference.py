"""Evaluate the receiver photo model across a whole image without repeated crops."""

import cv2
import numpy as np

from receiver_photo_model import INPUT_SIDE


_STRIDE = 8
_FEATURE_SIDE = 4


def _scaled_windows(rgb, window_width):
    height, width = rgb.shape[:2]
    scale = window_width / INPUT_SIDE
    x_windows = int((width - 1) / (scale * _STRIDE)) + 1
    y_windows = int((height - 1) / (scale * _STRIDE)) + 1
    # Each 44-pixel crop has the same sampling coordinates as _window.
    # Reflect the image so windows centred near the edge can still vote.
    edge = -scale * (INPUT_SIDE - 1) / 2
    transform = np.array(((scale, 0, edge), (0, scale, edge)), dtype=np.float32)
    size = ((x_windows - 1) * _STRIDE + INPUT_SIDE,
            (y_windows - 1) * _STRIDE + INPUT_SIDE)
    image = cv2.warpAffine(rgb, transform, size,
                           flags=cv2.WARP_INVERSE_MAP | cv2.INTER_LINEAR,
                           borderMode=cv2.BORDER_REFLECT)
    return image, x_windows, y_windows


def _dense_predictions(image, network, mx):
    values = mx.array(image[None]).astype(mx.float32) / 127.5 - 1
    for layer in network.layers[:6]:
        values = layer(values)

    # The first linear layer receives flattened 4x4x24 features from a single
    # patch. Reshape its weights to apply those same features at every location.
    first, relu, second = network.layers[7:10]
    hidden = first.weight.reshape(first.weight.shape[0], _FEATURE_SIDE, _FEATURE_SIDE,
                                  values.shape[-1])
    values = relu(mx.conv2d(values, hidden) + first.bias)
    output = second.weight.reshape(second.weight.shape[0], 1, 1, second.weight.shape[1])
    return mx.conv2d(values, output) + second.bias


def dense_window_votes(rgb, window_width, network, mx, minimum_score=0.85):
    """Return candidate centres (pixel XY) and scores from one crop width."""
    scaled, x_windows, y_windows = _scaled_windows(rgb, window_width)
    prediction = _dense_predictions(scaled, network, mx)[0, :y_windows, :x_windows]
    values = np.asarray(prediction)
    threshold = np.log(minimum_score / (1 - minimum_score))
    y, x = np.where((values[:, :, 2] >= threshold)
                    & (np.linalg.norm(values[:, :, :2], axis=2) < 0.42))
    selected = values[y, x]
    centers = np.column_stack((x, y)) * (_STRIDE * window_width / INPUT_SIDE)
    centers += selected[:, :2] * window_width
    scores = 1 / (1 + np.exp(-selected[:, 2]))
    height, width = rgb.shape[:2]
    in_image = ((centers[:, 0] >= 0) & (centers[:, 0] < width)
                & (centers[:, 1] >= 0) & (centers[:, 1] < height))
    return centers[in_image], scores[in_image]
