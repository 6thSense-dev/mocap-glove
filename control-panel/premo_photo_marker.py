"""Find the prototype's cream PREMO marker with a blue center dot."""

import cv2
import numpy as np

from iphone_coil_geometry import depth_point


def find_premo_marker(frame):
    """Return the physical marker's center in RGB pixels when unambiguous."""
    rgb = frame.rgb
    scale = min(1.0, 1200 / max(rgb.shape[:2]))
    if scale < 1:
        rgb = cv2.resize(rgb, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    pale = cv2.inRange(hsv, (0, 0, 154), (179, 74, 255))
    # Separate the marker from bright neighbouring connectors.
    pale = cv2.morphologyEx(pale, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    blue = cv2.inRange(hsv, (98, 30, 99), (132, 255, 255))
    contours, _ = cv2.findContours(pale, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    matches = []
    for contour in contours:
        center = _marker_center(contour, hsv, blue)
        if center is not None:
            matches.append(tuple(float(v / scale) for v in center))
    if len(matches) != 1:
        return None
    point = matches[0]
    return point if depth_point(frame, (*point, 1.0)) is not None else None


def _marker_center(contour, hsv, blue):
    area = cv2.contourArea(contour)
    if area < 90:
        return None
    center, sides, angle = cv2.minAreaRect(contour)
    shortest, longest = sorted(sides)
    if shortest < 9 or longest > min(hsv.shape[:2]) * 0.40 or longest / shortest > 1.60:
        return None
    if area / (shortest * longest) < 0.76:
        return None
    hull = cv2.convexHull(contour)
    quad = cv2.approxPolyDP(hull, 0.042 * cv2.arcLength(hull, True), True)
    if len(quad) != 4 or not cv2.isContourConvex(quad):
        return None
    cx, cy = (int(round(v)) for v in center)
    margin = int(np.ceil(longest * 0.84))
    h, w = blue.shape
    if min(cx, cy, w - cx - 1, h - cy - 1) < margin:
        return None
    yy, xx = np.ogrid[-margin:margin + 1, -margin:margin + 1]
    radians = np.deg2rad(angle)
    dx = xx * np.cos(radians) + yy * np.sin(radians)
    dy = -xx * np.sin(radians) + yy * np.cos(radians)
    central = (np.abs(dx) < sides[0] * 0.28) & (np.abs(dy) < sides[1] * 0.28)
    box = (np.abs(dx) < sides[0] * 0.45) & (np.abs(dy) < sides[1] * 0.45)
    surround = (
        (np.abs(dx) < sides[0] * 0.66)
        & (np.abs(dy) < sides[1] * 0.66)
        & ((np.abs(dx) > sides[0] * 0.55) | (np.abs(dy) > sides[1] * 0.55))
    )
    roi = (slice(cy - margin, cy + margin + 1), slice(cx - margin, cx + margin + 1))
    blue_pixels = blue[roi] > 0
    center_blue = np.count_nonzero(central & blue_pixels)
    if not 2 <= center_blue <= 0.15 * area:
        return None
    if np.count_nonzero(box & blue_pixels) > 1.40 * center_blue:
        return None
    values = hsv[roi][:, :, 2]
    if np.median(values[box]) - np.median(values[surround]) < 32:
        return None
    return center
