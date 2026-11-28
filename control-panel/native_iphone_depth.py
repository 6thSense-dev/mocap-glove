"""Read paired TrueDepth frames from the glove's iPhone app over USB."""

from dataclasses import dataclass
import json
import math
import plistlib
import socket
import struct
import time
from uuid import UUID
from xml.parsers.expat import ExpatError

import cv2
import numpy as np

from iphone_depth import DepthFrame, IPhoneDepthError, PhoneShutter, _align_depth


PHONE_PORT = 38811
USBMUX_PATH = "/var/run/usbmuxd"
USBMUX_HEADER = struct.Struct("<IIII")
USBMUX_PLIST = 8
USBMUX_RESULT = 1
FRAME_HEADER = struct.Struct(">I")
MAX_HEADER_BYTES = 128 * 1024
MAX_RGB_BYTES = 8 * 1024 * 1024
MAX_DEPTH_BYTES = 16 * 1024 * 1024
MAX_IMAGE_DIMENSION = 4096


def _socket_deadline(connection, deadline):
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError
    connection.settimeout(remaining)


def _read_into(connection, buffer, size, deadline):
    while len(buffer) < size:
        _socket_deadline(connection, deadline)
        data = connection.recv(min(65536, size - len(buffer)))
        if not data:
            raise EOFError
        buffer.extend(data)


def _read(connection, size, deadline):
    result = bytearray()
    _read_into(connection, result, size, deadline)
    return result


def _open_usbmux(deadline):
    connection = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        _socket_deadline(connection, deadline)
        connection.connect(USBMUX_PATH)
        return connection
    except Exception:
        connection.close()
        raise


def _usbmux_request(connection, message, deadline, **fields):
    request = plistlib.dumps({
        "ClientVersionString": "mocap-glove",
        "ProgName": "mocap-glove",
        "kLibUSBMuxVersion": 3,
        "MessageType": message,
        **fields,
    })
    tag = 1
    packet = USBMUX_HEADER.pack(USBMUX_HEADER.size + len(request), 1, USBMUX_PLIST, tag)
    _socket_deadline(connection, deadline)
    connection.sendall(packet + request)
    length, version, kind, echo = USBMUX_HEADER.unpack(
        _read(connection, USBMUX_HEADER.size, deadline)
    )
    if echo != tag or version not in (0, 1) or not USBMUX_HEADER.size < length <= 1024 * 1024:
        raise IPhoneDepthError("The Mac returned an invalid response from its USB iPhone service.")
    body = _read(connection, length - USBMUX_HEADER.size, deadline)
    if kind == USBMUX_RESULT and len(body) == 4:
        return {"Number": struct.unpack("<I", body)[0]}
    if kind == USBMUX_PLIST:
        try:
            result = plistlib.loads(body)
        except (ValueError, plistlib.InvalidFileException, ExpatError):
            result = None
        if isinstance(result, dict):
            return result
    raise IPhoneDepthError("The Mac returned an invalid response from its USB iPhone service.")


def _usb_device(deadline):
    with _open_usbmux(deadline) as service:
        reply = _usbmux_request(service, "ListDevices", deadline)
    devices = reply.get("DeviceList")
    if not isinstance(devices, list):
        raise IPhoneDepthError("The Mac could not list its USB iPhones.")
    usb_ids = {
        device["DeviceID"] for device in devices
        if isinstance(device, dict)
        and isinstance(device.get("Properties"), dict)
        and device["Properties"].get("ConnectionType") == "USB"
        and type(device.get("DeviceID")) is int and device["DeviceID"] > 0
    }
    if not usb_ids:
        raise IPhoneDepthError("Connect and unlock an iPhone over USB, then tap Trust if prompted.")
    if len(usb_ids) != 1:
        raise IPhoneDepthError("Leave only the iPhone you want to use connected over USB.")
    return usb_ids.pop()


def _connect_phone(deadline):
    device_id = _usb_device(deadline)
    connection = _open_usbmux(deadline)
    try:
        reply = _usbmux_request(
            connection, "Connect", deadline, DeviceID=device_id,
            PortNumber=socket.htons(PHONE_PORT),
        )
        number = reply.get("Number")
        if type(number) is not int or number != 0:
            raise IPhoneDepthError("Open Glove Depth on the iPhone and tap Start stream.")
        return connection
    except Exception:
        connection.close()
        raise


@dataclass(frozen=True)
class _FrameInfo:
    sequence: int
    rgb_bytes: int
    depth_bytes: int
    width: int
    height: int
    depth_width: int
    depth_height: int
    K: np.ndarray
    lens_correction: dict | None
    shutter: PhoneShutter | None


def _finite_number(value):
    return type(value) in (int, float) and math.isfinite(value)


def _lens_correction(value):
    if value is None:
        return None
    if not isinstance(value, dict):
        raise ValueError
    width, height = value["reference_width"], value["reference_height"]
    center, table = value["center"], value["table"]
    if not all(_finite_number(v) and 1 <= v <= 16384 for v in (width, height)):
        raise ValueError
    if not isinstance(center, list) or len(center) != 2:
        raise ValueError
    if not all(_finite_number(v) and 0 <= v < limit for v, limit in zip(center, (width, height))):
        raise ValueError
    if not isinstance(table, list) or not 2 <= len(table) <= 2048:
        raise ValueError
    if not all(_finite_number(v) and -0.95 <= v <= 4 for v in table):
        raise ValueError
    return {"reference_width": width, "reference_height": height, "center": center, "table": table}


def _shutter(header):
    origin, sequence = header.get("shutter_origin"), header.get("shutter_sequence")
    if not isinstance(origin, str) or len(origin) != 36 or type(sequence) is not int or not 0 <= sequence < 2**53:
        return None
    try:
        origin = str(UUID(origin))
    except ValueError:
        return None
    age = header.get("shutter_age_ms")
    if type(age) is not int or not 0 <= age <= 1_000_000:
        age = None
    return PhoneShutter(origin, sequence, age)


def _frame_info(header):
    try:
        data = json.loads(header)
        fields = ("sequence", "rgb_bytes", "depth_bytes", "width", "height", "depth_width", "depth_height")
        values = [data[key] for key in fields]
        intrinsics = data["intrinsics"]
        if data["version"] != 1 or type(data["version"]) is not int:
            raise ValueError
        if any(type(value) is not int for value in values):
            raise ValueError
        sequence, rgb_bytes, depth_bytes, width, height, depth_width, depth_height = values
        if not 0 <= sequence < 2**63 or not 0 < rgb_bytes <= MAX_RGB_BYTES:
            raise ValueError
        if any(not 0 < size <= MAX_IMAGE_DIMENSION for size in values[3:]):
            raise ValueError
        if not 0 < depth_bytes == 4 * depth_width * depth_height <= MAX_DEPTH_BYTES:
            raise ValueError
        if not isinstance(intrinsics, list) or len(intrinsics) != 4:
            raise ValueError
        if not all(_finite_number(v) for v in intrinsics):
            raise ValueError
        correction = _lens_correction(data.get("lens_correction"))
    except (KeyError, TypeError, ValueError, OverflowError) as error:
        raise IPhoneDepthError("The iPhone capture app sent invalid frame settings.") from error
    fx, fy, cx, cy = intrinsics
    K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float64)
    return _FrameInfo(*values, K, correction, _shutter(data))


def _decode_frame(data, rgb_start, info, received_at, capture_window=None):
    depth_start = rgb_start + info.rgb_bytes
    jpeg = np.frombuffer(data, dtype=np.uint8, count=info.rgb_bytes, offset=rgb_start)
    try:
        bgr = cv2.imdecode(jpeg, cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    except cv2.error as error:
        raise IPhoneDepthError("The iPhone sent an unreadable color frame.") from error
    if bgr is None or bgr.shape != (info.height, info.width, 3):
        raise IPhoneDepthError("The iPhone color frame does not match its frame settings.")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    depth = np.frombuffer(data, dtype="<f4", offset=depth_start).reshape(
        info.depth_height, info.depth_width
    )
    return _align_depth(DepthFrame(
        rgb, depth, info.K, received_at=received_at, lens_correction=info.lens_correction,
        color_jpeg=jpeg.tobytes(), capture_window=capture_window, shutter=info.shutter,
    ))


class NativeIPhoneDepth:
    """One request at a time over the directly connected USB tunnel."""

    def __init__(self):
        self._active = False
        self._socket = None
        self._buffer = bytearray()
        self._waiting = False
        self._last_sequence = -1
        self._requested_at = None
        self._response_started_at = None

    def __enter__(self):
        if self._active:
            raise IPhoneDepthError("The iPhone receiver is already running.")
        self._active = True
        return self

    def next_frame(self, timeout: float) -> DepthFrame:
        if not self._active:
            raise IPhoneDepthError("Start the iPhone receiver before requesting a frame.")
        deadline = time.monotonic() + timeout
        try:
            if self._socket is None:
                self._socket = _connect_phone(deadline)
            if not self._waiting:
                _socket_deadline(self._socket, deadline)
                self._requested_at = time.monotonic()
                if self._socket.send(b"F") != 1:
                    raise EOFError
                self._waiting = True
            return self._receive_frame(deadline)
        except TimeoutError as error:
            # Keep the partially read reply. A retry completes it without
            # requesting a second frame on the same connection.
            raise IPhoneDepthError("Waiting for iPhone depth. Keep Glove Depth open and streaming.") from error
        except IPhoneDepthError:
            self._reset()
            raise
        except (EOFError, OSError) as error:
            self._reset()
            raise IPhoneDepthError("The iPhone USB connection ended. Check the cable and keep Glove Depth open.") from error

    def _receive_frame(self, deadline):
        _read_into(self._socket, self._buffer, FRAME_HEADER.size, deadline)
        if self._response_started_at is None:
            self._response_started_at = time.monotonic()
        size = FRAME_HEADER.unpack_from(self._buffer)[0]
        if not 0 < size <= MAX_HEADER_BYTES:
            raise IPhoneDepthError("The iPhone capture app sent an invalid frame header.")
        rgb_start = FRAME_HEADER.size + size
        _read_into(self._socket, self._buffer, rgb_start, deadline)
        info = _frame_info(self._buffer[FRAME_HEADER.size:rgb_start])
        if info.sequence <= self._last_sequence:
            raise IPhoneDepthError("The iPhone repeated an old frame. Restart the stream in Glove Depth.")
        _read_into(self._socket, self._buffer, rgb_start + info.rgb_bytes + info.depth_bytes, deadline)
        now = time.monotonic()
        frame = _decode_frame(self._buffer, rgb_start, info, now,
                              (self._requested_at, self._response_started_at))
        self._buffer = bytearray()
        self._waiting = False
        self._last_sequence = info.sequence
        self._requested_at = self._response_started_at = None
        return frame

    def _reset(self):
        if self._socket is not None:
            self._socket.close()
        self._socket = None
        self._buffer = bytearray()
        self._waiting = False
        self._last_sequence = -1
        self._requested_at = self._response_started_at = None

    def __exit__(self, *_):
        self._reset()
        self._active = False
