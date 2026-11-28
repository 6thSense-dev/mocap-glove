"""Read one held-pose TDK measurement through the local glove control panel."""

from contextlib import suppress
from dataclasses import dataclass
import http.client
import json
import math
import re
import time


_HOST = "127.0.0.1"
_PORT = 8775
_ORIGIN = f"http://{_HOST}:{_PORT}"
_MAX_RESPONSE = 2 * 1024 * 1024
_PORTS = tuple(range(1, 6))
_MASKS = (9, 18, 4)
_PANEL_BUSY = "Another glove test already has sensor power on. Stop that test before comparing a pose."


@dataclass(frozen=True)
class TdkReading:
    """Receiver range and position relative to PREMO in transmitter coordinates.

    XYZ preserves the solver's units (metres for a metric profile, otherwise
    native profile units) and its chosen sign branch before camera alignment.
    """

    range_mm: float | None
    native_range: float | None
    transmitter_xyz_native: tuple[float, float, float] | None = None


@dataclass(frozen=True)
class TimedTdkCapture:
    readings: dict[int, TdkReading]
    window: tuple[float, float]


class GloveCapture:
    """Borrow an idle glove or briefly connect it for a held-pose comparison."""

    def __init__(self, ports=None):
        ports = _PORTS if ports is None else ports
        if (not isinstance(ports, (list, tuple)) or not ports
                or any(type(port) is not int or port not in _PORTS for port in ports)
                or len(ports) != len(set(ports))):
            raise ValueError("Select one or more distinct receiver ports J1 through J5.")
        self._ports = tuple(sorted(ports))
        self._keys = tuple(str(port) for port in self._ports)
        receiver_mask = sum(1 << (port - 1) for port in self._ports)
        self._capture_masks = tuple(mask & receiver_mask for mask in _MASKS if mask & receiver_mask)
        self._selection = {} if self._ports == _PORTS else {"ports": list(self._ports)}
        self.identity = None
        self._token = None
        self._port = None
        self._opened_connection = False
        self._requested_power = False
        self._seen = set()

    def __enter__(self):
        if self._token is not None:
            raise RuntimeError("The glove comparison is already active.")
        self.identity = None
        self._seen.clear()
        page = self._request("GET", "/unified")
        match = re.search(rb"\bconst\s+token\s*=\s*'([A-Za-z0-9_-]{16,128})'", page)
        if match is None:
            raise RuntimeError("Open the local glove control panel before comparing a pose.")
        self._token = match[1].decode("ascii")
        try:
            state = self._state()
            if self._powered(state):
                raise RuntimeError(_PANEL_BUSY)
            if not state["connected"]:
                state = self._action("connect")
                if self._powered(state):
                    raise RuntimeError(_PANEL_BUSY)
                if not state["connected"]:
                    raise RuntimeError("The glove did not connect. Check the hub's USB cable.")
                self._opened_connection = True
            self._port = state.get("port")
            if not isinstance(self._port, str) or not self._port:
                raise RuntimeError("The glove control panel did not identify its USB connection.")

            current = self._state()
            if not current.get("connected") or current.get("port") != self._port:
                raise RuntimeError("The glove connection changed. Try capturing again.")
            if self._powered(current):
                self._opened_connection = False
                raise RuntimeError(_PANEL_BUSY)
            # A timed-out POST can have reached the hub. Always try to undo our power request.
            self._requested_power = True
            if not self._powered(self._action("power_on")):
                raise RuntimeError("The glove receiver power did not turn on.")
            probe = self._action("probe")
            status = probe.get("status")
            found = status.get("found") if isinstance(status, dict) else None
            if not self._selection and (type(found) is not int or found != 31):
                raise RuntimeError("Connect and check all five TDK receivers before comparing a pose.")
            detected = found if type(found) is int and 0 <= found <= 31 else 0
            missing = [f"J{port}" for port in self._ports if not detected & (1 << (port - 1))]
            if missing:
                raise RuntimeError(f"Check the selected glove receivers at {', '.join(missing)}.")
            self.identity = self._prepare_identity(self._action("glove_map_prepare", **self._selection))
            return self
        except BaseException:
            with suppress(RuntimeError):
                self.close()
            raise

    def __exit__(self, error_type, *_):
        if error_type is None:
            self.close()
        else:
            with suppress(RuntimeError):
                self.close()

    def close(self):
        try:
            if self._opened_connection or self._requested_power:
                self._restore()
        finally:
            self._token = None
            self._port = None
            self._opened_connection = False
            self._requested_power = False

    def _restore(self):
        message = "Could not confirm the glove powered off. Use Stop in the glove panel or unplug the hub."
        try:
            state = self._state()
            if not state.get("connected") or state.get("port") != self._port:
                return
            powered = self._powered(state)
        except RuntimeError as exc:
            raise RuntimeError(message) from exc
        if not self._opened_connection and not (self._requested_power and powered):
            return

        power_error = None
        if self._requested_power and powered:
            try:
                if self._powered(self._action("power_off")):
                    raise RuntimeError(message)
            except RuntimeError as exc:
                power_error = exc
        if self._opened_connection:
            try:
                if self._action("disconnect").get("connected") is not False:
                    raise RuntimeError(message)
            except RuntimeError as exc:
                raise RuntimeError(message) from exc
        elif power_error is not None:
            raise RuntimeError(message) from power_error

    @staticmethod
    def _powered(state):
        if state.get("connected") is False:
            return False
        status = state.get("status")
        if (state.get("connected") is True and isinstance(status, dict)
                and type(status.get("sensors")) is bool):
            return status["sensors"]
        raise RuntimeError("The glove panel could not confirm whether its sensors are powered.")

    def _prepare_identity(self, result):
        fields = ("port", "firmware", "transmitter")
        profiles = result.get("profiles")
        if (any(not isinstance(result.get(field), str) or not result[field] for field in fields)
                or result["port"] != self._port or result.get("capture_masks") != list(self._capture_masks)
                or not isinstance(profiles, dict) or set(profiles) != set(self._keys)
                or any(v is not None and (not isinstance(v, str) or not v) for v in profiles.values())):
            raise RuntimeError("The glove panel returned an incomplete receiver setup. Recheck the selected receivers.")
        return {**{field: result[field] for field in fields}, "capture_masks": list(self._capture_masks),
                "profiles": {port: profiles[port] for port in self._keys}}

    def capture(self) -> dict[int, TdkReading]:
        return self.capture_timed().readings

    def capture_timed(self) -> TimedTdkCapture:
        if self._token is None or self.identity is None:
            raise RuntimeError("Connect the glove before measuring a pose.")
        started = time.monotonic()
        result = self._action("glove_map_frame", profiles=self.identity["profiles"], bench_ready=True, **self._selection)
        received = time.monotonic()
        groups = result.get("groups")
        error = "The glove returned an incomplete or repeated measurement. Hold still and capture again."
        if (not isinstance(groups, list) or len(groups) != len(self._capture_masks)
                or any(not isinstance(group, dict) for group in groups)
                or tuple(group.get("mask") for group in groups) != self._capture_masks):
            raise RuntimeError(error)
        ids = [group.get("capture") for group in groups]
        if (any(not isinstance(capture_id, str) or not capture_id or capture_id in self._seen for capture_id in ids)
                or len(set(ids)) != len(self._capture_masks)):
            raise RuntimeError(error)
        fingers = result.get("fingers")
        if not isinstance(fingers, dict) or set(fingers) != set(self._keys):
            raise RuntimeError(error)

        readings = {}
        for port, port_key in zip(self._ports, self._keys):
            group_id = next(capture_id for mask, capture_id in zip(self._capture_masks, ids) if mask & (1 << (port - 1)))
            finger = fingers[port_key]
            if (not isinstance(finger, dict) or type(finger.get("sensor")) is not int or finger["sensor"] != port
                    or finger.get("capture") != group_id
                    or "profile" not in finger or finger["profile"] != self.identity["profiles"][port_key]):
                raise RuntimeError(error)
            readings[port] = self._range(finger)
        self._seen.update(ids)

        # The panel stamps each group after parsing its serial packet. All
        # completion times must agree with this Mac's request interval.
        stamps = [re.fullmatch(r"stream-([0-9]{1,20})", capture_id) for capture_id in ids]
        if all(stamps):
            completions = [int(stamp[1]) / 1_000_000_000 for stamp in stamps]
            if (started <= completions[0] and completions[-1] <= received
                    and all(a < b for a, b in zip(completions, completions[1:]))):
                received = completions[-1]
        return TimedTdkCapture(readings, (started, received))

    @staticmethod
    def _range(finger):
        position = finger.get("position")
        if (finger.get("error") or finger["profile"] is None or not isinstance(position, list) or len(position) != 3
                or any(type(v) not in (int, float) for v in position)):
            return TdkReading(None, None)
        try:
            native = math.hypot(*position)
        except OverflowError:
            return TdkReading(None, None)
        if not math.isfinite(native):
            return TdkReading(None, None)
        metric = native * 1000 if finger.get("metric") is True else None
        return TdkReading(metric if metric is not None and math.isfinite(metric) else None, native, tuple(position))

    def _state(self):
        return self._json("GET", "/api/state")

    def _action(self, action, **values):
        return self._json("POST", "/api/action", {"action": action, **values})

    def _json(self, method, path, values=None):
        try:
            result = json.loads(self._request(method, path, values))
        except ValueError as exc:
            raise RuntimeError("The glove control panel returned an unreadable response.") from exc
        if not isinstance(result, dict):
            raise RuntimeError("The glove control panel returned an unreadable response.")
        return result

    def _request(self, method, path, values=None, *, timeout=15):
        headers = {}
        if self._token is not None:
            headers["X-Control-Token"] = self._token
        body = None
        if values is not None:
            headers.update({"Origin": _ORIGIN, "Content-Type": "application/json"})
            body = json.dumps(values).encode("utf-8")
        conn = http.client.HTTPConnection(_HOST, _PORT, timeout=timeout)
        try:
            conn.request(method, path, body, headers)
            with conn.getresponse() as response:
                raw = response.read(_MAX_RESPONSE + 1)
                status = response.status
        except (OSError, http.client.HTTPException) as exc:
            raise RuntimeError("Could not reach the local glove control panel on port 8775.") from exc
        finally:
            conn.close()
        if len(raw) > _MAX_RESPONSE:
            raise RuntimeError("The glove control panel response was too large.")
        if status != 200:
            error = None
            with suppress(ValueError):
                result = json.loads(raw)
                if isinstance(result, dict):
                    error = result.get("error")
            if isinstance(error, str) and error:
                raise RuntimeError(error.replace(self._token, "[redacted]") if self._token else error)
            raise RuntimeError(f"The glove control panel could not complete the request ({status}).")
        return raw


def glove_usb_status():
    """Check USB enumeration without opening the hub or turning on the receivers."""
    try:
        ports = json.loads(GloveCapture()._request("GET", "/api/ports", timeout=1))
        if not isinstance(ports, list) or any(
            not isinstance(port, dict) or not isinstance(port.get("port"), str) or not port["port"]
            for port in ports
        ):
            raise ValueError("Unexpected USB port listing")
    except (RuntimeError, ValueError):
        return {"state": "unavailable", "message": "Glove connection check unavailable"}
    if not ports:
        return {"state": "disconnected", "message": "Glove hub disconnected"}
    if len(ports) > 1:
        return {"state": "multiple", "message": "Multiple glove hubs detected"}
    return {"state": "connected", "message": "Glove hub detected over USB"}
