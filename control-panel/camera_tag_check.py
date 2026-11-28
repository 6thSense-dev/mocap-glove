"""Local visibility check for a single EGO-CAM on the USB network."""

import argparse
import base64
import http.client
import json
import os
import re
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2
import numpy as np


CAMERA_IP = "10.55.0.1"
PART_HEADER = b"----egocam\r\nContent-Type: image/jpeg\r\n\r\n"
PART_SEPARATOR = b"\r\n" + PART_HEADER
MAX_JPEG_BYTES = 8 * 1024 * 1024
PREVIEW_INTERVAL = 0.28
PREVIEW_IDLE_TIMEOUT = 4
PAGE = Path(__file__).with_name("camera-tag-check.html")


def usb_address():
    interfaces = subprocess.check_output(["/sbin/ifconfig"], text=True, timeout=2)
    addresses = re.findall(r"\binet (10\.55\.0\.\d+)\b", interfaces)
    address = next((ip for ip in addresses if ip != CAMERA_IP), None)
    if address is None:
        raise RuntimeError("Connect one EGO-CAM to the Mac with a USB data cable.")
    return address


def camera_jpegs(response, active):
    """Read EGO-CAM multipart JPEGs, whose parts have no Content-Length."""
    buffer = bytearray()
    synchronized = False
    scan_from = 0
    while active():
        chunk = response.read1(65536)
        if not chunk:
            raise RuntimeError("The EGO-CAM stream disconnected. Check the USB cable.")
        buffer.extend(chunk)
        if not synchronized:
            header = buffer.find(PART_HEADER)
            if header < 0:
                del buffer[:max(0, len(buffer) - len(PART_HEADER) + 1)]
                continue
            del buffer[:header + len(PART_HEADER)]
            synchronized = True

        end = buffer.find(PART_SEPARATOR, scan_from)
        while end >= 0:
            jpeg = bytes(buffer[:end])
            del buffer[:end + len(PART_SEPARATOR)]
            if jpeg.startswith(b"\xff\xd8") and jpeg.endswith(b"\xff\xd9"):
                yield jpeg
            end = buffer.find(PART_SEPARATOR)

        if len(buffer) > MAX_JPEG_BYTES:
            raise RuntimeError("The EGO-CAM returned an incomplete preview frame.")
        scan_from = max(0, len(buffer) - len(PART_SEPARATOR) + 1)


def preview_state(state, message, *, preview=None, left=(), right=()):
    return dict(state=state, message=message, preview=preview, left=list(left), right=list(right))


class TagPreview:
    def __init__(self):
        dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
        parameters = cv2.aruco.DetectorParameters()
        parameters.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        self.detector = cv2.aruco.ArucoDetector(dictionary, parameters)

    def detect(self, eye):
        corners, tag_ids, _ = self.detector.detectMarkers(eye)
        seen = [] if tag_ids is None else list(map(int, tag_ids.flat))
        tile = cv2.cvtColor(cv2.resize(eye, (768, 480), interpolation=cv2.INTER_AREA),
                            cv2.COLOR_GRAY2BGR)
        if seen:
            cv2.aruco.drawDetectedMarkers(tile, [quad * 0.4 for quad in corners], tag_ids,
                                          borderColor=(110, 239, 73))
        return tile, sorted(set(seen))

    def process(self, jpeg):
        native = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_GRAYSCALE)
        if native is None:
            raise RuntimeError("The EGO-CAM sent a preview frame that could not be decoded.")
        if native.shape != (1200, 4000):
            raise RuntimeError("This check needs the full 4000 × 1200 EGO-CAM stereo stream.")

        # The native stream is [160 px IMU barcode][right eye][left eye].
        left_tile, left = self.detect(native[:, 2080:4000])
        right_tile, right = self.detect(native[:, 160:2080])
        ok, encoded = cv2.imencode(".jpg", np.hstack((left_tile, right_tile)),
                                   [cv2.IMWRITE_JPEG_QUALITY, 78])
        if not ok:
            raise RuntimeError("Could not display the EGO-CAM preview.")
        preview = "data:image/jpeg;base64," + base64.b64encode(encoded).decode("ascii")
        return preview_state("live", "Camera connected.", preview=preview, left=left, right=right)


class CameraCheck:
    def __init__(self):
        self.preview = TagPreview()
        self.lock = threading.Lock()
        self.last_request = 0
        self.worker = None
        self.latest = preview_state("connecting", "Looking for the EGO-CAM over USB.")

    def requested(self):
        with self.lock:
            self.last_request = time.monotonic()
            if self.worker is None:
                self.latest = preview_state("connecting", "Looking for the EGO-CAM over USB.")
                self.worker = threading.Thread(target=self.run, daemon=True)
                self.worker.start()
            return self.latest

    def active(self):
        with self.lock:
            return time.monotonic() - self.last_request < PREVIEW_IDLE_TIMEOUT

    def publish(self, result):
        with self.lock:
            self.latest = result

    def read_camera(self):
        address = usb_address()
        conn = http.client.HTTPConnection(CAMERA_IP, timeout=3, source_address=(address, 0))
        token = os.environ.get("EGO_TAG_CHECK_BEARER_TOKEN")
        headers = {"Authorization": f"Bearer {token}"} if token else {}
        try:
            conn.request("GET", "/stream", headers=headers)
            with conn.getresponse() as response:
                if response.status in (401, 403):
                    raise RuntimeError("The EGO-CAM requires preview access. Check its camera settings.")
                if response.status != 200:
                    raise RuntimeError(f"The EGO-CAM preview returned HTTP {response.status}.")
                if not response.getheader("Content-Type", "").startswith("multipart/x-mixed-replace"):
                    raise RuntimeError("The camera did not return its stereo preview stream.")
                self.publish(preview_state("waiting", "Connected. Waiting for a stereo frame."))
                last_jpeg = next_preview = time.monotonic()

                def receiving():
                    if time.monotonic() - last_jpeg > 5:
                        raise RuntimeError("No fresh stereo frames. Reconnecting to the EGO-CAM.")
                    return self.active()

                for jpeg in camera_jpegs(response, receiving):
                    last_jpeg = time.monotonic()
                    if last_jpeg >= next_preview:
                        self.publish(self.preview.process(jpeg))
                        next_preview = last_jpeg + PREVIEW_INTERVAL
        finally:
            conn.close()

    def run(self):
        try:
            while self.active():
                try:
                    self.read_camera()
                except RuntimeError as error:
                    self.publish(preview_state("unavailable", str(error)))
                except (OSError, subprocess.SubprocessError, http.client.HTTPException, cv2.error):
                    self.publish(preview_state(
                        "unavailable", "Cannot read the EGO-CAM preview. Check the USB connection."))
                if self.active():
                    time.sleep(1)
        finally:
            with self.lock:
                self.worker = None
                self.latest = preview_state("connecting", "Looking for the EGO-CAM over USB.")


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def valid_host(self):
        host = self.headers.get("Host")
        port = self.server.server_port
        return host in (f"127.0.0.1:{port}", f"localhost:{port}")

    def reply(self, payload, content_type):
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy",
                         "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; "
                         "img-src data:; connect-src 'self'; frame-ancestors 'none'")
        self.end_headers()
        try:
            self.wfile.write(payload)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def do_GET(self):
        if not self.valid_host():
            return self.send_error(403)
        if self.path != "/":
            return self.send_error(404)
        self.reply(PAGE.read_bytes(), "text/html; charset=utf-8")

    def do_POST(self):
        if not self.valid_host() or self.headers.get("Origin") != f"http://{self.headers.get('Host')}":
            return self.send_error(403)
        if self.path != "/frame":
            return self.send_error(404)
        self.reply(json.dumps(self.server.camera.requested()).encode(), "application/json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8776)
    args = parser.parse_args()
    cv2.setNumThreads(2)
    with ThreadingHTTPServer(("127.0.0.1", args.port), Handler) as server:
        server.camera = CameraCheck()
        print(f"Camera tag check: http://127.0.0.1:{server.server_port}", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
