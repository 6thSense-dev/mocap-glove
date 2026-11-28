"""Replay saved iPhone RGB-D frames through the optical glove tracker."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from io import BytesIO
import json
from pathlib import Path
import re
from threading import Condition
import time
from zipfile import BadZipFile, ZipFile

import cv2
import numpy as np

from coil_clip import ClipCoils, TARGETS
from glove_photo_reference import GlovePhotoReference
from glove_video_assist import VideoReceiverAssist
from independent_receiver_detection import IndependentReceiverDetector
from iphone_coil_geometry import FINGERS, separation
from iphone_depth import DepthFrame, _align_depth
from receiver_photo_anchor import ReceiverPhotoAnchor
from receiver_photo_model import ReceiverPhotoModel
from receiver_recognition import ReceiverRecognition
from tapnext_glove_backend import BootsTapirBackend


ASSETS = Path.home() / "Library/Application Support/Mocap Glove"
FRAME_NAME = re.compile(r"([0-9]{5})\.(jpg|npz)\Z")


def _optional_pair(payload, name):
    array = payload.get(name, np.empty(0))
    if not array.size:
        return None
    x, y = array.reshape(2)
    if not np.isfinite((x, y)).all():
        raise ValueError(f"invalid {name}")
    return float(x), float(y)


def _decode(archive, ordinal):
    jpeg = archive.read(f"{ordinal}.jpg")
    bgr = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if bgr is None:
        raise ValueError("invalid JPEG")
    with np.load(BytesIO(archive.read(f"{ordinal}.npz")), allow_pickle=False) as payload:
        stamp = float(payload["received_at"].item())
        if not np.isfinite(stamp):
            raise ValueError("invalid received_at")
        table = payload.get("distortion", np.empty(0))
        correction = None
        if table.size:
            center = _optional_pair(payload, "distortion_center")
            reference = _optional_pair(payload, "reference_size")
            if (center is None or reference is None or not np.isfinite(table).all() or table.size < 2
                    or not all(0 <= value < limit for value, limit in zip(center, reference))):
                raise ValueError("invalid lens correction")
            correction = dict(center=center, reference_width=reference[0], reference_height=reference[1],
                              table=table.ravel().tolist())
        return _align_depth(DepthFrame(
            rgb=cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), depth_m=payload["depth_m"], K=payload["K"].reshape(3, 3),
            confidence=payload.get("confidence"), received_at=stamp, lens_correction=correction,
            color_jpeg=jpeg, capture_window=_optional_pair(payload, "capture_window"),
        ))


def _frames(folder, expected_count):
    with ZipFile(folder / "frames.zip") as archive:
        names = [match.groups() for name in archive.namelist() if (match := FRAME_NAME.fullmatch(name))]
        ids = sorted(ordinal for ordinal, suffix in names if suffix == "jpg")
        if (not ids or len(ids) != len(set(ids)) or len(names) != 2 * len(ids)
                or ids != sorted(ordinal for ordinal, suffix in names if suffix == "npz")
                or expected_count is not None and len(ids) != expected_count):
            raise ValueError("frames.zip does not contain the expected JPEG and depth pairs")
        previous = float("-inf")
        for ordinal in ids:
            try:
                frame = _decode(archive, ordinal)
                if frame.received_at <= previous:
                    raise ValueError("frame timestamps must increase")
            except (KeyError, TypeError, ValueError, RuntimeError, cv2.error) as error:
                raise ValueError(f"frame {ordinal}: {error}") from error
            previous = frame.received_at
            yield int(ordinal), frame


def _sample(clip, frame, hand):
    started = time.monotonic()
    matches = clip.process(frame, {}, hand)
    elapsed = time.monotonic() - started
    premo = matches.get(0)
    origin = premo.point_mm if premo is not None else None
    points = {}
    for port, match in sorted(matches.items()):
        point = match.point_mm
        points[port] = dict(x=round(float(match.x), 6), y=round(float(match.y), 6),
                            point_mm=None if point is None else np.asarray(point).round(3).tolist())
        if port in FINGERS:
            distance = separation(origin, point)
            points[port]["distance_mm"] = None if distance is None else round(distance, 3)
    return dict(scan=clip.status(hand)["state"], processing_ms=round(elapsed * 1000, 2), points=points)


def _paced_replay(frames, clip, hand):
    """Offer frames on their original cadence and keep the newest frame while busy."""
    condition = Condition()
    pending = None
    finished = False
    timeline = []

    def consume():
        nonlocal pending
        while True:
            with condition:
                condition.wait_for(lambda: pending is not None or finished)
                if pending is None:
                    return
                row, frame = pending
                pending = None
            row.update(_sample(clip, frame, hand))

    with ThreadPoolExecutor(max_workers=1) as worker:
        work = worker.submit(consume)
        start = origin = None
        try:
            for ordinal, frame in frames:
                if work.done():
                    work.result()
                if origin is None:
                    start, origin = time.monotonic(), frame.received_at
                seconds = frame.received_at - origin
                remaining = start + seconds - time.monotonic()
                if remaining > 0:
                    time.sleep(remaining)
                row = dict(frame=ordinal, seconds=round(seconds, 6), processed=False)
                timeline.append(row)
                with condition:
                    pending = row, frame
                    condition.notify()
        finally:
            with condition:
                finished = True
                condition.notify()
        work.result()
    for row in timeline:
        row["processed"] = "points" in row
    return timeline


def _all_frames_replay(frames, clip, hand):
    timeline = []
    origin = None
    for ordinal, frame in frames:
        if origin is None:
            origin = frame.received_at
        timeline.append(dict(frame=ordinal, seconds=round(frame.received_at - origin, 6), processed=True,
                             **_sample(clip, frame, hand)))
    return timeline


def _counts(timeline):
    fingers = set(FINGERS)
    rows = [row["points"] for row in timeline if row["processed"]]
    return dict(
        offered=len(timeline), processed=len(rows),
        all_five_seen=sum(fingers <= points.keys() for points in rows),
        all_five_with_depth=sum(all(points.get(port, {}).get("point_mm") is not None for port in fingers)
                                for points in rows),
        all_five_distances=sum(all(points.get(port, {}).get("distance_mm") is not None for port in fingers)
                               for points in rows),
        ports={label: dict(seen=sum(port in points for points in rows),
                           with_depth=sum(points.get(port, {}).get("point_mm") is not None for points in rows))
               for port, label in TARGETS.items()},
    )


def _replay(folder, frame_count, assets, hand, variant, all_frames):
    gallery = assets / "glove-photo-references"
    receivers = ReceiverPhotoModel(gallery)
    photos = GlovePhotoReference(gallery)
    if not photos.ready or receivers._load() is None:
        raise RuntimeError(f"Could not load the prototype photo models in {gallery}")
    receivers.prewarm()
    video = VideoReceiverAssist(BootsTapirBackend(assets / "bootstapir-runtime"))
    recognition = None
    if variant == "current":
        detector = IndependentReceiverDetector(gallery, receivers)
        if detector._load() is None:
            raise RuntimeError(f"Could not load the independent receiver model in {gallery}")
        detector.prewarm()
        recognition = ReceiverRecognition(detector)
    clip = ClipCoils(photos=photos, receivers=receivers, anchor=ReceiverPhotoAnchor(gallery),
                     video=video, recognition=recognition)
    clip.start(hand)
    process = _all_frames_replay if all_frames else _paced_replay
    try:
        timeline = process(_frames(folder, frame_count), clip, hand)
        return timeline, clip.status(hand)["state"], clip.mode(hand), video.available()
    finally:
        # Let each run finish its queued work before starting another variant.
        clip.cancel()
        clip._training_queue.shutdown(wait=True, cancel_futures=True)
        video._worker.shutdown(wait=True, cancel_futures=True)


def _report(timeline, warmup, last_state, mode, video):
    first_done = next((row["seconds"] for row in timeline if row.get("scan") == "done"), None)
    first_all_five = next((row["seconds"] for row in timeline if FINGERS.keys() <= row.get("points", {}).keys()), None)
    motion = [row for row in timeline if row["seconds"] >= warmup]
    return dict(
        scan_end_state=last_state, tracker_mode=mode, video_available=video,
        first_scan_done_seconds=first_done, first_all_five_seen_seconds=first_all_five,
        capture_seconds=timeline[-1]["seconds"], warmup_seconds=warmup,
        all=_counts(timeline), warmup=_counts([row for row in timeline if row["seconds"] < warmup]),
        motion=_counts(motion),
        motion_after_setup=_counts([row for row in motion if first_done is not None and row["seconds"] >= first_done]),
        frames=timeline,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="Recording folder containing recording.json and frames.zip")
    parser.add_argument("--assets", type=Path, default=ASSETS, help="Folder containing the glove reference models")
    parser.add_argument("--hand", choices=("left", "right"), default="right")
    parser.add_argument("--variant", choices=("both", "baseline", "current"), default="both")
    parser.add_argument("--warmup-seconds", type=float, help="Override the recorded warmup duration")
    parser.add_argument("--all-frames", action="store_true", help="Process every frame without pacing; asynchronous results can differ")
    parser.add_argument("--output", type=Path, help="Path for the per-frame JSON report")
    args = parser.parse_args()
    variants = ("baseline", "current") if args.variant == "both" else (args.variant,)
    cv2.setNumThreads(2)
    try:
        metadata = json.loads((args.folder / "recording.json").read_text())
        if metadata.get("format_version") != 1:
            raise ValueError("unsupported recording version")
        warmup = args.warmup_seconds if args.warmup_seconds is not None else metadata.get("warmup_seconds")
        if warmup is not None and not (np.isfinite(warmup) and warmup >= 0):
            raise ValueError("warmup seconds must be finite and nonnegative")
        report = dict(recording=metadata, hand=args.hand, timing="all-frames" if args.all_frames else "recorded-cadence",
                      note="These counts describe tracker output coverage. The recording has no labelled positions.", variants={})
        for variant in variants:
            print(f"Replaying {variant}…", flush=True)
            timeline, scan, mode, video = _replay(args.folder, metadata.get("frame_count"), args.assets,
                                                 args.hand, variant, args.all_frames)
            split = timeline[-1]["seconds"] / 2 if warmup is None else warmup
            result = _report(timeline, split, scan, mode, video)
            report["variants"][variant] = result
            for section in ("all", "motion", "motion_after_setup"):
                counts = result[section]
                print(f"  {section}: {counts['processed']}/{counts['offered']} frames processed, "
                      f"all five seen on {counts['all_five_seen']}, with depth on {counts['all_five_with_depth']}, "
                      f"with transmitter distances on {counts['all_five_distances']}", flush=True)
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        out = args.output or args.folder / f"replay-{timestamp}.json"
        out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    except (OSError, BadZipFile, TypeError, ValueError, RuntimeError) as error:
        parser.exit(1, f"Replay failed: {error}\n")
    print(f"Report saved to {out.resolve()}")


if __name__ == "__main__":
    main()
