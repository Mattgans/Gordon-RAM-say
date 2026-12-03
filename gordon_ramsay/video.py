"""Sample timestamped frames from a short, constant-frame-rate video."""

import argparse
import json
from contextlib import contextmanager
from math import isfinite
from pathlib import Path


@contextmanager
def sampled_video(path, interval_seconds=0.5):
    """Open a video and yield its duration and a streaming frame iterator."""
    if not isfinite(interval_seconds) or interval_seconds <= 0:
        raise ValueError("Sampling interval must be finite and positive")

    import cv2

    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            raise ValueError(f"Cannot open video: {path}")
        fps = capture.get(cv2.CAP_PROP_FPS)
        count = capture.get(cv2.CAP_PROP_FRAME_COUNT)
        if not (isfinite(fps) and isfinite(count) and fps > 0 and count >= 1):
            raise ValueError("Video needs valid frame-rate and frame-count metadata")
        if count / fps >= 60:
            raise ValueError("Expected a cooking clip shorter than 60 seconds")

        yield count / fps, _read_samples(capture, fps, int(count), interval_seconds)
    finally:
        capture.release()


def _read_samples(capture, fps, count, interval_seconds):
    sample_index = 0
    for index in range(count):
        if not capture.grab():
            raise ValueError(f"Cannot read frame {index}")
        if (index + 0.5) / fps < sample_index * interval_seconds:
            continue
        ok, frame = capture.retrieve()
        if not ok:
            raise ValueError(f"Cannot decode frame {index}")
        yield index / fps, frame
        sample_index += 1


def sample_frames(path, interval_seconds=0.5):
    """Yield (timestamp in seconds, BGR image) pairs in decode order."""
    with sampled_video(path, interval_seconds) as (_, frames):
        yield from frames


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("--interval-seconds", type=float, default=0.5)
    args = parser.parse_args()
    try:
        timestamps = [seconds for seconds, _ in sample_frames(args.video, args.interval_seconds)]
    except (ImportError, ValueError) as error:
        parser.exit(1, f"Video sampling failed: {error}\n")
    print(json.dumps({"sample_timestamps_seconds": timestamps}, indent=2))


if __name__ == "__main__":
    main()
