"""Render a silent side-by-side comparison from out-of-fold predictions."""

from pathlib import Path

import av
import cv2
import numpy as np

from .localize import OUTPUT, dataset, read
from .video import sampled_video


CASES = [
    ("three_levels_fried_eggs", "Three demonstrations", 20, 38),
    ("garlic_basil_spaghetti", "Tomatoes in a pan", 3, 13),
    ("over_medium_egg", "Over-medium egg", 0, 14),
]


def render():
    timelines = read(OUTPUT / "timelines.json")
    paths = {Path(ref).stem: item["video"] for ref, item in dataset().items()}
    with av.open(str(OUTPUT / "frying-demo.mp4"), "w") as output:
        stream = output.add_stream("libx264", rate=10)
        stream.width, stream.height, stream.pix_fmt = 1280, 720, "yuv420p"
        for name, title, start, end in CASES:
            with sampled_video(paths[name], 0.1) as (_, frames):
                for timestamp, frame in frames:
                    if timestamp < start:
                        continue
                    if timestamp >= end:
                        break
                    canvas = np.full((720, 1280, 3), (39, 29, 22), np.uint8)
                    h, w = frame.shape[:2]
                    scale = min(430 / w, 720 / h)
                    w, h = round(w * scale), round(h * scale)
                    x, y = (430 - w) // 2, (720 - h) // 2
                    canvas[y:y+h, x:x+w] = cv2.resize(frame, (w, h))

                    def label(text, x, y, size=0.8):
                        cv2.putText(canvas, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX,
                                    size, (240, 245, 247), 2, cv2.LINE_AA)

                    def position(t):
                        return round(485 + 735 * (t - start) / (end - start))

                    label("Gordon RAMsay   /   Frying detection", 485, 82)
                    label(title, 485, 156, 1.15)
                    label(f"Source time  {timestamp:.1f} s", 485, 204)
                    for i, (key, caption, color) in enumerate([
                        ("reference", "Reference", (222, 207, 194)),
                        ("temporal", "Temporal color", (87, 156, 243)),
                        ("fixed_cost", "Learned model + fixed cost", (166, 209, 80)),
                    ]):
                        top = 300 + 122 * i
                        label(caption, 485, top - 18)
                        cv2.rectangle(canvas, (485, top), (1220, top + 30), (80, 65, 54), -1)
                        for event in timelines[name][key]:
                            a = max(start, event["start_seconds"])
                            b = min(end, event["end_seconds"])
                            if a < b:
                                cv2.rectangle(canvas, (position(a), top), (position(b), top + 30), color, -1)
                        cv2.line(canvas, (position(timestamp), top - 6),
                                 (position(timestamp), top + 36), (255, 255, 255), 4)
                    label(f"{start} s", 485, 620)
                    label(f"{end} s", 1150, 620)
                    label("Colored intervals indicate active frying.", 485, 677, 0.65)
                    for packet in stream.encode(av.VideoFrame.from_ndarray(canvas, format="bgr24")):
                        output.mux(packet)
        for packet in stream.encode():
            output.mux(packet)


if __name__ == "__main__":
    render()
