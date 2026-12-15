"""Render the localization comparison as report figures."""

import csv
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

from .localize import OUTPUT, dataset, read


METHODS = {
    "color": "Color",
    "temporal": "Temporal color",
    "zero_shot": "CLIP prompts",
    "semantic": "Learned CLIP scores",
    "color_semantic": "+ color",
    "motion": "+ motion",
    "fixed_cost": "+ fixed transition cost",
    "adaptive": "+ cut-aware cost",
}


def save(figure, name):
    figure.savefig(OUTPUT / f"{name}.pdf", bbox_inches="tight")
    figure.savefig(OUTPUT / f"{name}.png", dpi=180, bbox_inches="tight")
    plt.close(figure)


def compare():
    with (OUTPUT / "clips.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    values = []
    for method in METHODS:
        subset = [row for row in rows if row["method"] == method]
        def total(key):
            return sum(float(row[key]) for row in subset)
        values.append([2 * total("tp") / (2 * total("tp") + total("fp") + total("fn")),
                       total("iou_sum") / total("actual"),
                       2 * total("matches") / (total("predicted") + total("actual"))])
    figure, axes = plt.subplots(1, 3, figsize=(10, 3.7), sharey=True, layout="constrained")
    for axis, column, title in zip(axes, np.array(values).T,
                                    ["Frame F1", "Mean best IoU", "Segment F1 at IoU ≥ 0.5"]):
        bars = axis.barh(list(METHODS.values()), column, height=0.64,
                         color=["#64798b"] * 3 + ["#087e76"] * 5)
        axis.bar_label(bars, fmt="%.2f", padding=3, fontsize=9)
        axis.set(xlim=(0, 1.08), xticks=[0, 0.5, 1], title=title)
        axis.spines[:].set_visible(False)
        axis.tick_params(length=0)
    axes[0].invert_yaxis()
    save(figure, "ablation")


def timelines():
    data = read(OUTPUT / "timelines.json")
    videos = {Path(ref).stem: item["video"] for ref, item in dataset().items()}
    examples = [
        ("over_medium_egg", "Over-medium egg", 8),
        ("three_levels_fried_eggs", "Three demonstrations", 30),
        ("garlic_basil_spaghetti", "Spaghetti with tomatoes", 9),
    ]
    figure, axes = plt.subplots(3, 2, figsize=(10, 6.8), width_ratios=[1, 5], layout="constrained")
    for (image, chart), (name, title, second) in zip(axes, examples):
        capture = cv2.VideoCapture(videos[name])
        try:
            capture.set(cv2.CAP_PROP_POS_MSEC, second * 1000)
            ok, frame = capture.read()
            if not ok:
                raise ValueError(f"Could not sample {name}")
            image.imshow(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        finally:
            capture.release()
        image.axis("off")
        with np.load(OUTPUT / f"{name}.npz") as cache:
            duration = float(cache["duration"])
        for y, (key, color) in enumerate([("adaptive", "#735599"), ("fixed_cost", "#087e76"),
                                          ("temporal", "#bb5726"),
                                          ("reference", "#24364a")]):
            for event in data[name][key]:
                start = event["start_seconds"]
                chart.barh(y, event["end_seconds"] - start, left=start, height=0.55, color=color)
        chart.set(yticks=[0, 1, 2, 3], yticklabels=["Cut-aware", "Fixed cost", "Temporal color", "Reference"],
                  ylim=(-0.6, 3.6), xlim=(0, duration), xlabel="Clip time (s)")
        chart.set_title(f"{title}   ·   frame at {second} s", loc="left")
        chart.axvline(second, color="#667788", linestyle="--", linewidth=1)
        chart.spines[["top", "right", "left"]].set_visible(False)
        chart.tick_params(axis="y", length=0)
    save(figure, "timelines")


if __name__ == "__main__":
    compare()
    timelines()
