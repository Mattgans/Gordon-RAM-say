"""Color and persistence baseline for an egg frying yolk-side up."""

from bisect import bisect_right


class ShotDetector:
    """Flag large brightness changes between consecutive sampled frames."""

    def __init__(self):
        self.previous = None

    def observe(self, frame):
        import cv2

        thumbnail = cv2.resize(frame, (64, 64), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(thumbnail, cv2.COLOR_BGR2GRAY)
        previous, self.previous = self.previous, gray
        return previous is not None and cv2.mean(cv2.absdiff(previous, gray))[0] >= 55


def egg_pan_cues(frame):
    """Check for a yolk surrounded by white and a dark background."""
    import cv2

    height, width = frame.shape[:2]
    center = frame[height // 5 : height * 4 // 5, width // 12 : width * 11 // 12]
    if center.size == 0:
        return False
    resized = cv2.resize(center, (160, 192), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(resized, cv2.COLOR_BGR2HSV)
    yolk_mask = cv2.inRange(hsv, (12, 105, 115), (36, 255, 255))
    _, _, components, _ = cv2.connectedComponentsWithStats(yolk_mask)
    for x, y, box_width, box_height, area in components[1:]:
        area_fraction = area / yolk_mask.size
        if not 0.005 <= area_fraction <= 0.12 or area < 0.4 * box_width * box_height:
            continue
        padding = max(box_width, box_height)
        patch = hsv[max(0, y - padding) : y + box_height + padding,
                    max(0, x - padding) : x + box_width + padding]
        saturation, brightness = patch[:, :, 1], patch[:, :, 2]
        white_fraction = ((saturation < 100) & (brightness > 155)).mean()
        dark_fraction = (brightness < 80).mean()
        if white_fraction <= 0.55:
            yield white_fraction, dark_fraction, (brightness < 110).mean()


def looks_like_egg_in_pan(frame):
    """Apply the original color thresholds."""
    return any(white >= 0.10 and dark >= 0.25 for white, dark, _ in egg_pan_cues(frame))


def temporal_frame_evidence(frame):
    """Return clear and weak visual evidence for temporal grouping."""
    cues = list(egg_pan_cues(frame))
    clear = any(white >= 0.10 and dark >= 0.25 for white, dark, _ in cues)
    weak = clear or any(white >= 0.05 and shaded >= 0.25 for white, _, shaded in cues)
    return clear, weak


def frying_spans(timestamps, cuts=(), *, minimum_seconds=2):
    """Group positive observations within a shot, bridging gaps up to three seconds."""
    for start, end, count in _observation_groups(timestamps, cuts):
        if count >= 3 and end - start >= minimum_seconds:
            yield _frying_event(start, end)


def temporal_frying_spans(candidates, anchors):
    """Use a weaker white cue near a span supported by repeated clear detections."""
    for start, end, count in _observation_groups(candidates, ()):
        support = [t for t in anchors if start <= t <= end]
        if count >= 3 and len(support) >= 2:
            start = max(start, support[0] - 2)
            end = min(end, support[-1] + 2)
            if end - start >= 2:
                yield _frying_event(start, end)


def _frying_event(start, end):
    return {
        "kind": "action",
        "label": "Fry the egg",
        "action_id": "fry",
        "source": "visual",
        "start_seconds": start,
        "end_seconds": end,
    }


def _observation_groups(timestamps, cuts):
    start = end = None
    count = 0
    previous_shot = None
    for timestamp in timestamps:
        shot = bisect_right(cuts, timestamp)
        if end is None or timestamp - end > 3 or shot != previous_shot:
            if end is not None:
                yield start, end, count
            start = timestamp
            count = 0
        end = timestamp
        count += 1
        previous_shot = shot
    if end is not None:
        yield start, end, count
