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


def looks_like_egg_in_pan(frame):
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
        if 0.10 <= white_fraction <= 0.55 and dark_fraction >= 0.25:
            return True
    return False


def frying_spans(timestamps, cuts=(), *, minimum_seconds=2):
    """Group positive observations within a shot, bridging gaps up to three seconds."""
    for start, end, count in _observation_groups(timestamps, cuts):
        if count >= 3 and end - start >= minimum_seconds:
            yield {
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
