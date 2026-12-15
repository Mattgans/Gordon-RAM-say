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


class WindowFrameObserver:
    """Collect frame continuity, motion stability, and pan-egg cues for sliding-window scoring."""

    def __init__(self):
        self.previous_gray = None
        self.previous_hist = None

    def observe(self, timestamp, frame):
        """Extract continuity and candidate egg-in-pan cues from one sampled BGR frame."""
        import cv2
        import numpy as np

        height, width = frame.shape[:2]
        center = frame[height // 5 : height * 4 // 5, width // 12 : width * 11 // 12]
        if center.size == 0:
            return {
                "timestamp": timestamp,
                "gray_corr": 1.0,
                "hist_corr": 1.0,
                "stability": 1.0,
                "candidates": [],
            }

        resized = cv2.resize(center, (160, 192), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY).astype(np.float32)
        hsv = cv2.cvtColor(resized, cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([hsv], [0, 1], None, [16, 8], [0, 180, 0, 256])
        cv2.normalize(hist, hist)

        if self.previous_gray is not None:
            a = gray - gray.mean()
            b = self.previous_gray - self.previous_gray.mean()
            denom = float(np.linalg.norm(a) * np.linalg.norm(b))
            gray_corr = float((a * b).sum() / denom) if denom > 1e-6 else 1.0
            hist_corr = float(cv2.compareHist(hist, self.previous_hist, cv2.HISTCMP_CORREL))
            _, stability = cv2.phaseCorrelate(self.previous_gray, gray)
        else:
            gray_corr = hist_corr = stability = 1.0
        self.previous_gray = gray
        self.previous_hist = hist

        candidates = _window_egg_candidates(hsv, cv2)
        return {
            "timestamp": timestamp,
            "gray_corr": gray_corr,
            "hist_corr": hist_corr,
            "stability": float(stability),
            "candidates": candidates,
        }


def _window_egg_candidates(hsv, cv2):
    yolk_mask = cv2.inRange(hsv, (10, 95, 105), (36, 255, 255))
    num_labels, _, stats, centroids = cv2.connectedComponentsWithStats(yolk_mask)
    crop_h, crop_w = hsv.shape[:2]
    candidates = []
    for idx in range(1, num_labels):
        x, y, box_w, box_h, area = stats[idx]
        area_fraction = area / yolk_mask.size
        cx = float(centroids[idx][0] / crop_w)
        cy = float(centroids[idx][1] / crop_h)
        if not (0.004 <= area_fraction <= 0.14 and area >= 0.35 * box_w * box_h):
            continue
        if not (0.08 <= cx <= 0.92 and 0.10 <= cy <= 0.90):
            continue

        padding = max(box_w, box_h)
        patch = hsv[
            max(0, y - padding) : y + box_h + padding,
            max(0, x - padding) : x + box_w + padding,
        ]
        psat, pval = patch[:, :, 1], patch[:, :, 2]
        white_fraction = float(((psat < 100) & (pval > 155)).mean())
        soft_white = float(((psat < 110) & (pval > 130)).mean())
        local_dark = float((pval < 85).mean())

        # Wider cookware ring recovers close-ups where cooked egg white fills the inner box.
        outer = padding * 2
        ring = hsv[
            max(0, y - outer) : y + box_h + outer,
            max(0, x - outer) : x + box_w + outer,
        ]
        ring_dark = float((ring[:, :, 2] < 85).mean())

        # Strong cue: egg white against a dark local pan, or dense white filling the
        # inner crop surrounded by dark cookware in the wider ring (not a bare plate/toast).
        in_dark_pan = local_dark >= 0.20 or (white_fraction >= 0.35 and ring_dark >= 0.20)
        strong = (0.10 <= white_fraction <= 0.65) and in_dark_pan
        weak = strong or (
            soft_white >= 0.08
            and white_fraction <= 0.72
            and (local_dark >= 0.15 or (soft_white >= 0.30 and ring_dark >= 0.18))
        )
        if weak:
            candidates.append({
                "cx": cx,
                "cy": cy,
                "strong": strong,
                "ring_dark": ring_dark,
            })
    return candidates


def _nearest_yolk_displacement(prev_candidates, curr_candidates):
    if not prev_candidates or not curr_candidates:
        return None
    return min(
        ((c1["cx"] - c0["cx"]) ** 2 + (c1["cy"] - c0["cy"]) ** 2) ** 0.5
        for c1 in curr_candidates
        for c0 in prev_candidates
    )


def _find_transition_breaks(observations, hard_cut, has_strong, has_weak, max_dark):
    """Detect shot cuts paired with sustained camera disruption unless both sides are dark-pan cooking."""
    n = len(observations)
    breaks = [False] * n
    for i in range(2, n):
        if not hard_cut[i]:
            continue
        t_i = observations[i]["timestamp"]
        window_frames = [
            k for k in range(1, n)
            if t_i - 0.6 <= observations[k]["timestamp"] <= t_i + 1.1
        ]
        unstable = sum(1 for k in window_frames if observations[k]["stability"] < 0.25)
        if unstable < max(2, (len(window_frames) * 3 + 3) // 4):
            continue
        pre = [k for k in range(i) if observations[k]["timestamp"] >= t_i - 2.1]
        post = [k for k in range(i, n) if observations[k]["timestamp"] <= t_i + 2.0]
        pre_strong = sum(1 for k in pre if has_strong[k])
        post_strong = sum(1 for k in post if has_strong[k])
        pre_darks = [max_dark[k] for k in pre if has_weak[k]]
        post_darks = [max_dark[k] for k in post if has_weak[k]]
        pre_dark = sum(pre_darks) / len(pre_darks) if pre_darks else 0.0
        post_dark = sum(post_darks) / len(post_darks) if post_darks else 0.0
        if pre_strong < max(2, (len(pre) * 2) // 3) or post_strong < max(2, (len(post) * 2) // 3) or min(pre_dark, post_dark) < 0.55:
            breaks[i] = True
    return breaks


def window_frying_spans(observations, *, window_seconds=3.0, minimum_seconds=2.5):
    """Score multi-second sliding windows to suppress montage cuts and unstable transitions."""
    n = len(observations)
    if n < 3:
        return
    half_w = window_seconds / 2.0

    hard_cut = [False] * n
    has_strong = [False] * n
    has_weak = [False] * n
    max_dark = [0.0] * n
    for i, obs in enumerate(observations):
        if i > 0:
            gc, hc = obs["gray_corr"], obs["hist_corr"]
            hard_cut[i] = (gc < 0.22) or (gc < 0.40 and hc < 0.72)
        cands = obs["candidates"]
        has_weak[i] = bool(cands)
        has_strong[i] = any(c["strong"] for c in cands)
        if cands:
            max_dark[i] = max(c["ring_dark"] for c in cands)

    nn_disp = [None] * n
    for i in range(1, n):
        if not hard_cut[i]:
            nn_disp[i] = _nearest_yolk_displacement(
                observations[i - 1]["candidates"], observations[i]["candidates"],
            )

    transition_break = _find_transition_breaks(observations, hard_cut, has_strong, has_weak, max_dark)

    win_active = [False] * n
    for i in range(n):
        t_i = observations[i]["timestamp"]
        lo = i
        while lo > 0 and not transition_break[lo] and observations[lo - 1]["timestamp"] >= t_i - half_w:
            lo -= 1
        hi = i + 1
        while hi < n and not transition_break[hi] and observations[hi]["timestamp"] <= t_i + half_w:
            hi += 1
        w_len = hi - lo
        if w_len < 3:
            continue
        weak_frac = sum(1 for k in range(lo, hi) if has_weak[k]) / w_len
        strong_frac = sum(1 for k in range(lo, hi) if has_strong[k]) / w_len
        cuts = sum(1 for k in range(lo + 1, hi) if hard_cut[k])
        disps = sorted(nn_disp[k] for k in range(lo + 1, hi) if nn_disp[k] is not None)
        med_disp = disps[len(disps) // 2] if disps else 0.25
        p75_disp = disps[(len(disps) * 3) // 4] if disps else 0.25
        darks = sorted(max_dark[k] for k in range(lo, hi) if has_weak[k])
        med_dark = darks[len(darks) // 2] if darks else 0.0
        mean_stab = sum(observations[k]["stability"] for k in range(lo, hi)) / w_len

        if cuts <= 1 and weak_frac >= 0.65 and strong_frac >= 0.45 and med_disp <= 0.14 and p75_disp <= 0.22:
            if not (cuts >= 1 and mean_stab < 0.25 and w_len <= 5):
                win_active[i] = True
        elif cuts <= 2 and strong_frac >= 0.75 and med_dark >= 0.35 and med_disp <= 0.14:
            win_active[i] = True

    spans = []
    start = None
    for i in range(n):
        if transition_break[i] and start is not None:
            spans.append([start, i - 1])
            start = None
        if win_active[i] and start is None:
            start = i
        elif not win_active[i] and start is not None:
            spans.append([start, i - 1])
            start = None
    if start is not None:
        spans.append([start, n - 1])

    merged = []
    for sp in spans:
        if not merged:
            merged.append(sp)
            continue
        prev = merged[-1]
        gap = observations[sp[0]]["timestamp"] - observations[prev[1]]["timestamp"]
        has_break = any(transition_break[k] for k in range(prev[1] + 1, sp[0] + 1))
        mid = range(prev[1] + 1, sp[0])
        mid_weak = sum(1 for k in mid if has_weak[k]) / max(1, len(mid))
        if not has_break and gap <= 2.0 and mid_weak >= 0.40:
            prev[1] = sp[1]
        else:
            merged.append(sp)

    for s, e in merged:
        started_at_break = transition_break[s]
        if started_at_break:
            while s < e and observations[s]["stability"] < 0.25:
                s += 1
        elif s > 0 and not hard_cut[s] and has_strong[s - 1]:
            s -= 1
        if e + 1 < n and not hard_cut[e + 1] and not transition_break[e + 1] and has_strong[e + 1]:
            e += 1
        dur_s = observations[e]["timestamp"] - observations[s]["timestamp"]
        min_req = max(minimum_seconds, 3.0) if started_at_break else minimum_seconds
        if dur_s < min_req:
            continue
        cuts_adj = sum(1 for k in range(max(1, s - 2), min(n, e + 3)) if hard_cut[k])
        mean_stab = sum(observations[k]["stability"] for k in range(s, e + 1)) / (e - s + 1)
        if dur_s <= 4.5 and cuts_adj >= 2 and mean_stab < 0.48:
            continue
        yield _frying_event(observations[s]["timestamp"], observations[e]["timestamp"])
