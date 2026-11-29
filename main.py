"""Vibration series classifier: label the trend and locate its onset.

Approach: split off inactive (floor) readings, drop one-off glitches, then
test in order for a spike that recovers, a step, or a sustained rise. A
change is only reported when enough clean readings bracket the onset, so a
late, thin tail of elevated readings is reported as insufficient data.

Standard library only; deterministic (no randomness, no wall-clock, no
network); every step is a plain function of the input arrays.
"""

import bisect
import json
import math
import os
import statistics as stats
import sys

LABELS = {
    "sustained_rise",
    "step_stable",
    "spike_recovery",
    "no_change",
    "insufficient_data",
}


def median_of(values):
    return stats.median(values)


def split_floor(values):
    """Mark each reading active or floor.

    Find the widest gap in log10 space below the overall median. It only
    counts as a floor split when the gap is at least 0.15 dex and the lower
    group's median is tiny in absolute terms (<= 0.25) or relative to the
    upper group (<= 8% of it). Otherwise every reading is active.
    """
    count = len(values)
    if count == 0:
        return [False] * count
    log_vals = sorted(math.log10(v) for v in values)
    overall = median_of(values)
    widest, cut = 0.0, -1
    for j in range(count - 1):
        if 10 ** log_vals[j + 1] >= overall:
            continue
        gap = log_vals[j + 1] - log_vals[j]
        if gap > widest:
            widest, cut = gap, j
    if cut < 0 or widest < 0.15:
        return [True] * count
    low_group = [10 ** x for x in log_vals[:cut + 1]]
    high_group = [10 ** x for x in log_vals[cut + 1:]]
    low_med, high_med = median_of(low_group), median_of(high_group)
    if low_med <= 0.25 or low_med <= 0.08 * high_med:
        edge = 10 ** log_vals[cut + 1]
        return [v >= edge for v in values]
    return [True] * count


def mark_glitches(values, active):
    """Flag a reading that sits far from its active neighbours.

    A reading is a glitch when it is more than 3x, or less than a third of,
    the median of up to four neighbouring active readings.
    """
    live = [i for i in range(len(values)) if active[i]]
    bad = [False] * len(values)
    for pos, i in enumerate(live):
        near = [
            values[live[q]]
            for q in (pos - 2, pos - 1, pos + 1, pos + 2)
            if 0 <= q < len(live)
        ]
        if len(near) < 2:
            continue
        centre = median_of(near)
        if values[i] > 3 * centre or values[i] < centre / 3:
            bad[i] = True
    return bad


def smooth_median(series, width=7):
    """Centre-weighted rolling median; edges use the window that exists."""
    total = len(series)
    half = width // 2
    out = []
    for i in range(total):
        start = max(0, i - half)
        stop = min(total, i + half + 1)
        out.append(median_of(series[start:stop]))
    return out


def thin_series(times, series, cap=500):
    """Evenly thin a long series to at most cap points (keeps the ends)."""
    total = len(series)
    if total <= cap:
        return times, series
    stride = total / cap
    picks = [min(total - 1, int(i * stride)) for i in range(cap)]
    return [times[i] for i in picks], [series[i] for i in picks]


def fit_step(times, series):
    """Best two-level split by L1 improvement over a single median.

    Returns (split index, pre median, post median, improvement) or None.
    The split needs at least 5 points on each side.
    """
    total = len(series)
    baseline = sum(abs(x - median_of(series)) for x in series)
    best = None
    for k in range(5, total - 4):
        early, late = series[:k], series[k:]
        early_med, late_med = median_of(early), median_of(late)
        gain = baseline - (
            sum(abs(x - early_med) for x in early)
            + sum(abs(x - late_med) for x in late)
        )
        if best is None or gain > best[3]:
            best = (k, early_med, late_med, gain)
    return best


def fit_rise_log(times, series):
    """Best flat-then-linear-rising fit in log space, by L1 improvement.

    Returns (split index, pre median, slope, improvement, intercept,
    split time) or None.
    """
    total = len(series)
    baseline = sum(abs(x - median_of(series)) for x in series)
    best = None
    for k in range(5, total - 4):
        head = series[:k]
        head_med = median_of(head)
        xs = times[k:]
        ys = series[k:]
        m = len(xs)
        mean_x = sum(xs) / m
        mean_y = sum(ys) / m
        sxx = sum((x - mean_x) ** 2 for x in xs)
        sxy = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys))
        slope = sxy / sxx if sxx > 0 else 0.0
        intercept = mean_y - slope * mean_x
        loss = sum(abs(y - head_med) for y in head) + sum(
            abs(y - (intercept + slope * x)) for x, y in zip(xs, ys)
        )
        gain = baseline - loss
        if best is None or gain > best[3]:
            best = (k, head_med, slope, gain, intercept, times[k])
    return best


def fit_rise_linear(times, series):
    """Best flat-then-linear-rising fit in linear space, by squared error.

    Returns (sse, split index, pre median, slope, intercept, split time)
    or None. Used only for its kink time, to cross-check the log fit.
    """
    total = len(series)
    best = None
    for k in range(5, total - 4):
        head = series[:k]
        head_med = median_of(head)
        xs = times[k:]
        ys = series[k:]
        m = len(xs)
        mean_x = sum(xs) / m
        mean_y = sum(ys) / m
        sxx = sum((x - mean_x) ** 2 for x in xs)
        sxy = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys))
        slope = sxy / sxx if sxx > 0 else 0.0
        intercept = mean_y - slope * mean_x
        sse = sum((y - head_med) ** 2 for y in head) + sum(
            (y - (intercept + slope * x)) ** 2 for x, y in zip(xs, ys)
        )
        if best is None or sse < best[0]:
            best = (sse, k, head_med, slope, intercept, times[k])
    return best


def welch_stat(group_a, group_b):
    """Welch t-statistic for two groups (0 when a group is too small)."""
    if len(group_a) < 3 or len(group_b) < 3:
        return 0.0
    mean_a = sum(group_a) / len(group_a)
    mean_b = sum(group_b) / len(group_b)
    var_a = sum((x - mean_a) ** 2 for x in group_a) / (len(group_a) - 1)
    var_b = sum((x - mean_b) ** 2 for x in group_b) / (len(group_b) - 1)
    spread = math.sqrt(var_a / len(group_a) + var_b / len(group_b))
    return (mean_b - mean_a) / spread if spread > 0 else 0.0


def onset_confirmed(times, onset):
    """A change only counts with enough readings around it.

    Needs at least 6 readings spanning 10 days before the onset and at
    least 7 readings spanning 14 days at or after it.
    """
    before = [x for x in times if x < onset]
    after = [x for x in times if x >= onset]
    if len(before) < 6 or len(after) < 7:
        return False
    if before[-1] - before[0] < 10 or after[-1] - after[0] < 14:
        return False
    return True


def scan_spike(times, series):
    """Find a bump that recovers: sustained elevation, then a return.

    A spike is a run of at least 5 readings spanning at least 2 days, each
    at least 1.5x a local pre level (the low quartile of the preceding 15
    readings), followed by a recovery whose median sits within 55% of the
    way back to that pre level, with the tail of the series staying low.
    The pre window must not trend upward (a rise is not a spike).
    Returns (onset, pre level in log space) or None.
    """
    total = len(series)
    log_15 = math.log10(1.5)
    for i in range(10, total - 8):
        start = max(0, i - 15)
        window = series[start:i]
        if len(window) < 8:
            continue
        ordered = sorted(window)
        local_pre = ordered[int(0.25 * (len(ordered) - 1))]
        # trend guard: the pre window must not climb (line fit, log space)
        m = len(window)
        tt = times[start:i]
        mean_t = sum(tt) / m
        mean_y = sum(window) / m
        sxx = sum((x - mean_t) ** 2 for x in tt)
        sxy = sum((x - mean_t) * (y - mean_y) for x, y in zip(tt, window))
        slope = sxy / sxx if sxx > 0 else 0.0
        if slope * (tt[-1] - tt[0]) > math.log10(1.3):
            continue
        if series[i] <= local_pre + log_15:
            continue
        j = i
        last_above = i
        gap = 0
        peak = series[i]
        while j < total:
            if series[j] > local_pre + log_15:
                last_above = j
                peak = max(peak, series[j])
                gap = 0
            else:
                gap += 1
                if gap > 1:
                    break
            j += 1
        count = last_above - i + 1
        span = times[last_above] - times[i]
        if count < 5 or span < 2.0:
            continue
        after = series[last_above + 1:last_above + 13]
        if len(after) < 5:
            continue
        rec = median_of(after)
        if peak - local_pre < 1e-9:
            continue
        frac = (rec - local_pre) / (peak - local_pre)
        if frac > 0.55:
            continue
        tail8 = series[-8:]
        if median_of(tail8) > local_pre + 0.6 * (peak - local_pre):
            continue
        onset = (times[i - 1] + times[i]) / 2 if i > 0 else times[0]
        return (onset, local_pre)
    return None


def scan_spike_fallback(times, series):
    """Strict fallback spike scan on a lightly smoothed series.

    Only fires on a short (at most 12 days), flat-topped bump that recovers
    to the operating band. Runs on a 3-reading median, for spikes a wide
    median would hide. Returns (onset, pre level in log space) or None.
    """
    total = len(series)
    entry = math.log10(1.3)
    for i in range(10, total - 8):
        start = max(0, i - 15)
        window = series[start:i]
        if len(window) < 8:
            continue
        ordered = sorted(window)
        base = ordered[int(0.25 * (len(ordered) - 1))]
        m = len(window)
        tt = times[start:i]
        mean_t = sum(tt) / m
        mean_y = sum(window) / m
        sxx = sum((x - mean_t) ** 2 for x in tt)
        sxy = sum((x - mean_t) * (y - mean_y) for x, y in zip(tt, window))
        slope = sxy / sxx if sxx > 0 else 0.0
        if slope * (tt[-1] - tt[0]) > math.log10(1.3):
            continue
        if series[i] <= base + entry:
            continue
        j = i
        last_above = i
        gap = 0
        peak = series[i]
        while j < total:
            if series[j] > base + entry:
                last_above = j
                peak = max(peak, series[j])
                gap = 0
            else:
                gap += 1
                if gap > 1:
                    break
            j += 1
        count = last_above - i + 1
        span = times[last_above] - times[i]
        if count < 3 or span < 1.5 or span > 12.0:
            continue
        run_t = times[i:last_above + 1]
        run_s = series[i:last_above + 1]
        mm = len(run_t)
        if mm >= 4:
            mean_rt = sum(run_t) / mm
            mean_rs = sum(run_s) / mm
            sxx2 = sum((x - mean_rt) ** 2 for x in run_t)
            sxy2 = sum((x - mean_rt) * (y - mean_rs) for x, y in zip(run_t, run_s))
            slope2 = sxy2 / sxx2 if sxx2 > 0 else 0.0
            if abs(slope2 * (run_t[-1] - run_t[0])) > 0.06:
                continue
        after = series[last_above + 1:last_above + 8]
        if len(after) < 5:
            continue
        rec = median_of(after)
        if rec > base + math.log10(1.35):
            continue
        if peak < rec + math.log10(1.5):
            continue
        if not (
            peak >= base + math.log10(1.5)
            or (peak >= rec + math.log10(1.8) and peak >= base + math.log10(1.4))
        ):
            continue
        k = i
        while k > 0 and i - k < 3 and series[k - 1] > base + math.log10(1.2):
            k -= 1
        onset = (times[k - 1] + times[k]) / 2 if k > 0 else times[0]
        return (onset, base)
    return None


def level_repeats(times, series, t_step, level_log, tol=0.10, before=True):
    """Does a sustained stretch at ~level_log exist before (or after) t_step?

    A stretch counts when at least 6 readings spanning at least 5 days sit
    within tol of the level. Used to reject steps that merely revisit an
    operating level the series already used.
    """
    pairs = [
        (t, s)
        for t, s in zip(times, series)
        if (t < t_step if before else t >= t_step)
    ]
    if len(pairs) < 6:
        return False
    low_edge = level_log + math.log10(1 - tol)
    high_edge = level_log + math.log10(1 + tol)
    run = 0
    run_start = None
    for t, s in pairs:
        if low_edge <= s <= high_edge:
            if run == 0:
                run_start = t
            run += 1
            if run >= 6 and t - run_start >= 5:
                return True
        else:
            run = 0
    return False


def classify_series(times, values):
    """Label one series and estimate the onset of its baseline change."""
    total = len(times)
    active = split_floor(values)
    bad = mark_glitches(values, active)
    live = [i for i in range(total) if active[i]]
    n_live = len(live)
    if n_live == 0:
        return "insufficient_data", None
    span = times[live[-1]] - times[live[0]]
    if n_live < 15 or span < 14:
        return "insufficient_data", None
    clean = [i for i in live if not bad[i]]
    if len(clean) < 15:
        return "insufficient_data", None
    ct = [times[i] for i in clean]
    cv = [values[i] for i in clean]
    logs = [math.log10(x) for x in cv]
    sm = smooth_median(logs, 7)
    sm_lin = [10 ** s for s in sm]
    # --- spike scan first: a recovering bump beats a step or a rise.
    spike = scan_spike(ct, sm)
    if spike is None:
        sm3 = smooth_median(logs, 3)
        spike = scan_spike_fallback(ct, sm3)
    if spike is not None:
        onset, _ = spike
        if onset_confirmed(ct, onset):
            return "spike_recovery", onset
    # --- step versus rise on the thinned, log-smoothed series.
    thin_t, thin_s = thin_series(ct, sm)
    _, thin_lin = thin_series(ct, sm_lin)
    step = fit_step(thin_t, thin_s)
    if step is None:
        return tail_check(times, values, active, bad)
    k, pre_med, post_med, gain = step
    tk = thin_t[k]
    pre_raw = [math.log10(cv[i]) for i in range(len(cv)) if ct[i] < tk]
    post_raw = [math.log10(cv[i]) for i in range(len(cv)) if ct[i] >= tk]
    t_stat = welch_stat(pre_raw, post_raw)
    ratio = 10 ** (post_med - pre_med)
    # The shift must also show up at a 15-reading scale, near the same time.
    sm15 = smooth_median(logs, 15)
    thin_t15, thin_s15 = thin_series(ct, sm15)
    step15 = fit_step(thin_t15, thin_s15)
    ratio15 = 1.0
    t15 = None
    if step15 is not None:
        ratio15 = 10 ** (step15[2] - step15[1])
        t15 = thin_t15[step15[0]]
    sm15_ok = (
        step15 is not None
        and ratio15 >= 1.12
        and t15 is not None
        and abs(t15 - tk) <= 10
    )
    # The post level must not be a recurring operating level, nor the pre
    # level one that returns after the step.
    recurs = level_repeats(ct, sm, tk, post_med, before=True) or level_repeats(
        ct, sm, tk, pre_med, before=False
    )
    changed = (
        ((ratio >= 1.15 and abs(t_stat) > 4) or ratio >= 1.35)
        and sm15_ok
        and not recurs
    )
    if not changed:
        return tail_check(times, values, active, bad)
    # Rise? The flat-plus-linear model must beat the two-level step by a
    # clear margin per reading, with a positive slope and an end level far
    # above the pre level.
    rise = fit_rise_log(thin_t, thin_s)
    rise_lin = fit_rise_linear(thin_t, thin_lin)
    is_rise = False
    if rise is not None:
        _, _, slope, _, _, tk_r = rise
        end_level = rise[1] + slope * (thin_t[-1] - tk_r)
        end_ratio = 10 ** (end_level - rise[1])
        margin = (rise[3] - gain) / max(1, len(thin_s))
        is_rise = slope > 0 and end_ratio >= 1.25 and margin >= 0.010
    if is_rise:
        onset = rise_onset_estimate(ct, sm, rise, rise_lin)
        if onset is None:
            onset = split_midpoint(ct, k, thin_t)
        if onset_confirmed(ct, onset):
            return "sustained_rise", onset
        return tail_check(times, values, active, bad)
    onset = split_midpoint(ct, k, thin_t)
    if onset_confirmed(ct, onset):
        return "step_stable", onset
    return tail_check(times, values, active, bad)


def split_midpoint(times, k, fit_times):
    """Onset for a step: midpoint of the readings bracketing the split."""
    tk = fit_times[k]
    pos = bisect.bisect_left(times, tk)
    if pos <= 0:
        return times[0]
    if pos >= len(times):
        return times[-1]
    return (times[pos - 1] + times[pos]) / 2


def rise_onset_estimate(times, series, rise_log, rise_linear=None):
    """Rise onset: median of the log kink, the linear kink, and the
    threshold crossing when it falls strictly between the two kinks."""
    cands = []
    if rise_log is not None:
        cands.append(rise_log[5])
    if rise_linear is not None:
        cands.append(rise_linear[5])
    if rise_log is not None:
        low_k = min(cands)
        high_k = max(cands)
        cut = bisect.bisect_left(times, low_k)
        head_vals = series[:cut]
        if len(head_vals) >= 8:
            ordered = sorted(head_vals)
            hi_level = ordered[int(0.95 * (len(ordered) - 1))]
            threshold = hi_level + 0.02
            for j in range(cut, len(series)):
                if series[j] > threshold:
                    following = series[j:j + 4]
                    if all(x > hi_level for x in following) or j >= len(series) - 3:
                        if j > 0:
                            cand = (times[j - 1] + times[j]) / 2
                            if low_k < cand < high_k:
                                cands.append(cand)
                        break
    if not cands:
        return None
    cands.sort()
    m = len(cands)
    if m % 2 == 1:
        return cands[m // 2]
    return (cands[m // 2 - 1] + cands[m // 2]) / 2


def tail_check(times, values, active, glitches):
    """Rule C: a clear upward departure only at the very end.

    When the last 2-5 smoothed readings sit clearly above the earlier
    level and the departure is too recent to confirm, the answer is
    insufficient_data. A decaying transient, or a return to an earlier
    level the series already used, is not a departure.
    """
    live = [i for i in range(len(times)) if active[i]]
    if len(live) < 15:
        return "insufficient_data", None
    clean = [i for i in live if not glitches[i]]
    ct = [times[i] for i in clean]
    cv = [values[i] for i in clean]
    logs = [math.log10(x) for x in cv]
    sm = smooth_median(logs, 7)
    total = len(sm)
    if total < 8:
        return "no_change", None
    base = median_of(sm[:max(5, total // 2)])
    tail = 0
    for j in range(total - 1, -1, -1):
        if sm[j] > base + math.log10(1.2):
            tail += 1
        else:
            break
    if tail < 2 or tail > 5:
        return "no_change", None
    first_tail = total - tail
    all_active = [times[i] for i in live]
    pos = bisect.bisect_left(all_active, ct[first_tail])
    if pos <= 0 or pos >= len(all_active):
        return "no_change", None
    t_first = all_active[pos]
    t_prev = all_active[pos - 1]
    t_last = all_active[-1]
    if t_last - (t_prev + t_first) / 2 >= 7:
        return "no_change", None
    tail_vals = cv[first_tail:]
    if len(tail_vals) >= 3 and tail_vals[-1] < tail_vals[0] * 0.85:
        return "no_change", None
    tail_level = median_of(tail_vals)
    for j in range(0, max(0, first_tail - 6)):
        window = cv[j:j + 6]
        if (
            len(window) >= 6
            and median_of(window) > tail_level * 0.8
            and median_of(window) < tail_level * 1.25
        ):
            return "no_change", None
    return "insufficient_data", None


def solve_one(payload):
    """Classify one parsed input dict; always returns a valid output dict."""
    ts = payload.get("timestamps", [])
    vs = payload.get("values", [])
    if len(ts) != len(vs) or len(ts) == 0:
        return {"label": "insufficient_data", "onset_time": None}
    try:
        label, onset = classify_series(list(ts), list(vs))
    except Exception:
        return {"label": "insufficient_data", "onset_time": None}
    if label not in LABELS:
        label = "insufficient_data"
        onset = None
    if label in ("sustained_rise", "step_stable", "spike_recovery"):
        if onset is None or not math.isfinite(onset):
            label, onset = "no_change", None
        else:
            onset = min(max(float(onset), float(ts[0])), float(ts[-1]))
    else:
        onset = None
    return {"label": label, "onset_time": onset}


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    try:
        names = sorted(os.listdir(in_dir))
    except OSError:
        return 0
    for name in names:
        if not name.endswith(".in"):
            continue
        stem = name[:-3]
        in_path = os.path.join(in_dir, name)
        out_path = os.path.join(out_dir, stem + ".out")
        try:
            with open(in_path, "r", encoding="utf-8") as fh:
                payload = json.loads(fh.read().strip())
            result = solve_one(payload)
        except Exception:
            result = {"label": "insufficient_data", "onset_time": None}
        with open(out_path, "w", encoding="utf-8") as fh:
            fh.write(json.dumps(result, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
