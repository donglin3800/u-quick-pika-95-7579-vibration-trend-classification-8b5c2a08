"""Vibration trend classification and onset estimation.

Reads one irregularly sampled vibration series per .in file and writes the
label plus onset time per .out file (see main() for the I/O contract).

Method, in outline:
  1. Split inactive (floor) readings from active ones at the largest log gap
     below the overall median; drop isolated sensor glitches (>3x or <1/3 of
     the neighbouring active median).
  2. Apply the insufficient-data rules on the active readings.
  3. Look for a spike first: a multi-reading, multi-day elevation that
     recovers toward the earlier baseline (a strict main scan on a
     7-reading median, plus a stricter fallback on a 3-reading median for
     short spikes a wide median would hide).
  4. Otherwise fit a two-level step and a flat-plus-linear rise on the
     log-smoothed series. A step needs a significant level shift confirmed
     at a 15-reading scale and must not be a recurring operating level.
     A rise needs the rise model to beat the step model by a clear margin
     per reading. Onsets come from the fitted split (steps) or the median
     of the log/linear kink times (rises).
  5. If nothing changed, apply the tail rule for a departure only at the
     very end; otherwise no_change.

Standard library only; deterministic (no randomness, no wall-clock, no
network); every step is a plain function of the input arrays.
"""
import json
import math
import os
import sys
import bisect
import statistics as st

def med(a):
    return st.median(a)

def floor_split(vs):
    n = len(vs)
    if n == 0:
        return [False] * n
    logs = sorted(math.log10(v) for v in vs)
    medv = med(vs)
    best_gap, best_j = 0.0, -1
    for j in range(n - 1):
        if 10 ** logs[j + 1] >= medv:
            continue
        g = logs[j + 1] - logs[j]
        if g > best_gap:
            best_gap, best_j = g, j
    if best_j < 0 or best_gap < 0.15:
        return [True] * n
    lo = [10 ** x for x in logs[:best_j + 1]]
    hi = [10 ** x for x in logs[best_j + 1:]]
    floormed, himed = med(lo), med(hi)
    if floormed <= 0.25 or floormed <= 0.08 * himed:
        thr = 10 ** logs[best_j + 1]
        return [v >= thr for v in vs]
    return [True] * n

def glitch_mask(vs, active):
    idx = [i for i in range(len(vs)) if active[i]]
    gl = [False] * len(vs)
    for p, i in enumerate(idx):
        nb = [vs[idx[q]] for q in (p - 2, p - 1, p + 1, p + 2) if 0 <= q < len(idx)]
        if len(nb) < 2:
            continue
        m = med(nb)
        if vs[i] > 3 * m or vs[i] < m / 3:
            gl[i] = True
    return gl

def rolling_median(xs, w=7):
    n = len(xs)
    h = w // 2
    out = []
    for i in range(n):
        lo = max(0, i - h)
        hi = min(n, i + h + 1)
        out.append(med(xs[lo:hi]))
    return out

def decimate(ct, xs, cap=500):
    n = len(xs)
    if n <= cap:
        return ct, xs
    step = n / cap
    idx = [min(n - 1, int(i * step)) for i in range(cap)]
    return [ct[i] for i in idx], [xs[i] for i in idx]

def step_fit(ct, sm):
    n = len(sm)
    base = sum(abs(x - med(sm)) for x in sm)
    best = None
    for k in range(5, n - 4):
        pre, post = sm[:k], sm[k:]
        pm, qm = med(pre), med(post)
        imp = base - (sum(abs(x - pm) for x in pre) + sum(abs(x - qm) for x in post))
        if best is None or imp > best[3]:
            best = (k, pm, qm, imp)
    return best

def rise_fit(ct, sm):
    n = len(sm)
    base = sum(abs(x - med(sm)) for x in sm)
    best = None
    for k in range(5, n - 4):
        pre = sm[:k]
        pm = med(pre)
        xs_ = ct[k:]; ys_ = sm[k:]
        m = len(xs_)
        mx = sum(xs_) / m; my = sum(ys_) / m
        sxx = sum((x - mx) ** 2 for x in xs_)
        sxy = sum((x - mx) * (y - my) for x, y in zip(xs_, ys_))
        slope = sxy / sxx if sxx > 0 else 0.0
        inter = my - slope * mx
        loss = sum(abs(y - pm) for y in pre) + sum(abs(y - (inter + slope * x)) for x, y in zip(xs_, ys_))
        imp = base - loss
        if best is None or imp > best[3]:
            best = (k, pm, slope, imp, inter, ct[k])
    return best

def rise_fit_lin(ct, sm_lin):
    n = len(sm_lin)
    best = None
    for k in range(5, n - 4):
        pre = sm_lin[:k]; pm = med(pre)
        xs_ = ct[k:]; ys_ = sm_lin[k:]
        m = len(xs_)
        mx = sum(xs_) / m; my = sum(ys_) / m
        sxx = sum((x - mx) ** 2 for x in xs_)
        sxy = sum((x - mx) * (y - my) for x, y in zip(xs_, ys_))
        slope = sxy / sxx if sxx > 0 else 0.0
        inter = my - slope * mx
        sse = sum((y - pm) ** 2 for y in pre) + sum((y - (inter + slope * x)) ** 2 for x, y in zip(xs_, ys_))
        if best is None or sse < best[0]:
            best = (sse, k, pm, slope, inter, ct[k])
    return best

def welch_t(a, b):
    if len(a) < 3 or len(b) < 3:
        return 0.0
    ma, mb = sum(a) / len(a), sum(b) / len(b)
    va = sum((x - ma) ** 2 for x in a) / (len(a) - 1)
    vb = sum((x - mb) ** 2 for x in b) / (len(b) - 1)
    se = math.sqrt(va / len(a) + vb / len(b))
    return (mb - ma) / se if se > 0 else 0.0

def confirm(ct, onset):
    pre = [x for x in ct if x < onset]
    post = [x for x in ct if x >= onset]
    if len(pre) < 6 or len(post) < 7:
        return False
    if pre[-1] - pre[0] < 10 or post[-1] - post[0] < 14:
        return False
    return True

def spike_scan(ct, sm):
    """Find a bump: sustained elevation (>=1.5x a local pre level) for
    >=5 readings spanning >=2 days, followed by a recovery that stays close
    to the pre level through the end of the series. The pre level is the low
    quartile of the preceding window, and that window must not trend upward
    (a rise is not a spike). Returns (onset, pre_level_log) or None."""
    n = len(sm)
    LOG15 = math.log10(1.5)
    for i in range(10, n - 8):
        lo = max(0, i - 15)
        pre_win = sm[lo:i]
        if len(pre_win) < 8:
            continue
        srt = sorted(pre_win)
        local_pre = srt[int(0.25 * (len(srt) - 1))]
        # trend guard: the pre window must not climb (fit a line, log space)
        m = len(pre_win)
        tt = ct[lo:i]
        mx = sum(tt) / m; my = sum(pre_win) / m
        sxx = sum((x - mx) ** 2 for x in tt)
        sxy = sum((x - mx) * (y - my) for x, y in zip(tt, pre_win))
        slope = sxy / sxx if sxx > 0 else 0.0
        if slope * (tt[-1] - tt[0]) > math.log10(1.3):
            continue
        if sm[i] <= local_pre + LOG15:
            continue
        j = i
        last_above = i
        gap = 0
        peak = sm[i]
        while j < n:
            if sm[j] > local_pre + LOG15:
                last_above = j
                peak = max(peak, sm[j])
                gap = 0
            else:
                gap += 1
                if gap > 1:
                    break
            j += 1
        cnt = last_above - i + 1
        span = ct[last_above] - ct[i]
        if cnt < 5 or span < 2.0:
            continue
        after = sm[last_above + 1:last_above + 13]
        if len(after) < 5:
            continue
        rec = med(after)
        if peak - local_pre < 1e-9:
            continue
        frac = (rec - local_pre) / (peak - local_pre)
        if frac > 0.55:
            continue
        last8 = sm[-8:]
        if med(last8) > local_pre + 0.6 * (peak - local_pre):
            continue
        onset = (ct[i - 1] + ct[i]) / 2 if i > 0 else ct[0]
        return (onset, local_pre)
    return None

def spike_fallback(ct, sm):
    """Strict fallback spike scan on a lightly smoothed series (3-reading
    median). Only fires on a short (<=12 day), flat-topped bump that recovers
    to the operating band. Used when the main scan finds nothing."""
    n = len(sm)
    LE = math.log10(1.3)
    for i in range(10, n - 8):
        lo = max(0, i - 15)
        pre_win = sm[lo:i]
        if len(pre_win) < 8:
            continue
        srt = sorted(pre_win)
        lp = srt[int(0.25 * (len(srt) - 1))]
        m = len(pre_win)
        tt = ct[lo:i]
        mx = sum(tt) / m; my = sum(pre_win) / m
        sxx = sum((x - mx) ** 2 for x in tt)
        sxy = sum((x - mx) * (y - my) for x, y in zip(tt, pre_win))
        slope = sxy / sxx if sxx > 0 else 0.0
        if slope * (tt[-1] - tt[0]) > math.log10(1.3):
            continue
        if sm[i] <= lp + LE:
            continue
        j = i
        last_above = i
        gap = 0
        peak = sm[i]
        while j < n:
            if sm[j] > lp + LE:
                last_above = j
                peak = max(peak, sm[j])
                gap = 0
            else:
                gap += 1
                if gap > 1:
                    break
            j += 1
        cnt = last_above - i + 1
        span = ct[last_above] - ct[i]
        if cnt < 3 or span < 1.5 or span > 12.0:
            continue
        rt = ct[i:last_above + 1]
        rs = sm[i:last_above + 1]
        mm = len(rt)
        if mm >= 4:
            mx2 = sum(rt) / mm; my2 = sum(rs) / mm
            sxx2 = sum((x - mx2) ** 2 for x in rt)
            sxy2 = sum((x - mx2) * (y - my2) for x, y in zip(rt, rs))
            sl2 = sxy2 / sxx2 if sxx2 > 0 else 0.0
            if abs(sl2 * (rt[-1] - rt[0])) > 0.06:
                continue
        after = sm[last_above + 1:last_above + 8]
        if len(after) < 5:
            continue
        rec = med(after)
        if rec > lp + math.log10(1.35):
            continue
        if peak < rec + math.log10(1.5):
            continue
        if not (peak >= lp + math.log10(1.5) or
                (peak >= rec + math.log10(1.8) and peak >= lp + math.log10(1.4))):
            continue
        k = i
        while k > 0 and i - k < 3 and sm[k - 1] > lp + math.log10(1.2):
            k -= 1
        onset = (ct[k - 1] + ct[k]) / 2 if k > 0 else ct[0]
        return (onset, lp)
    return None

def level_recurs(ct, sm, t_step, level_log, tol=0.10, before=True):
    """Does a sustained stretch (>=6 readings spanning >=5d) at ~level_log exist
    before (or after) t_step?"""
    vals = [(t, s) for t, s in zip(ct, sm) if (t < t_step if before else t >= t_step)]
    if len(vals) < 6:
        return False
    lo_l = level_log + math.log10(1 - tol)
    hi_l = level_log + math.log10(1 + tol)
    run = 0
    run_t0 = None
    for idx, (t, s) in enumerate(vals):
        if lo_l <= s <= hi_l:
            if run == 0:
                run_t0 = t
            run += 1
            if run >= 6 and t - run_t0 >= 5:
                return True
        else:
            run = 0
    return False

def classify(t, v):
    n = len(t)
    active = floor_split(v)
    gl = glitch_mask(v, active)
    ai = [i for i in range(n) if active[i]]
    na = len(ai)
    if na == 0:
        return 'insufficient_data', None
    span = t[ai[-1]] - t[ai[0]]
    if na < 15 or span < 14:
        return 'insufficient_data', None
    ci = [i for i in ai if not gl[i]]
    if len(ci) < 15:
        return 'insufficient_data', None
    ct = [t[i] for i in ci]
    cv = [v[i] for i in ci]
    xs = [math.log10(x) for x in cv]
    sm = rolling_median(xs, 7)
    sm_lin = [10 ** s for s in sm]
    # --- spike scan first
    sp = spike_scan(ct, sm)
    if sp is None:
        sm3 = rolling_median(xs, 3)
        sp = spike_fallback(ct, sm3)
    if sp is not None:
        onset, _ = sp
        if confirm(ct, onset):
            return 'spike_recovery', onset
    # --- step / rise
    fct, fsm = decimate(ct, sm)
    _, fsm_lin = decimate(ct, sm_lin)
    sk = step_fit(fct, fsm)
    if sk is None:
        return check_tail(t, v, active, gl)
    k, pre_m, post_m, imp = sk
    tk = fct[k]
    pre_raw = [math.log10(cv[i]) for i in range(len(cv)) if ct[i] < tk]
    post_raw = [math.log10(cv[i]) for i in range(len(cv)) if ct[i] >= tk]
    tstat = welch_t(pre_raw, post_raw)
    ratio = 10 ** (post_m - pre_m)
    # sm15 confirmation: the level shift must persist at a 15-reading scale
    sm15 = rolling_median(xs, 15)
    fct15, fsm15 = decimate(ct, sm15)
    sk15 = step_fit(fct15, fsm15)
    ratio15 = 1.0
    t15 = None
    if sk15 is not None:
        ratio15 = 10 ** (sk15[2] - sk15[1])
        t15 = fct15[sk15[0]]
    sm15_ok = (sk15 is not None and ratio15 >= 1.12 and t15 is not None and abs(t15 - tk) <= 10)
    # recurrence: post level must not be a recurring operating level
    recurs = level_recurs(ct, sm, tk, post_m, before=True) or level_recurs(ct, sm, tk, pre_m, before=False)
    changed = ((ratio >= 1.15 and abs(tstat) > 4) or ratio >= 1.35) and sm15_ok and not recurs
    if not changed:
        return check_tail(t, v, active, gl)
    # rise? the flat+linear rise model must beat the two-level step model by a
    # clear margin per reading, and its end level must sit far above its pre level.
    rk = rise_fit(fct, fsm)
    rk_lin = rise_fit_lin(fct, fsm_lin)
    is_rise = False
    if rk is not None:
        _, _, slope, _, _, tk_r = rk
        end_level = rk[1] + slope * (fct[-1] - tk_r)
        rise_end_ratio = 10 ** (end_level - rk[1])
        margin = (rk[3] - imp) / max(1, len(fsm))
        is_rise = slope > 0 and rise_end_ratio >= 1.25 and margin >= 0.010
    if is_rise:
        onset = rise_onset(ct, sm, rk, rk_lin)
        if onset is None:
            onset = midpoint_onset(ct, k, fct)
        if confirm(ct, onset):
            return 'sustained_rise', onset
        return check_tail(t, v, active, gl)
    onset = midpoint_onset(ct, k, fct)
    if confirm(ct, onset):
        return 'step_stable', onset
    return check_tail(t, v, active, gl)

def midpoint_onset(ct, k, fct):
    tk = fct[k]
    p = bisect.bisect_left(ct, tk)
    if p <= 0:
        return ct[0]
    if p >= len(ct):
        return ct[-1]
    return (ct[p - 1] + ct[p]) / 2

def rise_onset(ct, sm, rk, rk_lin=None):
    """Median of the log kink, the linear kink, and the threshold crossing when
    the crossing falls between the two kinks."""
    cands = []
    if rk is not None:
        cands.append(rk[5])
    if rk_lin is not None:
        cands.append(rk_lin[5])
    if rk is not None:
        lo_k = min(cands)
        hi_k = max(cands)
        k_pre = bisect.bisect_left(ct, lo_k)
        pre_vals = sm[:k_pre]
        if len(pre_vals) >= 8:
            srt = sorted(pre_vals)
            l_hi = srt[int(0.95 * (len(srt) - 1))]
            thr = l_hi + 0.02
            for j in range(k_pre, len(sm)):
                if sm[j] > thr:
                    nxt = sm[j:j + 4]
                    if all(x > l_hi for x in nxt) or j >= len(sm) - 3:
                        if j > 0:
                            cand = (ct[j - 1] + ct[j]) / 2
                            if lo_k < cand < hi_k:
                                cands.append(cand)
                        break
    if not cands:
        return None
    cands.sort()
    m = len(cands)
    if m % 2 == 1:
        return cands[m // 2]
    return (cands[m // 2 - 1] + cands[m // 2]) / 2

def check_tail(t, v, active, gl):
    ai = [i for i in range(len(t)) if active[i]]
    if len(ai) < 15:
        return 'insufficient_data', None
    ci = [i for i in ai if not gl[i]]
    ct = [t[i] for i in ci]
    cv = [v[i] for i in ci]
    xs = [math.log10(x) for x in cv]
    sm = rolling_median(xs, 7)
    n = len(sm)
    if n < 8:
        return 'no_change', None
    base = med(sm[:max(5, n // 2)])
    tail = 0
    for j in range(n - 1, -1, -1):
        if sm[j] > base + math.log10(1.2):
            tail += 1
        else:
            break
    if tail < 2 or tail > 5:
        return 'no_change', None
    first_tail = n - tail
    at = [t[i] for i in ai]
    p = bisect.bisect_left(at, ct[first_tail])
    if p <= 0 or p >= len(at):
        return 'no_change', None
    t_first_tail = at[p]
    t_last_pre = at[p - 1]
    t_last = at[-1]
    if t_last - (t_last_pre + t_first_tail) / 2 >= 7:
        return 'no_change', None
    tail_vals = cv[first_tail:]
    if len(tail_vals) >= 3 and tail_vals[-1] < tail_vals[0] * 0.85:
        return 'no_change', None
    tail_level = med(tail_vals)
    for j in range(0, max(0, first_tail - 6)):
        window = cv[j:j + 6]
        if len(window) >= 6 and med(window) > tail_level * 0.8 and med(window) < tail_level * 1.25:
            return 'no_change', None
    return 'insufficient_data', None


LABELS = ("sustained_rise", "step_stable", "spike_recovery", "no_change",
          "insufficient_data")


def solve_one(payload):
    """Classify one parsed input dict; always returns a valid output dict."""
    ts = payload.get("timestamps", [])
    vs = payload.get("values", [])
    if len(ts) != len(vs) or len(ts) == 0:
        return {"label": "insufficient_data", "onset_time": None}
    try:
        label, onset = classify(list(ts), list(vs))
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
