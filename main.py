#!/usr/bin/env python3
"""Undervisited Radar: Rank the Next Roblox Breakout.

Reads one simulated snapshot (/input/<id>.in) and writes a ranked shortlist
of at most 10 eligible games (< 25,000 visits) most likely to pass 100,000
visits within the 30 days after the snapshot, to /output/<id>.out.

Method (fitted on the 12 public practice snapshots, leave-one-snapshot-out
validated): a linear model predicts log(30-day visit gain) for each game
from its 14-day daily-visits curve, its favorites share, session length,
age and the platform-wide growth factor of the week. Games are ranked by
predicted gain / visits still needed to reach 100k. A spike/fade filter
removes one-day spikes that are already decaying. The number of picks
adapts to the week kind (estimated from the platform growth factor):
quiet weeks get few picks, viral weeks up to 10, and weeks whose platform
is flat or shrinking get an empty list (nothing breaks out there). The
acceptance threshold on predicted gain / visits-needed is stricter in
quiet/normal weeks (0.7) than in viral weeks (0.5), where a longer list
pays off.

Pure standard library, deterministic, no network, no randomness.
"""

import json
import math
import os
import sys

# --- Fitted model (least squares on log 30-day gain, all 12 practice
# snapshots; features standardized with MU/SD below). R^2 = 0.86.
NAMES = [
    "logL", "logr7", "logr3", "d13", "d12", "peak_age", "logspike",
    "logfav", "logsess", "logage", "new", "logv", "logP", "slope",
    "rstd", "zeros", "smooth", "new_fav", "new_sess", "new_L",
    "slope_smooth",
]
MU = [
    4.712229, 0.514798, 0.28226, 0.343072, 0.154859, 5.462796,
    1.559382, -2.989456, 2.459892, 3.572775, 0.095484, 8.059432,
    0.273052, 0.123526, 0.580957, 2.068387, 0.646452, -0.285928,
    0.232351, 0.513845, 0.004436,
]
SD = [
    1.546112, 0.912046, 0.884927, 1.4679, 0.978419, 4.712191,
    2.116301, 0.526292, 0.620091, 1.581743, 0.293882, 1.316321,
    0.234011, 0.204319, 0.628354, 4.02776, 0.478071, 0.896703,
    0.742922, 1.62106, 0.051317,
]
COEF = [
    1.564974, -0.178387, -0.263817, 0.033441, 0.121538, -0.038968,
    -0.253696, 0.03307, 0.075441, -0.126571, -0.431624, 0.039424,
    0.113594, -0.051733, -0.343293, 0.833799, 0.113574, 0.302143,
    0.184103, 0.609533, 0.454785,
]
CONST = 8.00947

# Rank by predicted gain / visits-needed; only picks at or above this
# ratio are listed. The threshold is stricter in quiet/normal weeks
# (P < 1.45), where a short, high-precision list scores best, and looser
# in viral weeks, where more breakouts reward a longer list.
THRESHOLD_QUIET = 0.7
THRESHOLD_VIRAL = 0.5

# Max picks by platform growth factor P (mean platform daily visits over
# the last 3 days / mean over the first 3 days): P < 1.08 means the
# platform is flat or shrinking, a week where nothing breaks out.
KMAP = [(1.08, 4), (1.2, 6), (1.45, 8), (1.7, 10)]


def platform_factor(games):
    """Mean total daily visits, last 3 days vs first 3 days, all games."""
    n = 0
    first = [0.0, 0.0, 0.0]
    last = [0.0, 0.0, 0.0]
    for g in games:
        dv = g.get("daily_visits") or []
        if len(dv) < 3:
            continue
        n += 1
        for i in range(3):
            first[i] += dv[i]
            last[i] += dv[-3 + i]
    if n == 0:
        return 1.0
    f = sum(first) / 3.0
    l = sum(last) / 3.0
    if f <= 0:
        return 1.0
    return l / f


def features(g, log_p):
    dv = g["daily_visits"]
    n = len(dv)
    visits = g["visits"]
    last3 = sum(dv[-3:]) / 3.0
    last7 = sum(dv[-7:]) / 7.0
    prev7 = sum(dv[-14:-7]) / 7.0 if n >= 14 else sum(dv[:-7]) / 7.0
    prev3 = sum(dv[-6:-3]) / 3.0
    fav = g["favorites"] / max(1, visits)
    med = sorted(dv)[n // 2]
    # Log-linear trend of the daily curve (slope + residual spread).
    ys = [math.log1p(x) for x in dv]
    mx = (n - 1) / 2.0
    my = sum(ys) / n
    sxx = sum((i - mx) ** 2 for i in range(n))
    slope = 0.0
    if sxx > 0:
        slope = sum((i - mx) * (y - my) for i, y in enumerate(ys)) / sxx
    rstd = 0.0
    if n:
        rstd = math.sqrt(
            sum((y - (my + slope * (i - mx))) ** 2 for i, y in enumerate(ys)) / n
        )
    zeros = dv.count(0)
    age = g["days_since_release"]
    new = 1.0 if age <= 3 else 0.0
    smooth = 1.0 if (zeros <= 2 and rstd < 0.4) else 0.0
    log_fav = math.log(fav + 0.005)
    log_sess = math.log(g["avg_session_min"])
    log_l = math.log(last3 + 1.0)
    d13 = math.log(dv[-1] + 1.0) - math.log(dv[-3] + 1.0)
    peak_age = (n - 1) - dv.index(max(dv))
    return {
        "logL": log_l,
        "logr7": math.log((last7 + 30.0) / (prev7 + 30.0)),
        "logr3": math.log((last3 + 30.0) / (prev3 + 30.0)),
        "d13": d13,
        "d12": math.log(dv[-1] + 1.0) - math.log(dv[-2] + 1.0),
        "peak_age": float(peak_age),
        "logspike": math.log(max(dv) / (med + 1.0)),
        "logfav": log_fav,
        "logsess": log_sess,
        "logage": math.log(age),
        "new": new,
        "logv": math.log(visits),
        "logP": log_p,
        "slope": slope,
        "rstd": rstd,
        "zeros": float(zeros),
        "smooth": smooth,
        "new_fav": new * log_fav,
        "new_sess": new * log_sess,
        "new_L": new * log_l,
        "slope_smooth": slope * smooth,
        "_last3": last3,
        "_d13": d13,
        "_slope": slope,
        "_zeros": zeros,
        "_need": 100000 - visits,
    }


def predict_log_gain(f):
    total = CONST
    for name, mu, sd, coef in zip(NAMES, MU, SD, COEF):
        total += coef * (f[name] - mu) / sd
    return total


def rank_snapshot(data):
    games = data.get("games") or []
    if not games:
        return []
    log_p = math.log(platform_factor(games))
    p = math.exp(log_p)
    k_max = 0
    for lo, k in KMAP:
        if p >= lo:
            k_max = k
    if k_max == 0:
        return []
    cands = []
    for g in games:
        try:
            visits = g["visits"]
            if visits >= 25000:
                continue
            dv = g["daily_visits"]
            if not dv:
                continue
            f = features(g, log_p)
        except (KeyError, TypeError, ValueError, ZeroDivisionError):
            continue
        # Spike / fade filters: a peak 2+ days ago that is already
        # decaying hard, or a declining curve on an established game,
        # is a spike that fades, not a breakout.
        if f["_d13"] < -0.7 and (len(dv) - 1) - dv.index(max(dv)) >= 2:
            continue
        if f["_slope"] < -0.05 and f["_d13"] < -0.2 and f["_zeros"] <= 2:
            continue
        pred_gain = math.exp(predict_log_gain(f))
        ratio = pred_gain / max(1, f["_need"])
        cands.append((ratio, g["id"]))
    cands.sort(key=lambda t: (-t[0], t[1]))
    threshold = THRESHOLD_QUIET if p < 1.45 else THRESHOLD_VIRAL
    return [gid for ratio, gid in cands[:k_max] if ratio >= threshold]


def main(argv):
    # Paths: argv wins, then the mount env vars the grader sets
    # (MAKEFUN_INPUT_DIR / MAKEFUN_OUTPUT_DIR; /input and /output inside
    # the grading sandbox), then the sandbox defaults.
    in_dir = argv[1] if len(argv) > 1 else os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = argv[2] if len(argv) > 2 else os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    try:
        names = sorted(
            name for name in os.listdir(in_dir) if name.endswith(".in")
        )
    except OSError:
        names = []
    os.makedirs(out_dir, exist_ok=True)
    for name in names:
        case_id = name[: -len(".in")]
        out_path = os.path.join(out_dir, case_id + ".out")
        ranked = []
        try:
            with open(os.path.join(in_dir, name), "r", encoding="utf-8") as fh:
                data = json.load(fh)
            ranked = rank_snapshot(data)
        except Exception:
            ranked = []
        with open(out_path, "w", encoding="utf-8") as fh:
            fh.write(json.dumps({"ranked": ranked}, separators=(",", ":")))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
