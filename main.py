"""Undervisited Radar: rank the next Roblox breakout.

Reads one simulated snapshot (JSON) from $MAKEFUN_INPUT_DIR/<id>.in and
writes {"ranked": [...]} to $MAKEFUN_OUTPUT_DIR/<id>.out: at most 10
eligible games (visits < 25,000) most likely to pass 100,000 visits within
the 30 days after the snapshot, likeliest first.  An empty list means the
week looks like a week where nothing breaks out.

Method (fitted on the 12 public practice snapshots shipped in the kit):
each game gets a log-linear growth rate from its 14 daily counts, a robust
recent level (median of the last 5 non-zero days), staying-power signals
(favorites share, session length), spike-robustness (max/median, recent
floor) and age.  A ridge regression fitted on the practice data predicts
log(future 30-day visits / recent level); with its residual spread this
gives P(game reaches 100k).  Games with P >= 0.20 are picked, best first.
A week-level signal -- the median week-over-week growth of the established
games (visits >= 25,000) -- separates "nothing broke out" weeks (median
growth ~0.84-0.87 in practice) from breakout weeks (>= 0.92): below 0.89
the answer is the empty list.

Pure standard library, deterministic, no network, no randomness.
"""

import json
import math
import os
import statistics
import sys

# --- fitted on the 12 public practice snapshots (ridge, lambda=3) --------
# feature order:
#  log L, r, med_g, fav*10, sess/10, log age, spike, floor/L,
#  r*fav*10, r*sess/10, age<=2, share14, rec_g, cons, log last3,
#  r_recent, launch_ratio, log maxd, last_step, week_med_growth, week_all_drift
MU = [4.967932, 0.021332, 1.298700, 0.525247, 1.396045, 3.401552, 2.525983,
      0.892408, 0.011834, 0.032104, 0.062203, 0.587783, 1.371128, 0.872677,
      4.995430, 0.033482, 1.927890, 5.555272, 1.053305, 1.004223, 1.234049]
SD = [1.272866, 0.095360, 0.921349, 0.295912, 0.780617, 1.538937, 2.619275,
      0.145433, 0.057411, 0.148852, 0.241524, 0.360004, 1.001246, 0.238301,
      1.314939, 0.240932, 2.417999, 1.424843, 0.395048, 0.137902, 0.211744]
BETA = [-0.484722, 0.304591, 0.117291, 0.059783, 0.064439, -0.090675,
        -0.583611, 0.159041, 0.104149, 0.059586, 0.123568, -0.045237,
        0.185065, 0.238625, 0.123841, -0.131073, 0.211448, 0.303159,
        0.076201, 0.142878, -0.031840, 3.354924]
SIGMA = 0.658004

PICK_THRESHOLD = 0.20
NOTHING_WEEK_GROWTH = 0.89
# Games with 3 or fewer non-zero days are new launches: their growth
# estimate rests on almost no history, and in practice fast-launching
# ones often fade within days.  Discount their probability a little so a
# steady grower with similar evidence outranks them.
LAUNCH_DAYS = 3
LAUNCH_PENALTY = 0.6
MAX_PICKS = 10
ELIGIBLE_VISITS = 25000
TARGET_VISITS = 100000


def log_slope(xs, ys):
    """Slope of the least-squares line through (xs, ys); 0 if degenerate."""
    n = len(xs)
    if n < 2:
        return 0.0
    mx = sum(xs) / n
    my = sum(ys) / n
    num = 0.0
    den = 0.0
    for x, y in zip(xs, ys):
        dx = x - mx
        num += dx * (y - my)
        den += dx * dx
    return num / den if den > 0.0 else 0.0


def week_stats(games):
    """Median week-over-week growth of established games + overall drift."""
    grows = []
    first = 0
    second = 0
    for g in games:
        d = g.get("daily_visits") or []
        if len(d) < 14:
            continue
        a = sum(d[:7])
        b = sum(d[7:])
        first += a
        second += b
        if g.get("visits", 0) >= ELIGIBLE_VISITS and a > 0:
            grows.append(b / a)
    med = statistics.median(grows) if grows else 1.0
    drift = (second / first) if first > 0 else 1.0
    return med, drift


def game_features(g):
    d = g.get("daily_visits") or []
    visits = g.get("visits", 0)
    fav = g.get("favorites", 0) / visits if visits > 0 else 0.0
    sess = g.get("avg_session_min", 0.0)
    age = g.get("days_since_release", 1)
    nz = [(i, v) for i, v in enumerate(d) if v > 0]
    last5 = [v for v in d[-5:] if v > 0]
    level = statistics.median(last5) if last5 else 0.0
    if len(nz) >= 3:
        r = math.exp(log_slope([i for i, _ in nz],
                               [math.log(v) for _, v in nz])) - 1.0
    else:
        r = 0.0
    recent = nz[-5:]
    if len(recent) >= 3:
        r_recent = math.exp(log_slope([i for i, _ in recent],
                                      [math.log(v) for _, v in recent])) - 1.0
    else:
        r_recent = r
    fh = [v for v in d[:7] if v > 0]
    sh = [v for v in d[7:] if v > 0]
    med_g = (statistics.median(sh) / statistics.median(fh)) if fh and sh else 1.0
    nzvals = [v for _, v in nz]
    med = statistics.median(nzvals) if nzvals else 0.0
    spike = (max(nzvals) / med) if med > 0 else 0.0
    ordered = sorted(last5)
    floor = ordered[1] if len(ordered) >= 2 else (ordered[0] if ordered else 0.0)
    sum14 = sum(d)
    share14 = sum14 / visits if visits > 0 else 0.0
    last3 = sum(d[-3:]) / 3.0 if d else 0.0
    prev3 = sum(d[-6:-3]) / 3.0 if len(d) >= 6 else last3
    rec_g = (last3 / prev3) if prev3 > 0 else (2.0 if last3 > 0 else 1.0)
    cons = (sum(1 for v in d[-7:] if v >= 0.5 * max(level, 1.0)) / 7.0) if d else 0.0
    first_nz = nzvals[0] if nzvals else 0.0
    launch_ratio = (d[-1] / first_nz) if first_nz > 0 else 1.0
    last_step = (nzvals[-1] / nzvals[-2]) if len(nzvals) >= 2 and nzvals[-2] > 0 else 1.0
    return {
        "visits": visits, "fav": fav, "sess": sess, "age": age,
        "level": level, "r": r, "r_recent": r_recent, "med_g": med_g,
        "spike": spike, "floor": floor, "need": TARGET_VISITS - visits,
        "nz": len(nz), "share14": share14, "rec_g": rec_g, "cons": cons,
        "last3": last3, "launch_ratio": launch_ratio, "last_step": last_step,
        "maxd": max(nzvals) if nzvals else 0.0,
    }


def feature_vector(f, wk_med, wk_drift):
    return [
        math.log(max(f["level"], 1.0)),
        f["r"],
        min(f["med_g"], 5.0),
        f["fav"] * 10.0,
        f["sess"] / 10.0,
        math.log(max(f["age"], 1)),
        min(f["spike"], 10.0),
        f["floor"] / max(f["level"], 1.0),
        f["r"] * f["fav"] * 10.0,
        f["r"] * f["sess"] / 10.0,
        1.0 if f["age"] <= 2 else 0.0,
        f["share14"],
        min(f["rec_g"], 5.0),
        f["cons"],
        math.log(max(f["last3"], 1.0)),
        f["r_recent"],
        min(f["launch_ratio"], 10.0),
        math.log(max(f["maxd"], 1.0)),
        min(f["last_step"], 3.0),
        wk_med,
        wk_drift,
    ]


def breakout_probability(f, wk_med, wk_drift):
    """P(game's visits reach 100k within 30 days after the snapshot)."""
    x = feature_vector(f, wk_med, wk_drift)
    mu_pred = BETA[-1]
    for xi, mui, sdi, bi in zip(x, MU, SD, BETA[:-1]):
        mu_pred += bi * (xi - mui) / sdi
    need_log = math.log(max(f["need"], 1) / max(f["level"], 1.0))
    z = (mu_pred - need_log) / SIGMA
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def rank_snapshot(snap):
    games = snap.get("games") or []
    wk_med, wk_drift = week_stats(games)
    if wk_med < NOTHING_WEEK_GROWTH:
        return []
    scored = []
    for g in games:
        if g.get("visits", 0) >= ELIGIBLE_VISITS:
            continue
        f = game_features(g)
        p = breakout_probability(f, wk_med, wk_drift)
        if f["nz"] <= LAUNCH_DAYS:
            p *= LAUNCH_PENALTY
        if p >= PICK_THRESHOLD:
            scored.append((-p, g["id"]))
    scored.sort()
    return [gid for _, gid in scored[:MAX_PICKS]]


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    try:
        names = sorted(os.listdir(in_dir))
    except OSError:
        names = []
    for name in names:
        if not name.endswith(".in"):
            continue
        in_path = os.path.join(in_dir, name)
        out_path = os.path.join(out_dir, name[:-3] + ".out")
        ranked = []
        try:
            with open(in_path, "r", encoding="utf-8") as fh:
                snap = json.load(fh)
            ranked = rank_snapshot(snap)
        except Exception:
            ranked = []
        with open(out_path, "w", encoding="utf-8") as fh:
            fh.write(json.dumps({"ranked": ranked}) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
