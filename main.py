"""Undervisited Radar: rank the next Roblox breakout.

Reads one JSON snapshot ({"snapshot_date": ..., "games": [...]}) from
/input/<id>.in (every .in file found there; stdin is used when no /input
files exist) and writes {"ranked": [...]} to /output/<id>.out.

Method: a ridge regression fitted on the 12 public practice snapshots
predicts each eligible game's future 30-day visits as a log-multiplier of
its recent (spike-clipped, trimmed) daily level, measured over the days
since the game launched, so a launch's pre-release zeros do not zero
out its level.  The multiplier model uses the recent growth rate, the
cleanliness of the log-linear growth fit, the favourite/session quality
signals and the week-level drift; growth rates are winsorised at
0.8/day, since an unclipped recent-growth rate lets a two-day-old
launch look explosively growing.  A game's breakout probability is the
normal tail probability that its predicted visits reach 100,000.  The
week kind (quiet / normal / viral / no-breakout) is estimated from the
platform-wide drift of established games and the share of growing small
games; it sets how many picks to emit and forces an empty list for a
no-breakout week.  The list length maximises the expected weighted
score under the competition's scoring formula.  Only standard-library
code; fully deterministic.
"""

import glob
import json
import math
import os
import sys

# --- fitted constants (ridge regression on the 12 public practice
# snapshots; target log(F / rec3c), ridge lambda 1.0, games with
# rec3c < 100 excluded from the fit) ---
W = [3.433242, 0.203609, -0.307375, -0.060556, 0.691732, -0.058318,
     -0.219111, 1.522966, -1.048462, 0.496896, 0.088723, 0.041369,
     0.067142, 0.31361, 0.113992, 0.052455, 0.061985, 0.034442, 0.028539]
MU = [0.127169, 1.467805, 2.993832, 0.803632, 5.70768, 0.195669,
      0.197573, 0.096611, 0.134525, 0.531676, 1.398114, 0.166441,
      0.818823, 0.162048, 0.192111, 0.284497, 0.113865, 0.509306]
SD = [0.444419, 1.193993, 1.225603, 0.30388, 0.732855, 0.324806,
      0.23995, 0.147177, 0.679235, 0.293814, 0.772105, 0.727573,
      0.203349, 0.370217, 0.080627, 0.642419, 0.25754, 0.28235]
SIGMA = 0.716853

# scoring weights 1/log2(i+1) for ranks 1..10 and their prefix sums
SW = [1.0 / math.log2(i + 1) for i in range(1, 11)]
CUMW = [0.0]
for _w in SW:
    CUMW.append(CUMW[-1] + _w)

CAP = {"quiet": 4, "normal": 7, "viral": 10, "none": 0}
BRANGE = {"quiet": (2, 4), "normal": (4, 8), "viral": (11, 18), "none": (0, 0)}
PMIN = 0.02


def _median(a):
    if not a:
        return 0.0
    s = sorted(a)
    n = len(s)
    if n % 2:
        return float(s[n // 2])
    return (s[n // 2 - 1] + s[n // 2]) / 2.0


def _logslope(d):
    n = len(d)
    if n < 2:
        return 0.0
    xs = list(range(n))
    ys = [math.log(x + 1.0) for x in d]
    mx = sum(xs) / n
    my = sum(ys) / n
    den = sum((x - mx) ** 2 for x in xs)
    if den == 0.0:
        return 0.0
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den


def _clip_series(d):
    nz = [x for x in d if x > 0]
    if not nz:
        return list(d)
    m = _median(nz)
    if m <= 0:
        return list(d)
    cap = 4.0 * m
    return [x if x < cap else cap for x in d]


def _game_features(g):
    d = [float(x) for x in g.get("daily_visits") or []]
    v = g.get("visits", 0)
    n = len(d)
    dc = _clip_series(d)
    # Recent level: the trimmed mean of the last three days the game
    # actually existed.  Days before launch are zeros, not zero-visit
    # days; counting them made a launch's recent level 0 (a one-day-old
    # game scored p ~= 0 whatever its launch day), even though such
    # launches break out far more often than established games.
    first_nz = next((i for i, x in enumerate(d) if x > 0), None)
    if first_nz is None:
        rec3c = 0.0
    else:
        last3 = sorted(dc[first_nz:][-3:])
        if len(last3) >= 2:
            rec3c = (last3[0] + last3[1]) / 2.0
        else:
            rec3c = float(last3[0])
    lvlc = _median(dc[-7:])
    prev = d[-7:-1] if n >= 2 else []
    prevmed = _median(prev) if prev else lvlc
    spike_last = (d[-1] / prevmed) if prevmed > 0 else 1.0
    mx = max(d) if d else 0.0
    md = _median(d)
    spike = math.log(mx / md) if md > 0 else 3.0
    slope = _logslope(dc)
    sl7 = _logslope(dc[-7:])
    sl_first = _logslope(dc[:7])
    if n >= 5:
        a = sum(dc[-2:]) / 2.0
        b = sum(dc[-5:-2]) / 3.0
        r3 = math.log((a + 1.0) / (b + 1.0)) / 3.0
    else:
        r3 = 0.0
    m3 = max(d[-3:]) if d else 0.0
    fade = (d[-1] / m3) if m3 > 0 else 1.0
    # R^2 of the log-linear fit on the clipped series
    ys = [math.log(x + 1.0) for x in dc]
    xm = (n - 1) / 2.0 if n else 0.0
    ym = sum(ys) / n if n else 0.0
    den = sum((i - xm) ** 2 for i in range(n))
    b_slope = 0.0
    if den:
        b_slope = sum((i - xm) * (y - ym) for i, y in enumerate(ys)) / den
    ss_res = sum((y - (ym + b_slope * (i - xm))) ** 2 for i, y in enumerate(ys))
    ss_tot = sum((y - ym) ** 2 for y in ys)
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
    nz = sum(1 for x in d if x > 0)
    favr = (g.get("favorites", 0) / v) if v > 0 else 0.0
    return {
        "v": v,
        "need": (100000 - v) / 30.0,
        "rec3c": rec3c,
        "slope": slope,
        "sl7": sl7,
        "r3": r3,
        "curve": sl7 - sl_first,
        "spike_last": spike_last,
        "spike": spike,
        "fade": fade,
        "r2": r2,
        "favr": favr,
        "sess": float(g.get("avg_session_min", 0.0) or 0.0),
        "dsr": max(1, int(g.get("days_since_release", 1) or 1)),
        "nz": nz,
    }


def _week_features(games):
    est = [g for g in games if g.get("visits", 0) >= 25000]
    n = 0
    for g in games:
        dv = g.get("daily_visits") or []
        n = len(dv) if n == 0 else min(n, len(dv))
    tot = []
    for t in range(n):
        tot.append(sum(float(g["daily_visits"][t]) for g in est))
    drift = _logslope(tot) if len(tot) >= 2 else 0.0
    elig = [g for g in games if g.get("visits", 0) < 25000]
    slopes = []
    for g in elig:
        dv = [float(x) for x in (g.get("daily_visits") or [])]
        slopes.append(_logslope(dv))
    if slopes:
        frac_hi = sum(1 for s in slopes if 0.10 <= s <= 0.30) / len(slopes)
        med_sl = _median(slopes)
    else:
        frac_hi = 0.0
        med_sl = 0.0
    return {"drift": drift, "frac_hi": frac_hi, "med_sl": med_sl}


def _week_type(w):
    d, f, m = w["drift"], w["frac_hi"], w["med_sl"]
    if d < -0.008 and f < 0.14 and m < 0.015:
        return "none"
    if f >= 0.26:
        return "viral"
    if f >= 0.19:
        return "normal"
    return "quiet"


def _predict_p(f, wf):
    # r3 is a per-day log growth rate; like the slopes below it is
    # winsorised at 0.8/day.  Unclipped, a two-day-old launch scores
    # r3 ~= log(level)/3 ~= 2.3 because its "prior three days" are
    # pre-launch zeros, so every big launch day looked like explosive
    # growth and outranked established growers.
    r3 = f["r3"]
    if r3 < -0.2:
        r3 = -0.2
    elif r3 > 0.8:
        r3 = 0.8
    s = f["slope"]
    if s < -0.2:
        s = -0.2
    elif s > 0.8:
        s = 0.8
    s7 = f["sl7"]
    if s7 < -0.2:
        s7 = -0.2
    elif s7 > 0.8:
        s7 = 0.8
    is_new = 1.0 if f["nz"] < 7 else 0.0
    sp = f["spike"]
    if sp > 4.0:
        sp = 4.0
    sl = math.log(f["spike_last"]) if f["spike_last"] > 0.05 else math.log(0.05)
    if sl > 3.0:
        sl = 3.0
    x = [
        r3,
        sp,
        math.log(f["dsr"]),
        f["nz"] / 14.0,
        math.log(f["rec3c"] + 1.0),
        s7,
        s,
        s * s,
        f["curve"],
        f["favr"] * 10.0,
        f["sess"] / 10.0,
        sl,
        f["fade"],
        wf["drift"] * 20.0,
        wf["frac_hi"],
        is_new * f["sess"] / 10.0,
        is_new * f["favr"] * 10.0,
        f["r2"],
    ]
    mlog = W[0]
    for j in range(len(x)):
        mlog += W[j + 1] * (x[j] - MU[j]) / SD[j]
    thr = math.log(f["need"] * 30.0 / max(f["rec3c"], 1.0))
    z = (mlog - thr) / SIGMA
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def _choose_k(probs, wtype):
    if wtype == "none":
        return 0
    lo, hi = BRANGE[wtype]
    best_k = 0
    best_e = 0.0
    cum = 0.0
    nb = hi - lo + 1
    for k in range(1, min(CAP[wtype], len(probs)) + 1):
        if probs[k - 1][1] < PMIN:
            break
        cum += SW[k - 1] * probs[k - 1][1]
        e = 0.0
        for b in range(lo, hi + 1):
            m = b if b < 10 else 10
            e += cum / CUMW[k if k > m else m]
        e /= nb
        if e > best_e:
            best_e = e
            best_k = k
    return best_k


def solve(snapshot):
    games = snapshot.get("games") or []
    wf = _week_features(games)
    wtype = _week_type(wf)
    scored = []
    seen = set()
    for g in games:
        gid = g.get("id")
        if not isinstance(gid, str) or gid in seen:
            continue
        seen.add(gid)
        v = g.get("visits", 0)
        if v >= 25000:
            continue
        f = _game_features(g)
        # games released long ago never break out in the practice data
        # (0 of 872), and very high current levels are fading spikes
        if f["dsr"] >= 60 or f["rec3c"] > 1600.0:
            continue
        scored.append((gid, _predict_p(f, wf)))
    scored.sort(key=lambda t: (-t[1], t[0]))
    k = _choose_k(scored, wtype)
    return [gid for gid, _ in scored[:k]]


def main():
    inputs = sorted(glob.glob("/input/*.in"))
    if inputs:
        os.makedirs("/output", exist_ok=True)
        for path in inputs:
            with open(path, "r", encoding="utf-8") as fh:
                snapshot = json.load(fh)
            ranked = solve(snapshot)
            stem = os.path.splitext(os.path.basename(path))[0]
            out_path = os.path.join("/output", stem + ".out")
            with open(out_path, "w", encoding="utf-8") as fh:
                fh.write(json.dumps({"ranked": ranked}) + "\n")
    else:
        data = sys.stdin.read()
        if not data.strip():
            return
        ranked = solve(json.loads(data))
        sys.stdout.write(json.dumps({"ranked": ranked}) + "\n")


if __name__ == "__main__":
    main()
