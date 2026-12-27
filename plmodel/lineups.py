"""Who will play, and for how long."""
import datetime as dt
import re
import numpy as np

OUT_DAYS = [("achilles", 150), ("acl", 200), ("cruciate", 200), ("knee", 60), ("hamstring", 35), ("ankle", 35), ("foot", 45),
            ("shin", 45), ("back", 35), ("illness", 7), ("knock", 7), ("concussion", 10)]


def availability(p, date, today):
    """Chance player p (a live.squads record) can play on `date`."""
    d = (date - today).days
    if p["status"] == "a":
        return 1.0
    if p["back"]:
        b = dt.date.fromisoformat(p["back"])
        if date < b:
            return p["p"] if d <= 3 else 0.0
        return 1.0 if "uspend" in p["news"] or "neligible" in p["news"] or "parent" in p["news"] else min(1.0, .75 + .25 * (date - b).days / 10)
    if p["status"] == "d":
        return p["p"] + (1 - p["p"]) * min(1, max(0, d - 4) / 14)
    med = next((v for k, v in OUT_DAYS if k in p["news"].lower()), 28)
    return p["p"] if d <= 3 else 1 - .5 ** ((d - 3) / med)


def base_minutes(hist, squad, abroad, hl=5.0, k=1.0):
    """hist: that club's recent matches, oldest first: [{player: minutes, or 0 for an unused substitute}].
    Averages only matches where he was in the matchday squad, so an injury does not erase a regular starter."""
    w = {}; s = {}
    for h in reversed(hist):
        for p, m in h.items():
            c = w.get(p, 0)
            # weight falls with the number of his own newer matches
            n = s.setdefault(p, [0, 0.0, 0.0])
            a = .5 ** (n[0] / hl)
            n[0] += 1; n[1] += a; n[2] += a * min(m, 90)
    out = {}
    for p in squad:
        n = s.get(p, [0, 0, 0])
        pr = abroad.get(p, 4.0)
        kk = k if n[0] else 1
        out[p] = (n[2] + kk * pr) / (n[1] + kk)
        # in the squad only rarely: fringe player
        seen = sum(p in h for h in hist[-10:])
    return out


def fill(m, p, total, cap=88.0):
    """Shift everyone on the logit scale until the group's expected minutes hit `total`."""
    m, p = np.clip(np.asarray(m, float), .3, cap - .5), np.asarray(p, float)
    if len(m) == 0 or p.sum() == 0:
        return np.zeros(len(m))
    l = np.log(m / (cap - m))
    lo, hi = -12.0, 12.0
    for _ in range(45):
        c = (lo + hi) / 2
        if (cap / (1 + np.exp(-(l + c))) * p).sum() < total:
            lo = c
        else:
            hi = c
    return cap / (1 + np.exp(-(l + c))) * p


def project(base, avail, group):
    """base minutes, availability and position group (0 GK .. 3 forward) -> expected minutes summing to 990.
    Injured minutes go to team-mates in the same position first."""
    ids = list(base)
    m = np.array([base[i] for i in ids]); p = np.array([avail[i] for i in ids]); g = np.array([group[i] for i in ids])
    out = np.zeros(len(ids))
    k = g == 0
    out[k] = fill(m[k], p[k], 90, 90)
    # how many outfield minutes each line normally gets
    o = [np.flatnonzero(g == j) for j in (1, 2, 3)]
    want = np.array([min(m[i].sum(), 88 * len(i)) for i in o]) + 1e-9
    want *= 900 / want.sum()
    got = np.array([88 * p[i].sum() * .97 for i in o])         # the most the available ones could give
    for _ in range(4):
        over = np.maximum(want - got, 0)
        want -= over
        room = np.maximum(got - want, 0)
        if over.sum() < .01 or room.sum() < .01:
            break
        want += over.sum() * room / room.sum()
    for i, t in zip(o, want):
        out[i] = fill(m[i], p[i], t)
    return dict(zip(ids, out))
