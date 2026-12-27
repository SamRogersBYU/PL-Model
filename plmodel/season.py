"""Simulate the rest of the season."""
import numpy as np
from .config import SIMS, SIM_SD


def standings(teams, played):
    ix = {t: i for i, t in enumerate(teams)}
    s = np.zeros((len(teams), 7), int)            # P W D L GF GA Pts
    for h, a, x, y in played:
        for t, f, g in ((ix[h], x, y), (ix[a], y, x)):
            s[t] += [1, f > g, f == g, f < g, f, g, 3 * (f > g) + (f == g)]
    return s


def simulate(teams, played, fixtures, n=SIMS, seed=7):
    """fixtures: [(home, away, lambda home, lambda away)] -> dict of arrays per team."""
    rng = np.random.default_rng(seed)
    ix = {t: i for i, t in enumerate(teams)}
    s = standings(teams, played)
    pts = np.tile(s[:, 6].astype(np.int32), (n, 1)); gd = np.tile((s[:, 4] - s[:, 5]).astype(np.int32), (n, 1)); gf = np.tile(s[:, 4].astype(np.int32), (n, 1))
    att = rng.normal(0, SIM_SD, (n, len(teams))); dfn = rng.normal(0, SIM_SD, (n, len(teams)))
    adj = np.exp(-SIM_SD ** 2)
    for h, a, lh, la in fixtures:
        h, a = ix[h], ix[a]
        x = rng.poisson(lh * adj * np.exp(att[:, h] - dfn[:, a])); y = rng.poisson(la * adj * np.exp(att[:, a] - dfn[:, h]))
        pts[:, h] += 3 * (x > y) + (x == y); pts[:, a] += 3 * (y > x) + (x == y)
        gd[:, h] += x - y; gd[:, a] += y - x; gf[:, h] += x; gf[:, a] += y
    key = pts * 1e7 + (gd + 500) * 1e4 + gf * 10 + rng.random(pts.shape)
    pos = (-key).argsort(1).argsort(1)            # 0 = champions
    grid = np.stack([(pos == k).mean(0) for k in range(len(teams))], 1)
    return dict(pts=pts.mean(0), lo=np.percentile(pts, 10, 0), hi=np.percentile(pts, 90, 0), gd=gd.mean(0), grid=grid, stand=s, sd=pts.std(0), raw=pts)
