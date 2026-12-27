"""Glue: ratings + projected minutes -> goals for each side."""
import numpy as np
from . import game, lineups
from .config import CAL


class Clubs:
    """Recent matchday squads and minutes for every club."""

    def __init__(self, D):
        self.D = D
        self.by = {}
        for i, m in enumerate(D.matches):
            if D.mlg[i] < 0:
                continue
            f = 90 / m["end"]
            for s, t in (("h", "home"), ("a", "away")):
                h = {}
                on = {l[0]: (l[2] - l[1]) * f for l in m["lu"][s]}
                h = {D.pid[p]: v for p, v in on.items()}
                self.by.setdefault(m[t], []).append((D.mday[i], h, i, s))

    def history(self, team, asof, n=20):
        """bench players are added from the matchday squads (they appear in `names`)."""
        v = [x for x in self.by.get(team, []) if asof - 400 <= x[0] < asof][-n:]
        return v


def bench(D, i, side, roster_of):
    """Players named in match i who did not play for either side, split by the club they belong to."""
    m = D.matches[i]
    played = {l[0] for s in "ha" for l in m["lu"][s]}
    t = m["home" if side == "h" else "away"]
    return [D.pid[p] for p in m["names"] if p not in played and roster_of.get(p) == t]


def team_rates(R, w, club=None):
    """w: {player index: expected minutes} -> attack and defence totals."""
    i = np.fromiter(w, int); x = np.array([w[k] for k in i]) / 90
    o, d = R.off[i] @ x, R.dfn[i] @ x
    if club is not None and R.to is not None:
        o += R.to[club]; d += R.td[club]
    gk = max((k for k in w if w[k] > 45 and R.isgk[k]), key=lambda k: w[k], default=None) if hasattr(R, "isgk") else None
    return o, d, (R.gk[gk] if gk is not None else 0.0)


def lambdas(h, a, mu, neutral=False, cal=CAL):
    """h, a: (attack, defence, goalkeeper) for each side."""
    hm = 0 if neutral else cal["home"] / 2
    lh = np.exp(cal["a"] + cal["b"] * (mu + h[0] - a[1] - cal["c"]) + hm + cal["gk"] * a[2])
    la = np.exp(cal["a"] + cal["b"] * (mu + a[0] - h[1] - cal["c"]) - hm + cal["gk"] * h[2])
    return lh, la
