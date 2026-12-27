"""Cut every match into stretches with the same 22 players and record the chances each side created."""
import datetime as dt
import numpy as np
from . import xg as xgm
from .config import DOMESTIC


def day(s):
    return dt.date.fromisoformat(s[:10]).toordinal()


class Data:
    """Flat arrays: one row per side per stint, plus per-player-match box totals."""

    def __init__(self, matches, opta=None):
        X = xgm.Model()
        self.matches = matches
        self.pid, self.names, self.pos = {}, {}, {}
        rows = []           # match index, day, attacking side(0 home), minutes, xg, goals, score diff, man diff, off ids, def ids
        box = []            # player, match, day, team, minutes, started, npxg, xa, goals, shots, keyp, pen att, gk psxg faced, gk goals against
        self.shot_xg = []
        for mi, m in enumerate(matches):
            d = day(m["date"])
            xg, ps = X.match(m)
            if opta is not None and (m["id"] in opta):
                for c in "ha":
                    k = [i for i, s in enumerate(m["shots"]) if s[1] == c and s[7] != "own"]
                    t = xg[k].sum() if k else 0
                    if t > 0:
                        xg[k] = np.minimum(xg[k] * (opta[m["id"]][c] / t), .97)
            self.shot_xg.append(xg)
            for c in "ha":
                for l in m["lu"][c]:
                    m["names"].setdefault(l[0], ["Unknown", ""])
            for p, (n, po) in m["names"].items():
                if p not in self.pid:
                    self.pid[p] = len(self.pid)
                self.names[p] = n
                if po and po != "SUB":
                    self.pos.setdefault(p, {})
                    self.pos[p][po] = self.pos[p].get(po, 0) + 1
            cuts = sorted({0.0, m["end"]} | {x for s in "ha" for _, a, b, _ in m["lu"][s] for x in (a, b)} | {s[0] for s in m["shots"] if s[8] == "G"})
            c2 = [cuts[0]]
            for c in cuts[1:]:
                if c - c2[-1] >= .75 or c == cuts[-1]:
                    c2.append(c)
            sh = np.array([s[0] for s in m["shots"]] or [0.0])
            for a, b in zip(c2, c2[1:]):
                if b <= a:
                    continue
                mid = (a + b) / 2
                on = {s: [self.pid[p] for p, x, y, _ in m["lu"][s] if x <= mid < y] for s in "ha"}
                g = {s: sum(1 for z in m["shots"] if z[8] == "G" and z[1] == s and z[0] <= a) for s in "ha"}
                last = b >= m["end"]
                for s, o in (("h", "a"), ("a", "h")):
                    i = [k for k, z in enumerate(m["shots"]) if z[1] == s and (a < z[0] <= b or (a == 0 and z[0] == 0) or (last and z[0] > b))]
                    x = xg[i].sum()
                    gl = sum(1 for k in i if m["shots"][k][8] == "G")
                    rows.append((mi, d, s == "a", b - a, x, gl, g[s] - g[o], len(on[s]) - len(on[o]), on[s], on[o]))
            P = {}
            for s in "ha":
                gkf = 0
                for p, a, b, st in m["lu"][s]:
                    P[p] = [self.pid[p], mi, d, int(m["home"] if s == "h" else m["away"]), b - a, st, 0, 0, 0, 0, 0, 0, 0, 0]
            for k, z in enumerate(m["shots"]):
                if z[7] == "own":
                    continue
                if z[2] in P:
                    r = P[z[2]]
                    if z[7] == "pen":
                        r[11] += 1
                    else:
                        r[6] += xg[k]; r[8] += z[8] == "G"; r[9] += 1
                if z[3] in P:
                    P[z[3]][7] += xg[k]; P[z[3]][10] += 1
                if z[8] in "GS" and z[7] != "pen":
                    o = "a" if z[1] == "h" else "h"
                    for p, a, b, _ in m["lu"][o]:
                        if m["names"][p][1] == "G" and a <= z[0] <= b:
                            P[p][12] += ps[k]; P[p][13] += z[8] == "G"
                            break
            box += P.values()
        self.n = len(self.pid)
        self.ids = [None] * self.n
        for p, i in self.pid.items():
            self.ids[i] = p
        self.mi = np.array([r[0] for r in rows]); self.day = np.array([r[1] for r in rows])
        self.away = np.array([r[2] for r in rows], bool); self.min = np.array([r[3] for r in rows], float)
        self.xg = np.array([r[4] for r in rows], float); self.gl = np.array([r[5] for r in rows], float)
        self.sd = np.clip([r[6] for r in rows], -2, 2); self.md = np.clip([r[7] for r in rows], -2, 2)
        self.off = [r[8] for r in rows]; self.dfn = [r[9] for r in rows]
        self.box = np.array(box, float)
        self.lg = np.array([m["lg"] for m in matches])
        self.neutral = np.array([m["neutral"] for m in matches])
        g = {"G": 0, "D": 1, "M": 2, "F": 3}
        self.group = np.full(self.n, 2)
        for p, i in self.pid.items():
            po = self.pos.get(p)
            if po:
                b = max(po, key=po.get)
                self.group[i] = 0 if b == "G" else 3 if b in ("F", "RF", "LF", "CF", "CF-L", "CF-R", "S", "ST", "RCF", "LCF") \
                    else 1 if b in ("RB", "LB", "CD", "CD-L", "CD-R", "SW", "D", "RWB", "LWB", "CB", "RCB", "LCB") else 2
        # flat index lists for the sparse matrices
        self.oi = np.concatenate([np.array(o, int) for o in self.off]); self.or_ = np.repeat(np.arange(len(rows)), [len(o) for o in self.off])
        self.di = np.concatenate([np.array(o, int) for o in self.dfn]); self.dr = np.repeat(np.arange(len(rows)), [len(o) for o in self.dfn])
        self.lix = {l: i for i, l in enumerate(DOMESTIC)}
        self.mlg = np.array([self.lix.get(l, -1) for l in self.lg])
        self.mday = np.array([day(m["date"]) for m in matches])
        t = {}
        self.tm = np.array([[t.setdefault(m["home"], len(t)), t.setdefault(m["away"], len(t))] for m in matches])
        self.teams, self.nt = t, len(t)
