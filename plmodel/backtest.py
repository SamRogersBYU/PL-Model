"""Walk-forward: every match is predicted only from matches played before it."""
import numpy as np
from . import lineups, model
from .config import PL


def raw(D, fits, seasons, modes=("squad", "xi", "naive")):
    """One record per PL match with the un-calibrated attack/defence sums under each information set."""
    clubs = model.Clubs(D)
    roster, out = {}, []
    days = sorted(fits)
    isgk = D.group == 0
    share = {}
    squads = {}                       # club -> [(day, set(players named))]
    want = [(i, m) for i, m in enumerate(D.matches)]
    for i, m in want:
        d = int(D.mday[i])
        if m["lg"] == PL and m["season"] in seasons:
            k = [x for x in days if x <= d]
            if k:
                R = fits[k[-1]]; R.isgk = isgk
                rec = dict(i=i, mu=float(R.mu[0]))
                for s, t in (("h", m["home"]), ("a", m["away"])):
                    hist = [{**{b: 0 for b in q[1]}, **h[1]} for h, q in _pair(clubs.history(t, d), squads.get(t, []))]
                    start = [D.pid[l[0]] for l in m["lu"][s] if l[3]]
                    named = {D.pid[l[0]] for l in m["lu"][s]} | {D.pid[p] for p in m["names"] if roster.get(p) == t and not _other(m, s, p)}
                    recent = set().union(*[set(h) for h in hist[-4:]]) if hist else set()
                    pool = named | recent
                    ab = {p: 45.0 * min(1, R.mins[p] / 30) for p in pool}
                    base = lineups.base_minutes(hist, pool, ab)
                    grp = {p: int(D.group[p]) for p in pool}
                    for mode in modes:
                        if mode == "xi":
                            gks = [p for p in start if isgk[p]][:1] or start[:1]
                            w = {p: 90.0 if p in gks else 78.0 for p in start}
                            sub = [p for p in named if p not in w and not isgk[p]]
                            q = np.array([base[p] + 3 for p in sub])
                            for p, v in zip(sub, q / max(q.sum(), 1) * 120):
                                w[p] = min(v, 40)
                        else:
                            ok = named if mode == "squad" else (recent or named)
                            w = lineups.project({p: base[p] for p in ok}, {p: 1.0 for p in ok}, grp)
                        rec[mode + s] = model.team_rates(R, w, D.teams[t])
                        if mode == "squad":
                            rec["w" + s] = w
                out.append(rec)
        for s, t in (("h", m["home"]), ("a", m["away"])):
            for l in m["lu"][s]:
                roster[l[0]] = t
        if D.mlg[i] >= 0:
            for s, t in (("h", m["home"]), ("a", m["away"])):
                squads.setdefault(t, []).append((d, {D.pid[p] for p in m["names"] if roster.get(p) == t}))
    return out


def _other(m, s, p):
    return any(l[0] == p for l in m["lu"]["a" if s == "h" else "h"])


def _pair(h, q):
    q = {x[0]: x for x in q}
    return [(a, q.get(a[0], (a[0], set()))) for a in h]


def report(D, fits, odds, seasons=(2024, 2025, 2026)):
    """odds: {season: {"home|away": [h, d, a]}} -> summary dict for the site."""
    from . import game
    from .config import CAL
    rec = raw(D, fits, seasons)
    M = D.matches
    out = {"rows": [], "cal": []}
    allp, allr = [], []
    for mode, label in (("naive", "No team news"), ("squad", "Matchday squad known"), ("xi", "Starting XI known")):
        for ss in [(s,) for s in seasons] + [tuple(seasons)]:
            ll, lm, hit, hm, br, bm, n = 0, 0, 0, 0, 0, 0, 0
            for r in rec:
                m = M[r["i"]]
                q = odds.get(m["season"], {}).get(m["hn"] + "|" + m["an"])
                if m["season"] not in ss or q is None:
                    continue
                p = game.wdl(*model.lambdas(r[mode + "h"], r[mode + "a"], r["mu"]), CAL["rho"])
                k = 0 if m["hs"] > m["as_"] else 1 if m["hs"] == m["as_"] else 2
                q = np.array(q) / sum(q)
                rp = lambda z: ((np.cumsum(z) - np.cumsum(np.eye(3)[k])) ** 2)[:2].sum() / 2
                ll -= np.log(p[k]); lm -= np.log(q[k]); hit += p.argmax() == k; hm += q.argmax() == k; br += rp(p); bm += rp(q); n += 1
                if len(ss) > 1 and mode == "squad":
                    allp += list(p); allr += list(np.eye(3)[k])
            out["rows"].append(dict(mode=label, s="All" if len(ss) > 1 else f"{ss[0]}-{(ss[0]+1)%100}", n=n, ll=round(ll / n, 4), mll=round(lm / n, 4),
                                    hit=round(hit / n, 3), mhit=round(hm / n, 3), rps=round(br / n, 4), mrps=round(bm / n, 4)))
    p, r = np.array(allp), np.array(allr)
    for a, b in ((0, .1), (.1, .2), (.2, .3), (.3, .4), (.4, .5), (.5, .6), (.6, .7), (.7, 1)):
        k = (p >= a) & (p < b)
        if k.sum() > 10:
            out["cal"].append([round(a * 100), round(b * 100), int(k.sum()), round(float(p[k].mean()), 3), round(float(r[k].mean()), 3)])
    return out
