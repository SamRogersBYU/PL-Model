"""Everything a run does: refresh data, fit ratings, predict, simulate, write the site's data file."""
import csv, datetime as dt, io, json, re
from collections import defaultdict
from pathlib import Path
import numpy as np
import requests
from . import backtest, espn, game, lineups, live, model, parse, ratings, season, stints, store
from .config import CAL, DOMESTIC, FIRST_SEASON, LEAGUES, P, PL, SEASON

ROOT = Path(__file__).resolve().parent.parent
LOG = ROOT / "data" / "log"
OPTA = ROOT / "data" / "opta.json"


def jload(p, default):
    return json.loads(p.read_text(encoding="utf8")) if p.exists() else default


def jsave(p, x):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(x, ensure_ascii=False, separators=(",", ":")), encoding="utf8")


def finished(f):
    return f["status"] == "STATUS_FULL_TIME" and f["hs"] is not None


def update(log=print):
    for lg in LEAGUES:
        store.update(lg, SEASON, log=log)


# football-data.co.uk club names that differ from ESPN's
FD = {"Man United": "Manchester United", "Man City": "Manchester City", "Nott'm Forest": "Nottingham Forest", "Newcastle": "Newcastle United", "Leeds": "Leeds United",
      "Leicester": "Leicester City", "Wolves": "Wolverhampton Wanderers", "Brighton": "Brighton & Hove Albion", "Tottenham": "Tottenham Hotspur", "West Ham": "West Ham United",
      "Bournemouth": "AFC Bournemouth", "Luton": "Luton Town", "Ipswich": "Ipswich Town", "Hull": "Hull City", "Coventry": "Coventry City", "Norwich": "Norwich City"}


def closing(season_, cache):
    """Average closing 1X2 prices as fair probabilities. {"home|away": [h, d, a]}"""
    try:
        r = requests.get(f"https://www.football-data.co.uk/mmz4281/{season_ % 100:02d}{(season_ + 1) % 100:02d}/E0.csv", headers=live.UA, timeout=30)
        for x in csv.DictReader(io.StringIO(r.content.decode("utf-8-sig"))):
            o = [float(x.get(k) or 0) for k in ("AvgCH", "AvgCD", "AvgCA")]
            if min(o) > 1:
                cache[FD.get(x["HomeTeam"], x["HomeTeam"]) + "|" + FD.get(x["AwayTeam"], x["AwayTeam"])] = devig([1 / v for v in o])
    except Exception as e:
        print("closing odds unavailable:", repr(e)[:80])
    return cache


def devig(q):
    s = sum(q)
    return [round(v / s, 4) for v in q]


def american(o):
    return devig([(100 / (v + 100)) if v > 0 else (-v / (-v + 100)) for v in o])


def fit_weeks(D, log=print):
    out, cur, warm = {}, None, None
    for d in sorted({int(D.mday[i]) for i, m in enumerate(D.matches) if m["lg"] == PL and m["season"] == SEASON}):
        if cur is None or d >= cur + 5:
            cur = d
            R = ratings.fit(D, d, P, warm, iters=2)
            warm = R.th
            out[d] = R
            log("refit as of", dt.date.fromordinal(d), flush=True)
    return out


def probs(lh, la):
    return [round(float(v), 4) for v in game.wdl(lh, la, CAL["rho"])]


def backfill(D, fx, fits=None, log=print):
    """Pre-match predictions and weekly season projections as they would have looked at the time."""
    fits = fits or fit_weeks(D, log)
    res = jload(LOG / "results.json", {})
    for r in backtest.raw(D, fits, (SEASON,), ("squad",)):
        m = D.matches[r["i"]]
        if m["id"] in res:
            continue
        lh, la = model.lambdas(r["squadh"], r["squada"], r["mu"])
        res[m["id"]] = dict(p=probs(lh, la), xg=[round(float(lh), 2), round(float(la), 2)], live=0)
    jsave(LOG / "results.json", res)
    teams = sorted({f["home"] for f in fx})
    clubs = model.Clubs(D)
    trend = {}
    done = [f for f in fx if finished(f)]
    for d, R in fits.items():
        R.isgk = D.group == 0
        t = {}
        for c in teams:
            hist = [h[1] for h in clubs.history(c, d)]
            pool = set().union(*map(set, hist[-6:])) if hist else set()
            base = lineups.base_minutes(hist, pool, {})
            w = lineups.project(base, {p: 1.0 for p in pool}, {p: int(D.group[p]) for p in pool})
            t[c] = model.team_rates(R, w, D.teams[c])
        pl = [(f["home"], f["away"], f["hs"], f["as_"]) for f in done if stints.day(f["date"]) < d]
        ids = {f["id"] for f in done if stints.day(f["date"]) < d}
        rem = [(f["home"], f["away"], *model.lambdas(t[f["home"]], t[f["away"]], R.mu[0])) for f in fx if f["id"] not in ids]
        s = season.simulate(teams, pl, rem, 5000)
        trend[str(dt.date.fromordinal(d))] = pack_trend(teams, s)
    jsave(LOG / "trend.json", trend)
    return res, trend


def pack_trend(teams, s):
    g = s["grid"]
    return {t: [round(float(s["pts"][i]), 1), round(float(g[i, 0]), 3), round(float(g[i, :5].sum()), 3), round(float(g[i, 17:].sum()), 3)] for i, t in enumerate(teams)}


def position_base(D, R, on):
    """Average rating by position among current PL regulars: the zero point for "goals above average"."""
    o, d = np.zeros(4), np.zeros(4)
    for g in range(4):
        k = [(p, w) for p, w in on if D.group[p] == g]
        W = sum(w for _, w in k) or 1
        o[g] = sum(R.off[p] * w for p, w in k) / W
        d[g] = sum((R.dfn[p] - CAL["gk"] * R.gk[p] * (g == 0)) * w for p, w in k) / W
    return o, d


def run(now=None, log=print, refresh=True):
    now = now or dt.datetime.now(dt.timezone.utc)
    today = now.date()
    if refresh:
        update(log)
    matches = store.all_matches()
    fx = live.fixtures()
    teams = {f["home"]: f["hn"] for f in fx}
    recent = defaultdict(set)
    names = {}
    for m in matches:
        if m["season"] == SEASON:
            for s, t in (("h", "home"), ("a", "away")):
                recent[m[t]] |= {l[0] for l in m["lu"][s]}
        for p, v in m["names"].items():
            names[p] = v[0]
    sq, left, boot = live.squads(today, teams, names, recent)
    fpl_team = {t["id"]: max(teams, key=lambda k: live._team_sim(t["name"], teams[k])) for t in boot["teams"]}
    opta = jload(OPTA, {})
    try:
        opta = live.opta_xg([m for m in matches if m["lg"] == PL and m["season"] == SEASON], fpl_team, boot, opta)
        jsave(OPTA, opta)
    except Exception as e:
        log("official xG unavailable:", repr(e)[:100])
    D = stints.Data(matches, opta)
    log("matches", len(matches), "players", D.n, flush=True)
    R = ratings.fit(D, today.toordinal() + 1, P)
    R.isgk = D.group == 0
    results, trend = jload(LOG / "results.json", {}), jload(LOG / "trend.json", {})
    if not results or not trend:
        results, trend = backfill(D, fx, log=log)
    clubs = model.Clubs(D)
    tomorrow = today.toordinal() + 1

    # squads -> players the model can use
    fgroup = {1: 0, 2: 1, 3: 2, 4: 3}
    players, by_team = [], defaultdict(list)
    share = np.clip(np.nan_to_num(_share(D, tomorrow)), 0, 1)
    named = _named(D)
    base = {}
    for t in teams:
        mine = [p for p in sq if p["team"] == t and p["id"] in D.pid]
        hist = [{**{b: 0 for b in named.get(h[2], {}).get(h[3], ())}, **h[1]} for h in clubs.history(t, tomorrow)]
        idx = {D.pid[p["id"]]: p for p in mine}
        here = {p for h in hist for p in h}
        base.update(lineups.base_minutes(hist, idx, {i: (75 * share[i] if i not in here else 4.0) for i in idx}))
    for p in sq:
        i = D.pid.get(p["id"])
        if i is None:
            continue                              # academy players who have never appeared in a covered match
        r = dict(i=i, n=D.names[p["id"]], t=p["team"], g=fgroup[p["pos"]], o=float(R.off[i]), d=float(R.dfn[i]), k=float(R.gk[i]) if p["pos"] == 1 else 0.0,
                 b=float(base[i]), mins=float(R.mins[i]), news=p["news"], st=p["status"], pr=p["price"], f=p)
        players.append(r); by_team[p["team"]].append(r)
    D.group[[r["i"] for r in players]] = [r["g"] for r in players]
    R.isgk = D.group == 0

    # fixtures still to play
    todo = [f for f in fx if not finished(f) and f["status"] != "STATUS_CANCELED"]   # postponed games stay in
    # clubs' confirmed line-ups appear on ESPN about an hour before kick-off
    xi = {}
    for f in todo:
        k = dt.datetime.fromisoformat(f["date"].replace("Z", "+00:00"))
        if dt.timedelta(hours=-3) < k - now < dt.timedelta(minutes=100):
            d = espn.summary(PL, f["id"]) or {}
            for r in d.get("rosters", []):
                st = [q["athlete"]["id"] for q in r.get("roster", []) if q.get("starter")]
                if len(st) == 11:
                    xi[(f["id"], r["homeAway"][0])] = [D.pid[a] for a in st if a in D.pid]
    dates = {f["id"]: dt.datetime.fromisoformat(f["date"].replace("Z", "+00:00")).date() for f in todo}
    mu = float(R.mu[0])
    pred, sim_in = [], []
    for f in todo:
        side = {}
        for s, t in (("h", f["home"]), ("a", f["away"])):
            av = {r["i"]: lineups.availability(r["f"], dates[f["id"]], today) for r in by_team[t]}
            w = minutes({r["i"]: r["b"] for r in by_team[t]}, av, {r["i"]: r["g"] for r in by_team[t]}, xi.get((f["id"], s)))
            side[s] = (model.team_rates(R, w, D.teams[t]), av)
        lh, la = model.lambdas(side["h"][0], side["a"][0], mu)
        sim_in.append((f["home"], f["away"], lh, la))
        pred.append(dict(f=f, lh=float(lh), la=float(la), p=probs(lh, la), xi={s: xi.get((f["id"], s)) for s in "ha"}, av={**side["h"][1], **side["a"][1]}))
    done = [f for f in fx if finished(f)]
    order = sorted(teams)
    S = season.simulate(order, [(f["home"], f["away"], f["hs"], f["as_"]) for f in done], sim_in)

    # log predictions until kick-off; the last one before the match is what gets graded
    logged = jload(LOG / "live.json", {})
    for q in pred:
        f = q["f"]
        if f["state"] == "pre" and dates[f["id"]] <= today + dt.timedelta(days=8):
            logged[f["id"]] = dict(p=q["p"], xg=[round(q["lh"], 2), round(q["la"], 2)], at=now.strftime("%Y-%m-%dT%H:%MZ"),
                                   mk=american(f["odds"]) if f["odds"] else (logged.get(f["id"]) or {}).get("mk"))
    for f in done:
        if f["id"] in logged and (f["id"] not in results or not results[f["id"]].get("live")):
            results[f["id"]] = dict(**{k: logged[f["id"]][k] for k in ("p", "xg")}, live=1, mk=logged[f["id"]].get("mk"))
        logged.pop(f["id"], None)
    jsave(LOG / "live.json", logged); jsave(LOG / "results.json", results)
    week = lambda k: dt.date.fromisoformat(k).isocalendar()[:2]
    trend = {k: v for k, v in trend.items() if week(k) != week(str(today))}      # one point per week, always the newest
    trend[str(today)] = {**pack_trend(order, S)}
    jsave(LOG / "trend.json", trend)
    odds = closing(SEASON, jload(LOG / "closing.json", {}))
    jsave(LOG / "closing.json", odds)
    from . import site
    site.write(locals())
    log("site written", flush=True)
    return locals()


def minutes(base, av, grp, xi=None):
    """Expected minutes; with a confirmed XI the rest of the squad shares the usual ~120 substitute minutes."""
    if xi:
        gk = [p for p in xi if grp.get(p) == 0][:1] or xi[:1]
        w = {p: 90.0 if p in gk else 78.0 for p in xi}
        sub = [p for p in base if p not in w and grp[p] != 0]
        q = np.array([(base[p] + 3) * av[p] for p in sub])
        for p, v in zip(sub, q / max(q.sum(), 1) * 120):
            w[p] = min(float(v), 40.0)
        return w
    return lineups.project(base, av, grp)


def _share(D, asof):
    b = D.box[(D.box[:, 2] < asof) & (D.box[:, 2] >= asof - 365) & (D.mlg[D.box[:, 1].astype(int)] >= 0)]
    return np.bincount(b[:, 0].astype(int), b[:, 4], D.n) / 97 / 36


def _named(D):
    """Unused substitutes per match and side, inferred from the club each player last appeared for."""
    roster, out = {}, {}
    for i, m in enumerate(D.matches):
        if D.mlg[i] >= 0 and m["season"] >= SEASON - 1:
            on = {l[0] for s in "ha" for l in m["lu"][s]}
            out[i] = {s: [D.pid[p] for p in m["names"] if p not in on and roster.get(p) == m[t]] for s, t in (("h", "home"), ("a", "away"))}
        for s, t in (("h", "home"), ("a", "away")):
            for l in m["lu"][s]:
                roster[l[0]] = m[t]
    return out
