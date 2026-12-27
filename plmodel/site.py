"""Write site/index.html and site/data.js."""
import datetime as dt, json, shutil
from pathlib import Path
import numpy as np
from .config import CAL, DOMESTIC, PL, SEASON, SIM_SD
from .espn import norm

ROOT = Path(__file__).resolve().parent.parent
LEAGUE = {"eng.2": "Championship", "esp.1": "La Liga", "ger.1": "Bundesliga", "ita.1": "Serie A", "fra.1": "Ligue 1", "ned.1": "Eredivisie", "por.1": "Liga Portugal"}


def r4(x):
    return round(float(x), 4)


def write(v):
    D, R, S, teams, order, now, today = (v[k] for k in ("D", "R", "S", "teams", "order", "now", "today"))
    from .pipeline import position_base, american
    info = {f["home"]: f for f in v["fx"]}
    tix = {t: i for i, t in enumerate(order)}
    bo, bd = position_base(D, R, [(r["i"], r["b"]) for r in v["players"]])
    # keepers: position_base already nets shot-stopping, so recompute their zero on the same scale
    g0 = [(r, r["b"]) for r in v["players"] if r["g"] == 0]
    z0 = sum((CAL["b"] * r["d"] - CAL["gk"] * r["k"]) * w for r, w in g0) / sum(w for _, w in g0)
    def value(i, g, k):
        a = 1.4 * CAL["b"] * (R.off[i] - bo[g])
        d = 1.4 * ((CAL["b"] * R.dfn[i] - CAL["gk"] * k - z0) if g == 0 else CAL["b"] * (R.dfn[i] - bd[g]))
        return [round(float(a), 3), round(float(d), 3)]
    P, pix = [], {}
    for r in v["players"]:
        pix[r["i"]] = len(P)
        P.append([r["n"], tix[r["t"]], r["g"], r4(r["o"]), r4(r["d"]), r4(r["k"]), round(r["b"], 1), round(r["mins"], 1), *value(r["i"], r["g"], r["k"]), r["news"], r["st"], r["f"]["p"]])
    # players in the other seven leagues
    here = {r["i"] for r in v["players"]}
    last = {}
    for i, m in enumerate(D.matches):
        if m["season"] == SEASON and D.mlg[i] > 0:
            for s, t in (("h", "hn"), ("a", "an")):
                for l in m["lu"][s]:
                    last[D.pid[l[0]]] = (m[t], m["lg"])
    X = []
    for i, (club, lg) in last.items():
        if i in here or R.mins[i] < 8:
            continue
        g = int(D.group[i]); k = float(R.gk[i]) if g == 0 else 0.0
        a, d = value(i, g, k)
        X.append([D.names[D.ids[i]], club, LEAGUE[lg], g, r4(R.off[i]), r4(R.dfn[i]), r4(k), round(float(75 * v["share"][i]), 1), round(float(R.mins[i]), 1), a, d])
    X.sort(key=lambda x: -(x[9] + x[10]))
    X = X[:900]
    fixtures = []
    for q in v["pred"]:
        f = q["f"]
        fixtures.append(dict(id=f["id"], d=f["date"], h=tix[f["home"]], a=tix[f["away"]], p=q["p"], x=[round(q["lh"], 3), round(q["la"], 3)], st=f["state"],
                             mk=american(f["odds"]) if f["odds"] else None, ml=f["odds"],
                             av={pix[i]: round(float(p), 2) for i, p in q["av"].items() if p < .995},
                             xi={s: [pix[i] for i in x if i in pix] for s, x in q["xi"].items() if x}))
    results = []
    for f in v["done"]:
        r = v["results"].get(f["id"])
        mk = v["odds"].get(f["hn"] + "|" + f["an"]) or (r or {}).get("mk")
        results.append([f["date"], tix[f["home"]], tix[f["away"]], f["hs"], f["as_"], r["p"] if r else None, r["xg"] if r else None, int((r or {}).get("live", 0)), mk])
    g = S["grid"]
    table = [dict(t=i, s=[int(x) for x in S["stand"][i]], pts=round(float(S["pts"][i]), 1), lo=int(S["lo"][i]), hi=int(S["hi"][i]), gd=round(float(S["gd"][i]), 1),
                  grid=[round(float(x), 4) for x in g[i]]) for i in range(len(order))]
    ds = sorted(v["trend"])
    trend = dict(d=ds, v=[[v["trend"][d].get(t) for d in ds] for t in order])
    bt = ROOT / "reports" / "backtest.json"
    out = dict(
        season=f"{SEASON}-{(SEASON + 1) % 100:02d}", updated=now.strftime("%Y-%m-%dT%H:%M:%SZ"), sims=20000, simsd=SIM_SD, cal=CAL, mu=r4(R.mu[0]),
        teams=[dict(n=teams[t], s=info[t]["short"] or teams[t], ab=info[t]["ab"], c="#" + (info[t]["color"] or "777777"), o=r4(R.to[D.teams[t]]), d=r4(R.td[D.teams[t]])) for t in order],
        P=P, X=X, fx=fixtures, res=results, table=table, trend=trend, n=dict(matches=len(D.matches), shots=int(sum(len(m["shots"]) for m in D.matches)), players=int((R.mins > 1).sum())),
        bt=json.loads(bt.read_text()) if bt.exists() else None)
    site = ROOT / "site"
    site.mkdir(exist_ok=True)
    (site / "data.js").write_text("window.PLM=" + json.dumps(out, ensure_ascii=False, separators=(",", ":")) + ";", encoding="utf8")
    shutil.copy(Path(__file__).parent / "template.html", site / "index.html")
