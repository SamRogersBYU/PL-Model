"""Slow, offline: python pl.py backtest. Weekly refits over three seasons (about 10 minutes)."""
import json
from . import backtest, pipeline, ratings, stints, store
from .config import P, PL

# Measured on 2024-25 to 2026-27 against the finished model; see README.
FACTORS = [
    ["Player line-ups", "In", "Knowing the starting XI improves log loss from 1.001 to 0.992."],
    ["Official expected goals", "In", "Scaling chances to Opta's match totals improves log loss by 0.002."],
    ["Rest and congestion", "Out", "Teams on 3 days' rest or less scored 6% more than predicted, plus or minus 26%: no measurable effect."],
    ["Club-specific home edge", "Out", "A club's extra home edge one season says nothing about the next (correlations -0.18 and +0.22)."],
    ["New manager effect", "Out", "First 90 days: 4% fewer goals scored, 7% more conceded, both within noise."],
    ["Promoted-team penalty", "Out", "Helped in 2024-25, then made both 2025-26 and 2026-27 worse. Player ratings already carry the league gap."],
]


def main():
    D = stints.Data(store.all_matches(), json.loads(pipeline.OPTA.read_text()))
    fits, odds, warm = {}, {}, None
    for s in (2024, 2025, 2026):
        odds[s] = pipeline.closing(s, {})
        cur = None
        for d in sorted({int(D.mday[i]) for i, m in enumerate(D.matches) if m["lg"] == PL and m["season"] == s}):
            if cur is None or d >= cur + 5:
                cur = d
                R = ratings.fit(D, d, P, warm, iters=2)
                warm, R.th = R.th, None
                fits[d] = R
        print("refits done", s, flush=True)
    save(D, fits, odds)


def save(D, fits, odds):
    r = backtest.report(D, fits, odds)
    r["factors"] = FACTORS
    out = pipeline.ROOT / "reports"
    out.mkdir(exist_ok=True)
    (out / "backtest.json").write_text(json.dumps(r))
    L = ["Walk-forward backtest: each match predicted only from earlier matches.",
         "Log loss and RPS: lower is better. Market = average closing 1X2 odds, margin removed (football-data.co.uk).", ""]
    L.append(f"{'Information':22s} {'Season':9s} {'n':>4s} {'log loss':>9s} {'market':>8s} {'RPS':>7s} {'market':>7s} {'pick right':>10s} {'market':>7s}")
    for x in r["rows"]:
        L.append(f"{x['mode']:22s} {x['s']:9s} {x['n']:4d} {x['ll']:9.4f} {x['mll']:8.4f} {x['rps']:7.4f} {x['mrps']:7.4f} {x['hit']:10.1%} {x['mhit']:7.1%}")
    L += ["", "Calibration (matchday squad known): predicted vs actual frequency"] + [f"{a:3d}-{b:3d}%  n={n:4d}  predicted {p:.1%}  actual {q:.1%}" for a, b, n, p, q in r["cal"]]
    L += ["", "Factors tested"] + [f"{a:26s} {b:4s} {c}" for a, b, c in FACTORS]
    (out / "backtest.txt").write_text("\n".join(L) + "\n")
    print("\n".join(L))
