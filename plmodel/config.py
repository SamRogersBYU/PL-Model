"""Every tunable number in one place."""
SEASON = 2026                      # 2026-27
PL = "eng.1"
DOMESTIC = ["eng.1", "eng.2", "esp.1", "ger.1", "ita.1", "fra.1", "ned.1", "por.1"]
CUPS = ["uefa.champions", "uefa.europa", "uefa.europa.conf", "eng.league_cup"]
LEAGUES = DOMESTIC + CUPS
FIRST_SEASON = 2022

P = dict(
    window=1100,      # days of history used
    hl=320,           # on-pitch results: half-life in days
    hl_box=400,       # individual stats: half-life in days
    k_box=16,         # matches of average play mixed into each player's per-90 stats
    lam_o=140, lam_d=140,   # shrinkage of each player's own on-pitch residual
    lam_f=20,         # shrinkage of the individual-stat weights
    lam_t=30,         # shrinkage of the club effect players do not explain (manager, system)
    w_xg=.8,          # target = 80% expected goals + 20% goals
    k_gk=60, k_fin=40,
)

# goals = exp(a + b*(rating sum - c) +- home/2 + gk*shot-stopping); fitted on 2024-25 and 2025-26
CAL = dict(a=.138, b=.89, c=0.0, home=.14, gk=.38, rho=-.07)
SIMS = 20000
SIM_SD = .18                       # how far a club's true attack/defence may sit from its rating for the rest of the season
