"""Player ratings: a ridge (Bayesian) Poisson plus-minus on expected goals.

log(chances per 90) = league level + home + game state + men on pitch
                    + sum of 11 attack ratings - sum of 11 defence ratings
player rating       = what his individual stats, minutes and league suggest + his own on-pitch residual
"""
import numpy as np
import scipy.sparse as sp
from .config import DOMESTIC, P

NL = len(DOMESTIC) + 1            # + "other"


def features(D, asof, pr):
    """Shrunk per-90 individual stats, known strictly before `asof` (ordinal day)."""
    b = D.box[(D.box[:, 2] < asof) & (D.box[:, 2] >= asof - pr["window"])]
    w = .5 ** ((asof - b[:, 2]) / pr["hl_box"])
    i = b[:, 0].astype(int)
    S = lambda c, ww=w: np.bincount(i, ww * (b[:, c] if c is not None else 1), D.n)
    mins = S(4) / 90
    out = np.zeros((D.n, 0))
    cols = []
    for c in (6, 7):              # npxG, xA
        tot = S(c)
        pm = np.array([tot[D.group == g].sum() / max(mins[D.group == g].sum(), 1) for g in range(4)])
        cols.append((tot + pr["k_box"] * pm[D.group]) / (mins + pr["k_box"]) - pm[D.group])
    # how much of his team's recent football he plays (managers pick good players)
    rec = b[:, 2] >= asof - 365
    mm = np.bincount(i[rec], b[rec, 4], D.n) / 97
    share = mm / (mm + 0) if False else np.clip(mm / 34, 0, 1.1)
    cols.append(share - .5)
    # league the minutes came in
    lg = D.mlg[b[:, 1].astype(int)]
    L = np.zeros((D.n, NL))
    k = lg >= 0
    np.add.at(L, (i[k], lg[k]), (w * b[:, 4])[k])
    tot = L.sum(1)
    L[tot > 0] /= tot[tot > 0][:, None]
    L[tot == 0, NL - 1] = 1
    return np.column_stack(cols), L, mins


class Fit:
    pass


def fit(D, asof, pr=None, warm=None, iters=3):
    pr = {**P, **(pr or {})}
    keep = (D.day < asof) & (D.day >= asof - pr["window"]) & (D.min > 0)
    ridx = np.flatnonzero(keep)
    nr = len(ridx)
    remap = np.full(len(D.day), -1)
    remap[ridx] = np.arange(nr)
    F, L, mins = features(D, asof, pr)
    n = D.n

    def pm(ii, rr):
        k = remap[rr] >= 0
        return sp.csr_matrix((np.ones(k.sum(), np.float32), (remap[rr][k], ii[k])), (nr, n))
    XO, XD = pm(D.oi, D.or_), pm(D.di, D.dr)
    grp = np.eye(4)[D.group]
    Fo = np.column_stack([F, grp[:, 1:] , L[:, 1:]])          # attack: GK and PL are the reference
    Fd = np.column_stack([F[:, 2:], L[:, 1:]])
    ZO, ZD = XO @ Fo, XD @ Fd
    # centre group columns: always eleven men, so only the mix matters
    mi = D.mi[ridx]
    lg = D.mlg[mi]
    LG = np.zeros((nr, NL))
    LG[np.arange(nr), np.where(lg < 0, NL - 1, lg)] = 1
    home = np.where(D.neutral[mi], 0, np.where(D.away[ridx], -.5, .5))
    sd, md = D.sd[ridx], D.md[ridx]
    fx = np.column_stack([LG, home, sd == -2, sd == -1, sd == 1, sd == 2, md])
    cols = [XO, XD, sp.csr_matrix(ZO), sp.csr_matrix(ZD), sp.csr_matrix(fx.astype(float))]
    lam = np.concatenate([np.full(n, pr["lam_o"]), np.full(n, pr["lam_d"]),
                          np.full(Fo.shape[1], pr["lam_f"]), np.full(Fd.shape[1], pr["lam_f"]), np.full(fx.shape[1], .01)])
    nteam = 0
    if pr["lam_t"]:
        side = np.where(D.away[ridx], D.tm[mi, 1], D.tm[mi, 0]); opp = np.where(D.away[ridx], D.tm[mi, 0], D.tm[mi, 1])
        nteam = D.nt
        T = lambda x: sp.csr_matrix((np.ones(nr), (np.arange(nr), x)), (nr, nteam))
        cols += [T(side), T(opp)]
        lam = np.concatenate([lam, np.full(2 * nteam, pr["lam_t"])])
    X = sp.hstack(cols, format="csr")
    XT = X.T.tocsr()
    X2 = X.multiply(X).T.tocsr()
    t = D.min[ridx] / 90
    y = pr["w_xg"] * D.xg[ridx] + (1 - pr["w_xg"]) * D.gl[ridx]
    dec = .5 ** ((asof - D.day[ridx]) / pr["hl"])
    m = X.shape[1]
    th = np.zeros(m) if warm is None or len(warm) != m else warm.copy()
    if warm is None or len(warm) != m:
        th[2 * n + Fo.shape[1] + Fd.shape[1]:][:NL] = np.log(1.25)
    for it in range(iters if warm is not None else iters + 3):
        eta = np.clip(X @ th, -4, 3)
        mu = t * np.exp(eta)
        W = dec * mu
        g = XT @ (dec * (y - mu)) - lam * th
        diag = X2 @ W + lam
        # preconditioned conjugate gradient for the Newton step
        x = np.zeros(m); r = g.copy(); z = r / diag; p = z.copy(); rz = r @ z; r0 = rz
        for _ in range(60):
            Ap = XT @ (W * (X @ p)) + lam * p
            a = rz / (p @ Ap)
            x += a * p; r -= a * Ap
            z = r / diag; rn = r @ z
            if rn < 1e-5 * r0:
                break
            p = z + rn / rz * p; rz = rn
        th += x
        if r0 < 1e-3:
            break
    R = Fit()
    a = 2 * n
    go = th[a:a + Fo.shape[1]]; gd = th[a + Fo.shape[1]:a + Fo.shape[1] + Fd.shape[1]]
    R.prior_o = Fo @ go; R.prior_d = -(Fd @ gd)
    R.off = R.prior_o + th[:n]; R.dfn = R.prior_d - th[n:2 * n]
    f0 = a + Fo.shape[1] + Fd.shape[1]
    R.mu = th[f0:f0 + NL]; R.home = th[f0 + NL]; R.sd = th[f0 + NL + 1:f0 + NL + 5]; R.md = th[f0 + NL + 5]
    R.go, R.gd, R.th, R.mins, R.asof = go, gd, th, mins, asof
    e = f0 + fx.shape[1]
    R.to = th[e:e + nteam] if nteam else None
    R.td = -th[e + nteam:e + 2 * nteam] if nteam else None
    # shot-stopping: goals prevented against post-shot xG, heavily shrunk
    b = D.box[(D.box[:, 2] < asof) & (D.box[:, 2] >= asof - 3 * 365) & (D.box[:, 12] > 0)]
    i = b[:, 0].astype(int)
    faced, conc = np.bincount(i, b[:, 12], n), np.bincount(i, b[:, 13], n)
    R.gk = np.log((conc + pr["k_gk"]) / (faced + pr["k_gk"]))          # <0 is good
    b = D.box[(D.box[:, 2] < asof) & (D.box[:, 2] >= asof - 3 * 365) & (D.box[:, 6] > 0)]
    i = b[:, 0].astype(int)
    R.fin = (np.bincount(i, b[:, 8], n) + pr["k_fin"]) / (np.bincount(i, b[:, 6], n) + pr["k_fin"])
    return R
