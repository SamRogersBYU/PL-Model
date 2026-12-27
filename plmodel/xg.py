"""Expected goals per shot, from ESPN's shot location and description. Fitted once, stored in data/xg.json."""
import json, math
from pathlib import Path
import numpy as np

FILE = Path(__file__).resolve().parent.parent / "data" / "xg.json"
SITS = ["tb", "fb", "cor", "set", "cr", "hd", "fk"]
PLACES = ["bottom left", "bottom right", "top left", "top right", "top centre", "high centre", "centre of the goal", "bottom centre"]
PEN = 0.78


def geom(x, y):
    dx = max(x, .004) * 52.5            # x: share of the half's length from the goal line
    dy = (y - .5) * 68
    dist = math.hypot(dx, dy)
    ang = math.atan2(7.32 * dx, dx * dx + dy * dy - 3.66 ** 2)
    if ang < 0:
        ang += math.pi
    return dist, ang


def feats(s, post=False):
    _, _, sh, ast, x, y, body, sit, out, place = s
    if x is None or y is None:
        x, y = .25, .5
    d, a = geom(x, y)
    h = body == "h"
    f = [1, d / 10, math.log(d + 1), a, h, h * d / 10, h * a, ast is not None and sit != "fk"] + [sit == k for k in SITS]
    if post:
        f += [place == p for p in PLACES]
    return f


class Model:
    def __init__(self):
        c = json.loads(FILE.read_text())
        self.w, self.p = np.array(c["xg"]), np.array(c["psxg"])

    def match(self, m):
        """-> xg and post-shot xg for every shot in a match (own goals 0)."""
        n = len(m["shots"])
        xg, ps = np.zeros(n), np.zeros(n)
        for i, s in enumerate(m["shots"]):
            if s[7] == "own":
                continue
            on = s[8] in "GS"
            if s[7] == "pen":
                xg[i] = PEN
                ps[i] = .84 if on else 0
                continue
            xg[i] = 1 / (1 + math.exp(-np.dot(self.w, np.array(feats(s), float))))
            if on:
                ps[i] = 1 / (1 + math.exp(-np.dot(self.p, np.array(feats(s, True), float))))
        return xg, ps


def fit(matches):
    from sklearn.linear_model import LogisticRegression
    S = [s for m in matches for s in m["shots"] if s[7] not in ("own", "pen")]
    X = np.array([feats(s) for s in S], float)
    y = np.array([s[8] == "G" for s in S])
    a = LogisticRegression(C=10, fit_intercept=False, max_iter=2000).fit(X, y)
    O = [s for s in S if s[8] in "GS"]
    XO = np.array([feats(s, True) for s in O], float)
    yo = np.array([s[8] == "G" for s in O])
    b = LogisticRegression(C=10, fit_intercept=False, max_iter=2000).fit(XO, yo)
    FILE.write_text(json.dumps(dict(xg=a.coef_[0].round(5).tolist(), psxg=b.coef_[0].round(5).tolist())))
    from sklearn.metrics import roc_auc_score, log_loss
    p = a.predict_proba(X)[:, 1]
    q = b.predict_proba(XO)[:, 1]
    return dict(n=len(S), auc=roc_auc_score(y, p), ll=log_loss(y, p), mean=p.mean(), act=y.mean(), ps_auc=roc_auc_score(yo, q))
