"""From two scoring rates to scorelines, results and win probabilities."""
import numpy as np
from math import lgamma

MAXG = 10
_LF = np.array([lgamma(k + 1) for k in range(MAXG + 1)])
_K = np.arange(MAXG + 1)


def grid(lh, la, rho):
    ph = np.exp(_K * np.log(lh) - lh - _LF); pa = np.exp(_K * np.log(la) - la - _LF)
    g = np.outer(ph, pa)
    g[0, 0] *= 1 - lh * la * rho; g[0, 1] *= 1 + lh * rho; g[1, 0] *= 1 + la * rho; g[1, 1] *= 1 - rho
    return g / g.sum()


def wdl(lh, la, rho):
    g = grid(lh, la, rho)
    return np.array([np.tril(g, -1).sum(), np.trace(g), np.triu(g, 1).sum()])
