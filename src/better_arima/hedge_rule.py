"""Fixed one-session hedge. No next-day variable enters a decision.

Lags are in trading sessions. The historical covariance is only consumed after
the exit has been observed. Model coefficients are frozen across replications.
"""

import numpy as np
import pandas as pd

from . import dynamics
from .surface import decode

ALPHA = 0.75
RATE = 0.01
ORDER = 9
BOOTSTRAP = 19999
BLOCK = 10
SEED = 20261223
REFERENCES = ("black", "hw")


def ew(values, half):
    return pd.Series(values).ewm(halflife=half, adjust=False).mean().to_numpy()


def planning_gap(dates):
    # Proxy observable at t. A holiday or emergency closing never enters the hedge.
    wd = pd.to_datetime(np.asarray(dates), format="%Y%m%d").dayofweek.to_numpy()
    return np.where(wd == 4, 3, np.where(wd == 5, 2, 1))


def sensitivity(vega, F, t):
    return np.asarray(vega) / (np.asarray(F) * np.sqrt(np.asarray(t)))


def feedback(pairs, dates, r, z):
    # r[i] spans i-1 to i. z[i] is calibrated using quotes available on i.
    vol = np.exp(z[:, 0])
    scale = vol / 16.0
    nr = np.clip(r / np.clip(scale, 0.004, 0.04), -2.0, 2.0)
    dz = np.clip(np.diff(z[:, 0], prepend=z[0, 0]), -0.3, 0.3)
    beta = 16 * np.sqrt(21 / 365) * ew(nr * dz, 10) / np.maximum(ew(nr**2, 10), 0.10)
    leverage = 0.32 * np.clip(beta, -0.70, 0.40)
    trend = 0.10 * ew(nr, 2) + 0.04 * np.minimum(nr, 0.0)
    ix = pairs.idx.to_numpy(dtype=int)
    if not np.array_equal(pairs.next.values, dates[ix + 1]):
        raise ValueError("Each residual must span exactly one trading session")
    f = pairs.F.values
    v = sensitivity(pairs.vega, f, pairs.t)
    move = (pairs.F1.values - f) / (f * scale[ix])
    x = move * v
    y = (
        pairs.mid1.values
        - pairs.cash.values
        - pairs.delta.values * (pairs.F1.values - f)
    ) / (f * scale[ix])
    weight = (
        np.minimum(1.0, 3.0 / np.maximum(np.abs(move), 0.1)) ** 2
        / np.bincount(ix, minlength=len(r))[ix]
    )
    ok = pairs.liquid.to_numpy(bool)

    def totals(values):
        daily = np.bincount(
            ix, weights=np.where(ok, weight * values, 0.0), minlength=len(r)
        )
        # Outcome for row i is known at i+1, never at i.
        return np.r_[0.0, ew(daily, 252)[:-1]]

    response = np.clip(totals(x * y) / (totals(x * x) + 0.004), -0.35, 0.18)
    return np.stack([response, leverage, trend], axis=1)


def quadrature(book, z, coef, node, eng, rate=RATE, mode="full"):
    """C++ / CUDA op 3. Inputs intentionally restricted to a t-only book."""
    ids = book.idx.to_numpy(dtype=int)
    unique, group = np.unique(ids, return_inverse=True)
    moves, weights = [a[unique] for a in node]
    state = z[unique, None, :]
    if mode == "full":
        scenario = dynamics.response(state, coef[unique, None, :, :], moves, ALPHA)
    elif mode == "frozen":
        scenario = np.broadcast_to(state, moves.shape + (5,))
    else:
        raise ValueError(mode)
    tab = np.concatenate(
        [np.exp(moves)[..., None], weights[..., None], decode(scenario)], axis=2
    )
    gap = planning_gap(book.date.values)
    horizon = (book.days.values - gap) / 365.0
    if np.any(horizon <= 0):
        raise ValueError("Contract expires before the planned end of the hedge")
    cash = book.mid.values * np.exp(rate * gap / 365.0)
    mat = np.column_stack(
        [
            book.F,
            book.K,
            horizon,
            book.cp,
            np.full(len(book), rate),
            cash,
            group.ravel(),
        ]
    )
    return eng.evaluate(3, mat, tab)[:, 1]


INPUTS = ["date", "idx", "F", "K", "days", "cp", "mid", "iv", "delta", "t", "vega"]


def compute(book, state, hq):
    """Apply the fixed hedge and return counterfactuals without refitting."""
    v = sensitivity(book.vega, book.F, book.t)
    b, l, m = state[book.idx.to_numpy(dtype=int)].T
    d = book.delta.to_numpy()
    empirical = 0.25 * v * b
    iv_term = -0.1 * v * book.iv.to_numpy()
    reaction = 0.125 * v * l
    signal = v * m
    quad = 0.125 * (np.asarray(hq) - d)

    def compose(dx):
        return d + np.clip(dx, -0.12, 0.12)

    total = empirical + iv_term + reaction + signal + quad
    return dict(
        adaptive=compose(total),
        no_quad=compose(total - quad),
        no_trend=compose(total - signal),
        no_history=compose(total - empirical),
        no_leverage=compose(total - reaction),
        no_iv_term=compose(total - iv_term),
    )
