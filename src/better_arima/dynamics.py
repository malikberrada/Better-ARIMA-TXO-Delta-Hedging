"""Filtered physical dynamics. All regression fits stop before the outcome to forecast."""

from itertools import product

import numpy as np
from numpy.polynomial.hermite import hermgauss
from scipy.special import ndtr


def parameters(ret):
    v = np.mean(ret**2)
    for fast, rho, lever, mark, sig, sk, jump, ar, calm in product(
        [0.3, 0.72],
        [(0.94, 0.991), (0.975, 0.998)],
        [0.2, 0.65],
        [(0.018, 0.81), (0.045, 0.935)],
        [1.6, 2.25],
        [0.045, 0.115],
        [0.004, 0.018],
        [(0.0, -0.13), (0.05, -0.24), (-0.04, 0.04)],
        [0.68, 0.87],
    ):
        yield [v, fast, *rho, lever, *mark, sig, sk, jump, *ar, calm]


def estimate(engine, returns, train, progress):
    a = np.array(list(parameters(returns[1:train])))
    loss = []
    for s in progress.track(range(0, len(a), 256), "04/10 Markov GJR MLE"):
        loss.append(engine.evaluate(4, a[s : s + 256], returns[:train]).ravel())
    scores = np.concatenate(loss)
    p = a[np.argmin(scores)]
    states = engine.evaluate(5, p[None, :], returns)[0, 1:].reshape(-1, 4)
    return p, states, np.column_stack([a, scores])


def components(r, p, state):
    """Twelve conditional normal components at t for the return from t to t+1."""
    prior = p[5] + (p[6] - p[5]) * state[:, 2]
    h = p[1] * state[:, 0] + (1 - p[1]) * state[:, 1]
    u = p[8]
    scale = np.sqrt((1 - u) + u * (1.65**2 + 1.30**2) - (1.30 * u) ** 2)
    parts = []
    for s in range(2):
        sig = np.sqrt(h) * (p[7] if s else p[12])
        lam = p[9] * (4 if s else 1)
        z0 = np.exp(-lam)
        for a in range(2):
            mu = p[10 + s] * r + sig * ((-1.30 if a else 0.0) + 1.30 * u) / scale
            sd = sig * (1.65 if a else 1.0) / scale
            for j, wt in enumerate((z0, z0 * lam, 1 - z0 * (1 + lam))):
                prob = (prior if s else 1 - prior) * wt * (u if a else 1 - u)
                parts.append((prob, mu - 0.016 * j, sd**2 + j * 0.021**2))
    parts = np.array(parts).transpose(1, 2, 0)
    w, m, v = parts
    if not (np.all(w >= 0) and np.allclose(w.sum(axis=1), 1.0)):
        raise ArithmeticError("Bad mixture")
    return w, m, v


def martingale(w, m, v, tilt=-4.0):
    """Esscher tilt and log moment correction, one step on the forward numeraire."""
    q = w * np.exp(tilt * m + 0.5 * tilt * tilt * v)
    q = q / q.sum(axis=-1, keepdims=True)
    a = m + tilt * v
    shift = np.log((q * np.exp(a + 0.5 * v)).sum(axis=-1, keepdims=True))
    return q, a - shift, v


def regime_features(r, p, state, tilt):
    mix = components(r, p, state)
    q, b, v = martingale(*mix, tilt)
    prob = state[:, 2]
    # A risk-neutral left-tail diagnostic. Final option valuations use calibrated SSVI.
    tail = np.sum(q * ndtr((np.log(0.98) - b) / np.sqrt(v)), axis=1)
    defect = float(np.max(np.abs(np.sum(q * np.exp(b + v * 0.5), axis=1) - 1)))
    if defect > 1e-11:
        raise ArithmeticError("Moment correction failed")
    stress = p[5] + (p[6] - p[5]) * prob
    aux = np.column_stack(
        [
            np.log(state[:, :2] * 252) * 0.5,
            np.clip(r * 100, -6, 6),
            np.maximum(-r * 100, 0).clip(0, 6),
            tail,
        ]
    )
    return mix, stress, aux, defect


def nodes(mix, order):
    w, m, v = mix
    a, g = hermgauss(order)
    ret = m[:, :, None] + np.sqrt(2 * v[:, :, None]) * a
    pr = w[:, :, None] * g / np.sqrt(np.pi)
    return ret.reshape(len(w), -1), pr.reshape(len(w), -1)


def residuals(d):
    # Hannan-Rissanen stage 1: lagged errors from a causal preliminary AR(5).
    e = d.copy()
    for i in range(40, len(d), 21):
        y = d[5:i]
        ix = np.arange(5, i)[:, None] - np.arange(1, 6)
        X = d[ix].transpose(2, 0, 1)
        h = X.transpose(0, 2, 1)
        b = np.linalg.solve(h @ X + 0.025 * np.eye(5), h @ y.T[:, :, None])[:, :, 0]
        stop = min(i + 21, len(d))
        lag = d[np.arange(i, stop)[:, None] - np.arange(1, 6)]
        e[i:stop] -= np.einsum("ilf,fl->if", lag, b)
    return e


def forecast(z, r, stress, aux, start, progress, window=756, ridge=60):
    """Direct one-step MS-ARIMAX forecasting using predicted state probabilities.
    Returns static coefficients for forecast x + drift + l*r_pct + a*abs(r_pct).
    Unknown future moves are integrated away when computing ex ante prices/deltas.
    """
    d = np.diff(z, axis=0, prepend=z[:1])
    eps = residuals(d)
    base = np.zeros_like(z)
    coef = np.zeros((len(z), 3, z.shape[1]))
    for stop in progress.track(range(start, len(z), 21), "05/10 Rolling ARIMA + MS"):
        tr = np.arange(max(40, stop - window), stop)
        te = np.arange(stop, min(stop + 21, len(z)))
        # Outcomes from indices tr+1 <= stop are available at the fit close.
        y = d[tr + 1]
        for j in range(5):
            a = np.column_stack([d[:, j], eps[:, j]])
            b = np.linalg.solve(
                a[tr].T @ a[tr] + np.diag([0.025, 0.025]), a[tr].T @ y[:, j]
            )
            base[te, j] = a[te] @ np.clip(b, -0.97, 0.97)
        # Coupled factor differences and MA proxies, plus two-speed risk and tail features.
        X = np.column_stack([d, eps, z, aux])
        X = (X - X[tr].mean(axis=0)) / np.maximum(X[tr].std(axis=0), 0.005)
        X = np.column_stack([np.ones(len(r)), np.clip(X, -6, 6)])
        # Covariates shared across regimes and interactions with filtered next stress.
        sm = stress[tr].mean()
        h = ((stress - sm) / max(0.15, stress[tr].std())).clip(-2, 3)[:, None]
        D = np.column_stack([X, h * X])
        # At training dates only, contemporaneous same-contract return proxy is observed.
        move = (100 * r[tr + 1]).clip(-7, 7)
        G = np.column_stack([move, np.abs(move)])
        A = np.column_stack([D[tr], G, h[tr] * G])
        penalty = np.full(A.shape[1], float(ridge))
        penalty[0] = 0.01
        penalty[-4:] = [10, 22, 55, 55]
        B = np.linalg.solve(A.T @ A + np.diag(penalty), A.T @ y)
        coef[te, 0] = D[te] @ B[:-4]
        coef[te, 1:] = B[-4:-2] + h[te, :, None] * B[-2:]
    return base, coef


def response(z, coef, ret, alpha):
    """Broadcast a common shock to ALL maturities of the same surface."""
    u = np.clip(ret * 100, -7, 7)[..., None]
    d = coef[..., 0, :] + coef[..., 1, :] * u + coef[..., 2, :] * np.abs(u)
    return z + alpha * np.clip(d, -0.6, 0.6)
