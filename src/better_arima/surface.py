"""Constrained square-root SSVI, Black-76 and a causal, same-expiry data join."""

import numpy as np
import pandas as pd

from .backend import Engine

LO = np.array([0.035, 0.035, 0.035, -0.975, 0.008])
HI = np.array([1.4, 1.4, 1.4, 0.975, 1.39])


def decode(x):
    """Transformed factors (3 log forward vols, rho, eta) -> pricing coefficients."""
    z = np.array(x, dtype=float, copy=True)
    z[..., :3] = np.exp(np.clip(z[..., :3], np.log(LO[0]), np.log(HI[0])))
    z = np.clip(z, LO, HI)
    z[..., :3] **= 2
    return z


def check_params(p):
    a = np.asarray(p, dtype=float)
    if a.shape[-1] != 5 or not np.isfinite(a).all():
        raise ValueError("Invalid SSVI parameters")
    m = 1 + np.abs(a[..., 3])
    if (
        np.any(a[..., :3] <= 0)
        or np.any(m >= 2)
        or np.any(a[..., 4] <= 0)
        or np.any(a[..., 4] * m >= 4)
        or np.any(a[..., 4] ** 2 * m > 4)
    ):
        raise ValueError("Outside the sufficient static no-arbitrage domain")
    return a


def price(F, K, T, cp, params, r=0.01, device="cpu"):
    """Scalar or broadcast pricing. T in ACT/365 years, call=1, put=-1."""
    a = check_params(params)
    shapes = np.broadcast_arrays(F, K, T, cp, r, *np.moveaxis(a, -1, 0))
    x = np.stack(shapes, axis=-1)
    if np.any(x[..., :3] <= 0) or np.any(np.abs(x[..., 3]) != 1):
        raise ValueError("F,K,T>0, cp=+1 or -1")
    with Engine(device) as engine:
        y = engine.evaluate(2, x.reshape(-1, 10)).reshape(x.shape[:-1] + (7,))
    return dict(
        zip(
            ["price", "delta", "gamma", "iv", "vega_black", "theta", "rho_rate"],
            np.moveaxis(y, -1, 0),
        )
    )


def _design(t):
    return np.column_stack(
        (
            np.minimum(t, 21 / 365),
            np.clip(t - 21 / 365, 0, 29 / 365),
            np.maximum(t - 50 / 365, 0),
        )
    )


def _res(z, A, t, k):
    var = z[:3] ** 2
    a = A @ var
    c = k / np.sqrt(a * (1 + a))
    r, e = z[3:]
    u = e * c
    b = np.sqrt(1 + u * (u + 2 * r))
    h = 0.5 * (1 + r * u + b)
    iv = np.sqrt(a * h / t)
    hu = 0.5 * (r + (u + r) / b)
    v = 0.5 / (t * iv)
    dtheta = v * (h - hu * u * 0.5 * (1 + 2 * a) / (1 + a))
    J = np.empty((len(t), 5))
    J[:, :3] = dtheta[:, None] * A * (2 * z[:3])
    J[:, 3] = v * a * 0.5 * u * (1 + 1 / b)
    J[:, 4] = v * a * hu * c
    return iv, J


def fit_slice(rows):
    """Joint fit over all expirations on one date. Damped Gauss-Newton, Cauchy IRLS."""
    t, k, iv, spread, vega = rows.T
    A = _design(t)
    atm = float(np.clip(np.median(iv[np.argsort(np.abs(k))[:10]]), 0.04, 1.1))
    target = np.array([atm, atm, atm, -0.55, 0.40])
    z = target.copy()
    weights = np.clip(vega / np.maximum(spread, 2), 20, 2500)
    weights = np.sqrt(weights / np.mean(weights))
    reg = np.array([0.08, 0.14, 0.22, 0.018, 0.016])
    lam = 0.002

    def ev(z):
        model, j = _res(z, A, t, k)
        err = model - iv
        loss = np.sum(weights * 0.02**2 * np.log1p((err / 0.02) ** 2)) + np.sum(
            (reg * (z - target)) ** 2
        )
        return loss, j, err

    loss, j, err = ev(z)
    for _ in range(24):
        w = weights / (1 + (err / 0.02) ** 2)
        H = (j.T * w) @ j + np.diag(reg**2)
        grad = j.T @ (w * err) + reg**2 * (z - target)
        step = np.linalg.solve(H + lam * np.diag(H.diagonal()), grad)
        trial = np.clip(z - step, LO, HI)
        if np.max(np.abs(trial - z)) < 2e-7:
            break
        val, d, r = ev(trial)
        if val < loss:
            z = trial
            loss, j, err = val, d, r
            lam = max(0.000001, lam * 0.3)
        else:
            lam *= 8
    return np.r_[np.log(z[:3]), z[3:]], np.sqrt(np.mean(err**2))


def prepare(x, engine, rate, progress):
    x, closes = x
    dates = np.sort(closes.date.unique())
    days = pd.to_datetime(dates, format="%Y%m%d")
    dd = np.diff(days.values).astype("timedelta64[D]").astype(int)
    # Use the same, still-active contract on both legs, no artificial rollover return.
    mat = closes.pivot(index="date", columns="series", values="close")
    a = mat.values
    mask = np.isfinite(a[:-1]) & np.isfinite(a[1:])
    if not np.all(mask.any(axis=1)):
        raise ValueError("No common future over a session boundary")
    i = np.arange(len(dd))
    j = np.argmax(mask, axis=1)
    returns = np.r_[0.0, np.log(a[i + 1, j] / a[i, j])]
    filt = (
        (x.cp * x.k >= 0)
        & (x.days.between(5, 95))
        & (x.mid >= 2)
        & (x.ask - x.bid <= np.maximum(2.5, 0.2 * x.mid))
        & (x.fa - x.fb <= np.maximum(9, 0.0007 * x.F))
        & (x.volume > 0)
    )
    q = x.loc[filt].copy()
    q["idx"] = np.searchsorted(dates, q.date)
    b = np.column_stack([q.F, q.K, q.t, q.cp, np.full(len(q), rate), q.mid])
    ys = []
    for start in progress.track(range(0, len(b), 32768), "02/10 Black IV + Greeks"):
        ys.append(engine.evaluate(0, b[start : start + 32768]))
    vals = np.vstack(ys)
    q["iv"] = vals[:, 0]
    q["delta"] = vals[:, 2]
    q["vega"] = vals[:, 4]
    q = q[q.iv.between(0.025, 1.5)].copy()
    q["spread"] = q.ask - q.bid
    arrays = q[["t", "k", "iv", "spread", "vega"]].to_numpy()
    groups = q.groupby("idx").indices
    z = np.empty((len(dates), 5))
    rms = np.full(len(dates), np.nan)
    for i in progress.track(range(len(dates)), "03/10 SSVI fits"):
        ids = groups.get(i, [])
        if len(ids) < 6:
            if i == 0:
                # A fixed, causal warm start when early historical books are incomplete.
                z[i] = np.array([np.log(0.2)] * 3 + [-0.45, 0.4])
            else:
                z[i] = z[i - 1]
        else:
            z[i], rms[i] = fit_slice(arrays[ids])
    check_params(decode(z))
    # Fix eligibility before seeing the next quote. Only a valid two-sided mark is
    # required at exit. Separately quantify attrition and a tighter exit filter.
    o = q[
        (q.days.between(7, 90))
        & (q.mid >= 5)
        & (q.k.abs() <= 0.085)
        & (q.idx < len(dates) - 1)
    ].copy()
    o["next"] = dates[o.idx.values + 1]
    o["gap"] = dd[o.idx.values]
    o = o[(o.days - o.gap >= 1) & (o.gap <= 5)]
    keys = ["series", "K", "cp"]
    sel = ["date", "F", "mid", "bid", "ask", "fb", "fa", "volume"]
    nxt = x[keys + sel].rename(
        columns={k: ("next" if k == "date" else k + "1") for k in sel}
    )
    pairs = o.merge(nxt, on=keys + ["next"], how="left", validate="one_to_one")
    pairs["observed"] = pairs.mid1.notna()
    attrition = pairs.groupby("date")["observed"].agg(["size", "sum"]).reset_index()
    # Next future is observable at conditional repricing only, even if option is missing.
    fut = x.drop_duplicates(["date", "series"]).set_index(["date", "series"]).F
    f_next = fut.reindex(pd.MultiIndex.from_frame(pairs[["next", "series"]])).values
    pairs["F1"] = np.where(
        np.isfinite(f_next),
        f_next,
        pairs.F.values * np.exp(returns[pairs.idx.values + 1]),
    )
    pairs = pairs.sort_values(["date", "series", "K", "cp"]).reset_index(drop=True)
    pairs["t1"] = (pairs.days - pairs.gap) / 365
    pairs["cash"] = pairs.mid * np.exp(rate * pairs.gap / 365)
    return dates, returns, z, rms, pairs, attrition


def audit(params):
    """Sufficient conditions valid at all log-strikes and maturities."""
    a = check_params(params).reshape(-1, 5)
    return {
        "n": len(a),
        "min_forward_variance": float(a[:, :3].min()),
        "max_abs_rho": float(np.abs(a[:, 3]).max()),
        "max_wing_bound": float(np.max(a[:, 4] * (1 + np.abs(a[:, 3])))),
        "max_butterfly_bound": float(np.max(a[:, 4] ** 2 * (1 + np.abs(a[:, 3])))),
        "violations": 0,
    }
