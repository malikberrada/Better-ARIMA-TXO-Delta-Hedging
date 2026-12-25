"""Ridge updates calibrated once on the chronological validation set."""

import numpy as np

from .projection import panel


def terms(o):
    # Each column is observable when the corresponding forecast is issued.
    v = (o.vega / o.F / np.sqrt(o.t)).values
    d = np.where(o.cp.values > 0, o.delta, o.delta + 1.0)
    w = np.column_stack([v, v * d, v * d * d])
    t = (o.mid - o.p0ssvi).values
    pre = np.column_stack(
        [o.pre_iv - o.mid, o.pre_hybrid - o.pre_iv, t, o.pre_arima - o.pre_ssvi]
    )
    hedge = np.column_stack([o.hedge_hybrid - o.delta, o.hedge_hw - o.delta, w])
    move = (o.F1 - o.F).values[:, None]
    cond = np.column_stack(
        [
            o.cond_hybrid - o.cond_iv,
            t,
            o.cond_arima - o.cond_ssvi,
            w * move,
            w * np.abs(move),
            o.vega * o.gap / 365.0,
        ]
    )
    return {"pre": pre, "cond": cond, "hedge": hedge}


def fit(o, drop=False):
    mats = terms(o)
    out = {}
    for task, X in mats.items():
        if task == "pre":
            y = (o.mid1 - o.mid).values
        elif task == "cond":
            y = (o.mid1 - o.cond_iv).values
        else:
            dF = (o.F1 - o.F).values
            y = (o.mid1 - o.cash - o.delta * dF).values
            X = X * dF[:, None]
        if drop:
            X = X.copy()
            X[:, {"pre": [1, 3], "hedge": [0], "cond": [0, 2]}[task]] = 0.0
        scl = np.maximum(np.sqrt(np.mean(X**2, axis=0)), 1e-8)
        A = X / scl
        b = (
            np.linalg.solve(A.T @ A + 0.018 * len(A) * np.eye(A.shape[1]), A.T @ y)
            / scl
        )
        out[task] = b
    return out


def apply(o, b, mix, rate, pr, diag, grid="local", name="opt", prefix="07/10"):
    # Project BEFORE discarding missing and illiquid outcomes. Neither the day-t
    # grid nor eligibility can depend on the next option book.
    m = terms(o)
    o["hedge_" + name] = o.delta.values + m["hedge"] @ b["hedge"]
    w, mu, v = mix
    avgf = o.F.values * np.sum(w * np.exp(mu + 0.5 * v), axis=1)[o.idx.values]
    for task, f, base in [
        ("pre", avgf, o.mid.values),
        ("cond", o.F1.values, o.cond_iv.values),
    ]:
        raw = base + m[task] @ b[task]
        if name == "opt":
            o[task + "_raw"] = raw
        vals, stats = panel(o, raw, f, rate, pr, f"{prefix} QP {name} {task}", grid)
        o[task + "_" + name] = vals
        diag["qp_" + name + "_" + task] = {
            "days": len(stats),
            "corrected_days": int(sum(stats[:, 2] > 1.0e-12)),
            "before_max": float(stats[:, 2].max()),
            "after_max": float(stats[:, 3].max()),
            "max_price_change": float(np.abs(vals - raw).max()),
        }
