"""Euclidean projection of normalized call curves. All strikes and calendars are coupled."""

import clarabel as cb
import numpy as np
import scipy.sparse as sp


def _constraints(labels, x):
    # Variables are c(K/F). Each curve includes endpoints (0,1) and (2.5,0).
    # On every row M@c <= b, including fixed endpoint contributions.
    ri = []
    ci = []
    data = []
    rhs = []
    prev = None

    def add(cols, vals, b=0.0):
        row = len(rhs)
        for j, v in zip(cols, vals):
            if j == -1:
                b -= v
            elif j >= 0:
                ri.append(row)
                ci.append(j)
                data.append(v)
        rhs.append(b)

    for label in np.unique(labels):
        ids = np.where(labels == label)[0]
        ids = ids[np.argsort(x[ids])]
        a = np.r_[0.0, x[ids], 2.5]
        js = np.r_[-1, ids, -2]
        if np.any(np.diff(a) <= 0):
            raise ValueError("Non-unique or out-of-range strike")
        add([ids[0]], [-1.0], x[ids[0]] - 1)
        add([ids[-1]], [-1.0])
        ratios = (a[1:-1] - a[:-2]) / (a[2:] - a[:-2])
        for k, w in enumerate(ratios):
            add(js[k : k + 3], [w - 1, 1.0, -w])
        if prev is not None:
            u, ix = prev
            # A convex earlier curve is below the later chord if it is below
            # both of its endpoints. Checking the later knots suffices.
            pointers = np.searchsorted(u, a[1:-1])
            for j, i in zip(ids, pointers):
                w = (x[j] - u[i - 1]) / (u[i] - u[i - 1])
                add([ix[i - 1], ix[i], j], [1 - w, w, -1.0])
        prev = (a, js)
    return sp.csc_matrix((data, (ri, ci)), shape=(len(rhs), len(x))), np.array(rhs)


def project_calls(label, x, c, grid="local"):
    """Return a monotone, convex family of normalized piecewise linear call functions."""
    label = np.asarray(label)
    x = np.asarray(x)
    c = np.asarray(c)
    if len(x) == 0 or not (
        x.shape == c.shape == label.shape and x.ndim == 1 and np.isfinite(c + x).all()
    ):
        raise ValueError("Invalid curve nodes")
    keys, back = np.unique(np.column_stack([label, x]), axis=0, return_inverse=True)
    back = back.ravel()
    a = keys[:, 1]
    mean = np.bincount(back, weights=c) / np.bincount(back)
    obj = np.ones(len(a))
    if grid == "shared" and len(np.unique(label)) > 1:
        # Additional latent knots remove the assumption that the earlier surface
        # is linear between its last observation and the support endpoint.
        yrs = np.unique(label)
        strikes = np.unique(x)
        expanded = np.column_stack(
            [np.repeat(yrs, len(strikes)), np.tile(strikes, len(yrs))]
        )
        idx = np.searchsorted(yrs, keys[:, 0]) * len(strikes) + np.searchsorted(
            strikes, a
        )
        orig = mean
        mean = np.empty(len(expanded))
        for i, yr in enumerate(yrs):
            sl = keys[:, 0] == yr
            mean[i * len(strikes) : (i + 1) * len(strikes)] = np.interp(
                strikes, np.r_[0.0, a[sl], 2.5], np.r_[1.0, orig[sl], 0.0]
            )
        obj = np.full(len(mean), 1e-8)
        obj[idx] = 1.0
        back = idx[back]
        keys = expanded
        a = keys[:, 1]
    elif grid not in ("local", "shared"):
        raise ValueError(grid)
    mat, upper = _constraints(keys[:, 0], a)
    before = max(0.0, float(np.max(mat @ mean - upper)))
    if before < 1.0e-12:
        return mean[back], before, before
    settings = cb.DefaultSettings()
    settings.verbose = False
    settings.max_iter = 140
    settings.max_threads = 1
    settings.tol_gap_abs = 1e-8
    settings.tol_gap_rel = 1.0e-8
    settings.tol_feas = 1.0e-9
    scale = 1000.0
    sol = cb.DefaultSolver(
        sp.diags(obj, format="csc"),
        np.zeros_like(mean),
        mat,
        scale * (upper - mat @ mean),
        [cb.NonnegativeConeT(len(upper))],
        settings,
    ).solve()
    ans = mean + np.asarray(sol.x) / scale
    err = max(0.0, float(np.max(mat @ ans - upper)))
    if (
        str(sol.status) not in ("Solved", "AlmostSolved")
        or not np.isfinite(ans).all()
        or err > 1.0e-8
    ):
        raise ArithmeticError(f"Call projection {sol.status}, violation {err}")
    return ans[back], before, err


def panel(o, raw, f, rate, progress, stage, grid="local"):
    disc = np.exp(-rate * o.t1.values)
    k = o.K.values / f
    parity = np.where(o.cp.values < 0, 1.0 - k, 0.0)
    calls = raw / (disc * f) + parity
    y = np.empty_like(calls)
    stats = []
    ids = o.series.values
    groups = list(o.groupby("date", sort=True).indices.items())
    for date, ix in progress.track(groups, stage):
        y[ix], a, b = project_calls(ids[ix], k[ix], calls[ix], grid)
        stats.append((date, len(ix), a, b))
    return (y - parity) * disc * f, np.asarray(stats)
