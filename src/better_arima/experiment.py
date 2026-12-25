"""Walk-forward forecast / end-of-day paired risk diagnostics."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import ndtr

from . import correction
from . import dynamics as dyn
from .backend import Engine
from .data import DATA, load, sha
from .progress import Progress
from .surface import audit, decode, prepare


def rmse(x):
    return float(np.sqrt(np.mean(np.square(x))))


def hull_white(x, start, n_dates):
    """Causal futures variant of Hull-White, fitted separately to calls and puts."""
    delta = x.delta.values
    df = (x.F1 - x.F).values
    target = (x.mid1 - x.cash).values - delta * df
    feat = (x.vega / x.F / np.sqrt(x.t)).values[:, None] * np.stack(
        [np.ones(len(x)), delta, delta**2], axis=1
    )
    A = feat * df[:, None]
    hw = delta.copy()
    idx = x.idx.values
    params = np.zeros((n_dates, 2, 3))
    for first in range(start, n_dates, 21):
        for cp in (-1, 1):
            ok = x.cp.values == cp
            fit = (idx < first) & (idx >= first - 504) & ok & x.liquid.values
            test = (idx >= first) & (idx < first + 21) & ok
            if not fit.any():
                continue
            b = np.linalg.lstsq(A[fit], target[fit], rcond=1e-9)[0]
            hw[test] += feat[test] @ b
            params[first : first + 21, int(cp > 0)] = b
    return hw, params


def impact(o):
    # Hypothetical one-way half-spreads on both legs of a round trip in futures.
    return ((o.fa - o.fb) + (o.fa1 - o.fb1)).values * 0.5


def benchmarks(o, mix, rate, engine):
    idx = o.idx.values
    y = engine.evaluate(
        1, np.column_stack([o.F1, o.K, o.t1, o.cp, np.full(len(o), rate), o.iv])
    )
    o["cond_iv"] = y[:, 1]
    # Analytic E_P Black(F1, K, remaining time, iv_t), over a Gaussian mixture.
    w, m, v = [x[idx] for x in mix]
    f = o.F.to_numpy()[:, None] * np.exp(m + 0.5 * v)
    K = o.K.to_numpy()[:, None]
    s = np.sqrt((o.iv**2 * o.t1).values[:, None] + v)
    d = np.log(f / K) / s + 0.5 * s
    cp = o.cp.values[:, None]
    o["pre_iv"] = np.exp(-rate * o.t1) * np.sum(
        w * cp * (f * ndtr(cp * d) - K * ndtr(cp * (d - s))), axis=1
    )
    o["pre_mid"] = o.mid
    o["hedge_black"] = o.delta


def predict(o, z, coef, base, ret, node, engine, rate, method="hybrid", alpha=1.0):
    """Predict ex-ante off t-only arrays. Reprice conditionally in a distinct pass."""
    ix = o.idx.to_numpy()
    idx, group = np.unique(ix, return_inverse=True)
    group = group.ravel()
    moves, prob = [v[idx] for v in node]
    if method == "hybrid":
        u = dyn.response(z[idx, None, :], coef[idx, None, :, :], moves, alpha)
    else:
        point = z[idx] + (base[idx] if method == "arima" else 0.0)
        u = np.broadcast_to(point[:, None, :], moves.shape + (5,))
    scen = decode(u)
    stats = audit(scen)
    tab = np.concatenate([np.exp(moves)[..., None], prob[..., None], scen], axis=2)
    cash = np.column_stack([o.F, o.K, o.t1, o.cp, np.full(len(o), rate), o.cash, group])
    forecast = engine.evaluate(3, cash, tab)
    # Neither the next forward nor the next return enters the preceding projection.
    a = (
        dyn.response(z[idx], coef[idx], ret[idx + 1], alpha)
        if method == "hybrid"
        else point
    )
    ss = decode(a)
    stats["conditional"] = audit(ss)
    mat = np.column_stack([o.F1, o.K, o.t1, o.cp, np.full(len(o), rate), ss[group]])
    cond = engine.evaluate(2, mat)[:, 0]
    return forecast[:, 0], forecast[:, 1], cond, stats


def optimize(val, z, coef, base, ret, node, engine, rate, progress):
    # No test data participates in model/weight selection.
    agrid = [0.0, 0.25, 0.5, 0.75, 1.0, 1.25]
    scores = []
    dv = (val.F1 - val.F).to_numpy()
    y = (val.mid1 - val.cash).to_numpy()
    target = val.mid1.to_numpy()
    a0 = rmse(target - val.pre_iv.values)
    c0 = rmse(target - val.cond_iv.values)
    for alpha in progress.track(agrid, "06/10 Validation 2022-23"):
        p, h, c, _ = predict(
            val, z, coef, base, ret, node, engine, rate, "hybrid", alpha
        )
        pre = rmse(p - target)
        cond = rmse(c - target)
        loss = (pre / a0) ** 2 + (cond / c0) ** 2
        for beta in [0.0, 0.25, 0.5, 0.75, 1.0]:
            hedge = val.delta.values + beta * (h - val.delta.values)
            scores.append(
                {
                    "alpha": alpha,
                    "beta": beta,
                    "pricing_score": loss,
                    "pre_rmse": pre,
                    "cond_rmse": cond,
                    "hedge_rmse": rmse(y - hedge * dv),
                }
            )
    table = pd.DataFrame(scores).sort_values(
        ["pricing_score", "hedge_rmse", "alpha", "beta"]
    )
    return table, float(table.iloc[0].alpha), float(table.iloc[0].beta)


def run(
    out,
    device="auto",
    workers=0,
    ordinal=0,
    rate=0.01,
    bootstrap=3000,
    block=10,
    seed=20261223,
    order=9,
    root=DATA,
    quiet=False,
    tilt=-4.0,
    window=756,
    ridge=60.0,
    grid_type="local",
    december=False,
):
    from .statistics import report

    root = Path(root)
    out = Path(out)
    if (
        order < 3
        or order > 41
        or bootstrap < 100
        or block < 1
        or not (-0.1 < rate < 0.5)
        or window < 100
        or ridge < 0.001
    ):
        raise ValueError("Invalid study settings")
    if (out / "summary.json").exists():
        raise FileExistsError(f"Choose a new output directory, already complete: {out}")
    pr = Progress(out, quiet)
    pr.show("01/10 Engine + SHA256")
    with Engine(device, workers, ordinal) as eng:
        raw = load(root)
        test_from = 20240101
        if december:
            extra = load(root / "december")
            raw = tuple(
                pd.concat([x, y], ignore_index=True) for x, y in zip(raw, extra)
            )
            test_from = 20261201
            grid_type = "shared"
            block = min(block, 3)
        cfg = {
            "rate": rate,
            "bootstrap": bootstrap,
            "block": block,
            "seed": seed,
            "order": order,
            "tilt": tilt,
            "window": window,
            "ridge": ridge,
            "engine": eng.device,
            "auto_reason": eng.reason,
            "manifest_sha256": sha(root / "manifest.json"),
            "n_quotes": len(raw[0]),
            "grid_type": grid_type,
        }
        cfg["test_from"] = test_from
        if december:
            cfg["extra_sha256"] = sha(root / "december" / "manifest.json")
        pr.show(
            "01/10 Engine + SHA256",
            1,
            msg=f"{eng.device.upper()} {len(raw[0]):,} quotes",
        )
        dates, returns, z, rms, allpairs, attr = prepare(raw, eng, rate, pr)
        start = np.searchsorted(dates, 20220101)
        grid_p, state, grid = dyn.estimate(eng, returns, start, pr)
        mix, stress, aux, defect = dyn.regime_features(returns, grid_p, state, tilt)
        threshold = float(np.quantile(stress[1:start], 0.8))
        base, coef = dyn.forecast(z, returns, stress, aux, start, pr, window, ridge)
        node = dyn.nodes(mix, order)
        a = allpairs
        a["liquid"] = (
            (a.ask1 - a.bid1 <= np.maximum(2.5, 0.20 * a.mid1))
            & (a.fa1 - a.fb1 <= np.maximum(9, 0.0007 * a.F1))
            & (a.volume1 > 0)
        )
        a["hedge_hw"], hw_params = hull_white(a, start, len(dates))
        val = a[(a.date >= 20220101) & (a.next < 20240101) & a.liquid].copy()
        benchmarks(val, mix, rate, eng)
        table, alpha, beta = optimize(val, z, coef, base, returns, node, eng, rate, pr)
        table.to_csv(out / "validation.csv", index=False)
        val["pre_hybrid"], hv, val["cond_hybrid"], _ = predict(
            val, z, coef, base, returns, node, eng, rate, "hybrid", alpha
        )
        val["hedge_hybrid"] = val.delta + beta * (hv - val.delta)
        for model in ["ssvi", "arima"]:
            val["pre_" + model], _, val["cond_" + model], _ = predict(
                val, z, coef, base, returns, node, eng, rate, model, alpha
            )

        def current(o):
            return eng.evaluate(
                2,
                np.column_stack(
                    [o.F, o.K, o.t, o.cp, np.full(len(o), rate), decode(z[o.idx])]
                ),
            )

        val["p0ssvi"] = current(val)[:, 0]
        weights = correction.fit(val)
        cfg["correction"] = {k: v.tolist() for k, v in weights.items()}
        test = a[a.date >= test_from].copy().reset_index(drop=True)
        benchmarks(test, mix, rate, eng)
        diag = {"calibration": audit(decode(z)), "martingale_max_abs_error": defect}
        methods = ["ssvi", "arima", "hybrid"]
        for model in pr.track(methods, "07/10 Test + quadrature"):
            p, h, c, stats = predict(
                test, z, coef, base, returns, node, eng, rate, model, alpha
            )
            test["pre_" + model] = p
            test["cond_" + model] = c
            test["hedge_" + model] = (
                h if model != "hybrid" else test.delta + beta * (h - test.delta)
            )
            if model == "hybrid":
                test["hedge_unshrunk"] = h
            diag[model] = stats
        test["p0ssvi"] = current(test)[:, 0]
        correction.apply(test, weights, mix, rate, pr, diag, grid_type)
        correction.apply(
            test,
            correction.fit(val, drop=True),
            mix,
            rate,
            pr,
            diag,
            grid_type,
            "ablation",
        )
        test = test[test.observed].copy().reset_index(drop=True)
        test["regime"] = np.where(stress[test.idx] >= threshold, "stress", "normal")
        test["switch"] = (stress[test.idx] >= threshold) != (
            stress[test.idx - 1] >= threshold
        )
        test["prob_stress"] = stress[test.idx]
        test["hedge_cost"] = impact(test)
        test["hedge_current_ssvi"] = eng.evaluate(
            2,
            np.column_stack(
                [
                    test.F,
                    test.K,
                    test.t,
                    test.cp,
                    np.full(len(test), rate),
                    decode(z[test.idx]),
                ]
            ),
        )[:, 1]
        cfg.update(
            alpha=alpha,
            beta=beta,
            valid_quotes=len(val),
            prob_threshold=threshold,
            p=grid_p.tolist(),
            first=int(dates[0]),
            last=int(dates[-1]),
            n_sessions=len(dates),
            n_rollover_fallback=int(np.isnan(rms).sum()),
            fit_iv_rmse_median=float(np.nanmedian(rms)),
            grid_size=len(grid),
        )
        available = attr[attr.date >= test_from]
        cfg.update(
            eligible=int(available["size"].sum()),
            observed=len(test),
            liquid=int(test.liquid.sum()),
        )
        pr.show("08/10 Audit + CSV")
        cfg["code_version"] = "1.0.1"
        (out / "DATA_NOTICE.md").write_bytes(
            Path(__file__).with_name("DATA_NOTICE.md").read_bytes()
        )
        pd.DataFrame(
            grid,
            columns=[
                "target",
                "fast",
                "persistence_f",
                "persistence_s",
                "leverage",
                "p01",
                "p11",
                "stress_scale",
                "bad",
                "jump",
                "ar0",
                "ar1",
                "calm_scale",
                "nll",
            ],
        ).to_csv(out / "likelihood.csv", index=False)
        factors = pd.DataFrame(decode(z), columns=["v0", "v1", "v2", "rho", "eta"])
        factors.insert(0, "date", dates)
        factors["return"] = returns
        factors["prob_stress"] = stress
        factors["fast_var"] = state[:, 0]
        factors["slow_var"] = state[:, 1]
        factors["q_tail"] = aux[:, -1]
        factors["fit_rmse"] = rms
        factors.to_csv(out / "factors.csv", index=False)
        # Portable t-only forecast state, including the last date with no market target yet.
        np.savez_compressed(
            out / "state.npz",
            date=dates[start:],
            z=z[start:],
            coef=coef[start:],
            mix=np.asarray(mix)[:, start:],
            base=base[start:],
            hw=hw_params[start:],
            alpha=alpha,
            beta=beta,
            rate=rate,
            order=order,
        )
        attr.to_csv(out / "availability.csv", index=False)
        test.to_csv(
            out / "predictions.csv.gz",
            index=False,
            compression={"method": "gzip", "compresslevel": 3, "mtime": 0},
        )
        (out / "audit.json").write_text(json.dumps(diag, indent=2))
        pr.show("08/10 Audit + CSV", 1, msg=f"{len(test):,} pairs")
        return report(test, out, cfg, pr)
