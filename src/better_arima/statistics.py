"""Paired circular block bootstrap on complete trading dates, not on individual options."""

import json
import time

import numpy as np
import pandas as pd

from .data import sha

BASE = {"pre": "iv", "cond": "iv", "hedge": "black"}
METHODS = {
    "pre": ["mid", "iv", "ssvi", "arima", "hybrid", "raw", "ablation", "opt"],
    "cond": ["iv", "ssvi", "arima", "hybrid", "raw", "ablation", "opt"],
    "hedge": [
        "black",
        "hw",
        "current_ssvi",
        "ssvi",
        "arima",
        "hybrid",
        "unshrunk",
        "ablation",
        "opt",
    ],
}


def bootstrap_draws(n, B, L, seed):
    g = np.random.default_rng(seed)
    k = (n + L - 1) // L
    start = g.integers(0, n, size=(B, k))
    return ((start[:, :, None] + np.arange(L)) % n).reshape(B, -1)[:, :n]


def sums(draws, x):
    return x[draws].sum(axis=1)


def report(o, out, cfg, pr):
    clean = o.liquid.values
    dates = o.date.to_numpy()
    samples = {
        "liquid": clean,
        "all_quotes": np.ones(len(o), bool),
        "normal": clean & (o.regime == "normal").values,
        "stress": clean & (o.regime == "stress").values,
        "transition": clean & o.switch.values,
        "put": clean & (o.cp.values < 0),
        "call": clean & (o.cp.values > 0),
        "7_30d": clean & (o.days.values <= 30),
        "31_90d": clean & (o.days.values > 30),
    }
    for y in np.unique(dates // 10000):
        samples[str(y)] = clean & (dates // 10000 == y)
    stats = []
    contrasts = []
    all_dates, ids = np.unique(dates, return_inverse=True)
    draws = bootstrap_draws(len(all_dates), cfg["bootstrap"], cfg["block"], cfg["seed"])
    # Precompute bootstrap day counts. One resample selects the same dates for every model.
    weights = np.zeros((len(draws), len(all_dates)), dtype=float)
    for row, d in zip(weights, draws):
        row[:] = np.bincount(d, minlength=len(all_dates))
    for sample, ix in pr.track(list(samples.items()), "09/10 Paired bootstrap"):
        if not np.any(ix):
            continue
        s = o[ix]
        i = ids[ix]
        for task, methods in METHODS.items():
            losses = []
            rms = []
            for method in methods:
                pred = s[task + "_" + method].values
                if task == "hedge":
                    err = s.mid1.values - s.cash.values - pred * (s.F1 - s.F).values
                    cost = s.hedge_cost.values * np.abs(pred)
                    net = err - cost
                    option_cost = 0.5 * (s.ask - s.bid + s.ask1 - s.bid1).values
                    option_cost += (
                        0.5
                        * (s.ask - s.bid).values
                        * np.expm1(cfg["rate"] * s.gap.values / 365)
                    )
                    extra = {
                        "rmse_futures_spread": float(np.sqrt(np.mean(net**2))),
                        "rmse_roundtrip": float(
                            np.sqrt(np.mean((net - option_cost) ** 2))
                        ),
                        "mean_futures_spread": float(cost.mean()),
                    }
                else:
                    err = pred - s.mid1.values
                    extra = {
                        "inside_pct": 100
                        * float(
                            ((pred >= s.bid1.values) & (pred <= s.ask1.values)).mean()
                        )
                    }
                if not np.isfinite(err).all():
                    raise ArithmeticError("Incomplete matched sample")
                loss = np.bincount(i, weights=err**2, minlength=len(all_dates))
                rms.append(float(np.sqrt(np.mean(err**2))))
                losses.append(loss)
                stats.append(
                    dict(
                        sample=sample,
                        task=task,
                        model=method,
                        n=len(err),
                        dates=int(s.date.nunique()),
                        rmse=rms[-1],
                        mae=float(np.mean(np.abs(err))),
                        bias=float(np.mean(err)),
                        p95=float(np.quantile(np.abs(err), 0.95)),
                        rmse_bp=float(1e4 * np.sqrt(np.mean((err / s.F.values) ** 2))),
                        **extra,
                    )
                )
            if sample not in [
                "liquid",
                "all_quotes",
                "stress",
                "normal",
                "transition",
                "2024",
                "2025",
                "2026",
            ]:
                continue
            # Count denominators cancel exactly in paired RMSE ratios.
            losses = np.asarray(losses)
            agg = weights @ losses.T
            for model in ["opt", "hybrid"]:
                m = methods.index(model)
                for j, ref in enumerate(methods):
                    if m == j:
                        continue
                    ok = agg[:, j] > 0
                    ratio = 100 * (1.0 - np.sqrt(agg[ok, m] / agg[ok, j]))
                    lo, hi = np.quantile(ratio, [0.025, 0.975])
                    contrasts.append(
                        {
                            "sample": sample,
                            "task": task,
                            "model": model,
                            "reference": ref,
                            "gain_pct": 100 * (1.0 - rms[m] / rms[j]),
                            "low_pct": lo,
                            "high_pct": hi,
                            "n_valid": int(ok.sum()),
                        }
                    )
    pr.show("10/10 Results + hashes")
    metrics = pd.DataFrame(stats)
    comp = pd.DataFrame(contrasts)
    metrics.to_csv(out / "metrics.csv", index=False)
    comp.to_csv(out / "comparisons.csv", index=False)
    main = comp[(comp.model == "opt") & (comp.reference == comp.task.map(BASE))]
    cfg["protocol_version"] = cfg.get("code_version", "1.0.1")
    cfg["code_version"] = "1.1.0"
    cfg["seconds"] = round(time.monotonic() - pr.start, 3)
    answer = {
        "config": cfg,
        "comparisons": main.to_dict("records"),
        "primary": metrics[metrics["sample"] == "liquid"].to_dict("records"),
    }
    # Strict JSON even where tables contain non-applicable cells.
    answer["primary"] = json.loads(
        metrics[metrics["sample"] == "liquid"].to_json(
            orient="records", double_precision=14
        )
    )
    (out / "summary.json").write_text(json.dumps(answer, allow_nan=False, indent=2))
    (out / "SHA256SUMS").write_text(
        "".join(
            f"{sha(p)}  {p.name}\n"
            for p in sorted(out.iterdir())
            if p.is_file() and p.name not in ("SHA256SUMS", "status.json")
        )
    )
    pr.show("10/10 Results + hashes", 1, msg=f"{out}/summary.json")
    return answer
