"""Post-test controls. Truncate raw panels at individual dates. Replay legacy deltas."""

from pathlib import Path
import argparse
import json
import numpy as np
import pandas as pd
from better_arima import (
    Engine,
    correction,
    dynamics,
    experiment,
    hedge_book,
    hedge_rule,
)
from better_arima.data import DATA, load
from better_arima.hedge_study import inputs, exposure
from better_arima.hedge_stats import block_sums
from better_arima.progress import Progress
from better_arima.surface import prepare, decode

DAYS = {
    "historical": [20080102, 20110804, 20150821, 20171228],
    "recent": [20261113],
    "december": [20261201],
}
RATE = 0.01


def fit(raw, panel, eng, pr):
    dates, r, z, _, pairs, _ = prepare(raw, eng, RATE, pr)
    start = int(np.searchsorted(dates, 20060101 if panel == "historical" else 20220101))
    p, s, _ = dynamics.estimate(eng, r, start, pr)
    mix, stress, aux, _ = dynamics.regime_features(r, p, s, -4.0)
    base, coef = dynamics.forecast(z, r, stress, aux, start, pr)
    q = inputs(pairs)
    q["hedge_hw"], hw = experiment.hull_white(q, start, len(dates))
    return q, dates, r, z, coef, mix, base, hw


def truncated(panel, raw, date, run, expected, eng, pr):
    partial = tuple(x.loc[x.date <= date].copy() for x in raw)
    q, dates, r, z, coef, mix, _, hw = fit(partial, panel, eng, pr)
    if int(dates[-1]) != date or q.next.max() > date:
        raise ValueError("Invalid truncation")
    sig = hedge_rule.feedback(q, dates, r, z)
    with np.load(run / "hedge_state.npz", allow_pickle=False) as saved:
        i = np.where(saved["date"] == date)[0][0]
        for name, value in [
            ("hw", hw[-1]),
            ("feedback", sig[-1]),
            ("z", z[-1]),
            ("coef", coef[-1]),
            ("mix", np.array(mix)[:, -1]),
        ]:
            other = saved[name][i] if name != "mix" else saved["mix"][:, i]
            np.testing.assert_allclose(value, other, atol=1e-7, rtol=1e-7, err_msg=name)
    # Rebuild today's eligible book from the truncated raw file, with no pair file.
    o = partial[0]
    keep = (
        (o.date == date)
        & (o.cp * o.k >= 0)
        & (o.k.abs() <= 0.085)
        & (o.mid >= 5)
        & (o.volume > 0)
        & o.days.between(7, 90)
        & (o.ask - o.bid <= np.maximum(2.5, 0.20 * o.mid))
        & (o.fa - o.fb <= np.maximum(9, 0.0007 * o.F))
    )
    o = o[keep].copy()
    o["idx"] = len(dates) - 1
    greeks = eng.evaluate(
        0, np.column_stack([o.F, o.K, o.t, o.cp, np.full(len(o), RATE), o.mid])
    )
    o["iv"], o["delta"], o["vega"] = greeks[:, 0], greeks[:, 2], greeks[:, 4]
    o = o[o.iv.between(0.025, 1.5)].copy()
    h = exposure(o, sig, z, coef, dynamics.nodes(mix, 9), eng)["adaptive"]
    actual = expected.loc[expected.date == date].copy()
    keys = ["series", "K", "cp"]
    np.testing.assert_array_equal(o[keys].to_numpy(), actual[keys].to_numpy())
    np.testing.assert_allclose(actual.hedge_adaptive, h, atol=1e-7, rtol=1e-7)
    replay = hedge_book(
        run, date, o[["F", "K", "days", "cp", "mid"]], device=eng.device
    )
    for c in ["hedge_black", "hedge_hw", "hedge_adaptive"]:
        np.testing.assert_allclose(actual[c], replay[c], atol=1e-7, rtol=1e-7)
    return {
        "date": date,
        "panel": panel,
        "pairs": len(h),
        "max_abs_error": float(abs(actual.hedge_adaptive.to_numpy() - h).max()),
        "status": "PASS",
    }


def legacy(panel, raw, expected, eng, pr, out, reps):
    # The legacy calendar uses the realized number of days until next session.
    q, dates, r, z, coef, mix, base, _ = fit(raw, panel, eng, pr)
    start, stop = (
        (20060101, 20080101) if panel == "historical" else (20220101, 20240101)
    )
    val = q.loc[(q.date >= start) & (q.next < stop) & q.liquid].copy()
    test = q.loc[q.date >= stop].copy()
    nodes = dynamics.nodes(mix, 9)
    experiment.benchmarks(val, mix, RATE, eng)
    _, alpha, beta = experiment.optimize(
        val, z, coef, base, r, nodes, eng, RATE, Progress(quiet=True)
    )
    for part in [val, test]:
        if part is test:
            experiment.benchmarks(test, mix, RATE, eng)
        for name in ["hybrid", "ssvi", "arima"]:
            part["pre_" + name], h, part["cond_" + name], _ = experiment.predict(
                part, z, coef, base, r, nodes, eng, RATE, name, alpha
            )
            if name == "hybrid":
                part["hedge_hybrid"] = part.delta + beta * (h - part.delta)
                part["hedge_unshrunk"] = h
        part["p0ssvi"] = eng.evaluate(
            2,
            np.column_stack(
                [
                    part.F,
                    part.K,
                    part.t,
                    part.cp,
                    np.full(len(part), RATE),
                    decode(z[part.idx]),
                ]
            ),
        )[:, 0]
    for label, drop in [("opt", False), ("ablation", True)]:
        b = correction.fit(val, drop=drop)["hedge"]
        test["hedge_" + label] = (
            test.delta.to_numpy() + correction.terms(test)["hedge"] @ b
        )
    keys = ["date", "series", "K", "cp"]
    np.testing.assert_array_equal(test[keys].to_numpy(), expected[keys].to_numpy())
    np.testing.assert_array_equal(test.liquid.to_numpy(), expected.liquid.to_numpy())
    test["hedge_adaptive"] = expected.hedge_adaptive.to_numpy()
    names = ["adaptive", "opt", "unshrunk", "hybrid", "ablation"]
    cols = ["hedge_" + k for k in names]
    test[keys + cols].to_csv(
        out / (panel + "_legacy.csv.gz"),
        index=False,
        compression={"method": "gzip", "mtime": 0},
    )
    t = test[test.observed].copy()
    loss = pd.DataFrame(
        {
            k: (t.mid1 - t.cash - (t.F1 - t.F) * t["hedge_" + k])
            .pow(2)
            .where(t.liquid, 0)
            for k in names
        }
    )
    a = loss.groupby(t.date).sum().to_numpy()
    d = block_sums(a, reps, 10, 20261223, pr, "09/10 Legacy comparison")
    gains = 100 * (1 - np.sqrt(d[:, 0:1] / d[:, 1:]))
    rms = np.sqrt(a.sum(axis=0) / t.liquid.sum())
    results = []
    for j, name in enumerate(names[1:], 1):
        lo, hi = np.percentile(gains[:, j - 1], [2.5, 97.5])
        results.append(
            {
                "panel": panel,
                "legacy": name,
                "alpha": alpha,
                "beta": beta,
                "rmse": rms[j],
                "gain_pct": 100 * (1 - rms[0] / rms[j]),
                "low_pct": lo,
                "high_pct": hi,
                "draws": reps,
            }
        )
    return results


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--run", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--device", choices=["cpu", "cuda", "auto"], default="cpu")
    cli.add_argument("--workers", type=int, default=0)
    a = cli.parse_args()
    a.out.mkdir(exist_ok=False, parents=True)
    data = json.loads((a.run / "summary.json").read_text())
    checks = []
    tables = []
    with Engine(a.device, a.workers) as eng:
        for panel, s in data.items():
            run = a.run / panel
            raw = load(DATA / "historical" if panel == "historical" else DATA)
            if panel == "december":
                raw = tuple(
                    pd.concat([x, y], ignore_index=True)
                    for x, y in zip(raw, load(DATA / "december"))
                )
            expected = pd.read_csv(run / "predictions.csv.gz")
            for d in DAYS[panel]:
                print("As of", d, flush=True)
                checks.append(truncated(panel, raw, d, run, expected, eng, Progress()))
                print(checks[-1], flush=True)
            if panel != "december":
                print("Legacy", panel, flush=True)
                tables += legacy(
                    panel,
                    raw,
                    expected,
                    eng,
                    Progress(),
                    a.out,
                    s["config"]["bootstrap"],
                )
    pd.DataFrame(checks).to_csv(a.out / "truncation.csv", index=False)
    if tables:
        pd.DataFrame(tables).to_csv(a.out / "legacy.csv", index=False)
    print("PASS", a.out)


if __name__ == "__main__":
    main()
