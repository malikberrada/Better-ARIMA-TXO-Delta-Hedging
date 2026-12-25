"""Recompute price errors and paired intervals from exported TXO data without importing the engine."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import ndtr

REFERENCE = Path(__file__).resolve().parent / "reference/pricing"
TASKS = ("pre", "cond")
ATOL = RTOL = 1e-7


def require(condition, message):
    if not condition:
        raise ValueError(message)


def close(observed, expected, field):
    require(np.isfinite(observed).all(), f"Non-finite {field}")
    np.testing.assert_allclose(
        observed, expected, rtol=RTOL, atol=ATOL, equal_nan=False, err_msg=field
    )


def verify_files(root):
    files = {
        "summary.json",
        "metrics.csv",
        "comparisons.csv",
        "predictions.csv.gz",
        "state.npz",
        "factors.csv",
        "validation.csv",
        "audit.json",
        "availability.csv",
        "likelihood.csv",
        "DATA_NOTICE.md",
    }
    for line in (root / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        digest, filename = line.split(maxsplit=1)
        require(filename in files, f"Invalid or duplicate file {filename}")
        files.remove(filename)
        require(
            hashlib.sha256((root / filename).read_bytes()).hexdigest() == digest,
            f"SHA-256 mismatch for {filename}",
        )
    require(not files, f"Missing digests for {sorted(files)}")


def read(path):
    return pd.read_csv(path, float_precision="round_trip", dtype={"sample": str})


def price_table(path):
    table = read(path)
    return table.loc[table.task.isin(TASKS)].reset_index(drop=True)


def check_table(got, expected, keys):
    require(not got.duplicated(keys).any(), f"Duplicate identifiers in {keys}")
    require(
        list(got.columns) == list(expected.columns), f"Incorrect columns for {keys}"
    )
    require(len(got) == len(expected), f"Wrong row count for {keys}")
    for field in expected:
        if field in keys or field in {"dates", "n", "n_valid"}:
            require(
                got[field].tolist() == expected[field].tolist(), f"Mismatch in {field}"
            )
        else:
            close(got[field].values, expected[field].values, field)


def black(forward, strike, cp, total_sd, discount):
    d = np.log(forward / strike) / total_sd
    half = total_sd * 0.5
    return (
        discount
        * cp
        * (forward * ndtr(cp * (d + half)) - strike * ndtr(cp * (d - half)))
    )


def check_prices(root, q, c):
    require(len(q) == c["observed"] and q.observed.all(), "Incomplete matched sample")
    require(
        not q.duplicated(["date", "series", "K", "cp"]).any(), "Duplicate option pair"
    )
    dates = pd.to_datetime(q.date, format="%Y%m%d")
    exits = pd.to_datetime(q.next, format="%Y%m%d")
    require(
        ((exits - dates).dt.days == q.gap).all() and (q.gap > 0).all(),
        "Invalid horizon",
    )
    require(
        (q.date >= c["test_from"]).all() and q.next.max() == c["last"],
        "Wrong test period",
    )
    close(q.t1, (q.days - q.gap) / 365, "time remaining")
    for field, bid, ask in [
        ("mid", "bid", "ask"),
        ("mid1", "bid1", "ask1"),
        ("F", "fb", "fa"),
        ("F1", "fb1", "fa1"),
    ]:
        close(q[field], (q[bid] + q[ask]) / 2, field)
    liquid = (
        (q.ask1 - q.bid1 <= np.maximum(2.5, 0.2 * q.mid1))
        & (q.fa1 - q.fb1 <= np.maximum(9.0, 0.0007 * q.F1))
        & (q.volume1 > 0)
    )
    require(
        (liquid == q.liquid).all() and liquid.sum() == c["liquid"],
        "Invalid liquidity filter",
    )
    k, cp, forward, iv, t = (q[col].to_numpy() for col in ("K", "cp", "F", "iv", "t1"))
    disc = np.exp(-c["rate"] * t)
    close(q.pre_mid, q.mid, "unchanged premium")
    close(
        q.cond_iv,
        black(q.F1.to_numpy(), k, cp, iv * np.sqrt(t), disc),
        "conditional Black-76",
    )
    with np.load(root / "state.npz", allow_pickle=False) as state:
        idx = np.searchsorted(state["date"], q.date)
        require(np.array_equal(state["date"][idx], q.date), "Missing pricing state")
        weights, means, variances = state["mix"][:, idx, :]
    close(weights.sum(axis=1), np.ones(len(q)), "mixture probability")
    require((weights >= 0).all() and (variances > 0).all(), "Invalid return mixture")
    # Integrate Black-76 at fixed IV over each component's lognormal return.
    expected_f = forward[:, None] * np.exp(means + 0.5 * variances)
    sd = np.sqrt((iv**2 * t)[:, None] + variances)
    component = black(expected_f, k[:, None], cp[:, None], sd, disc[:, None])
    close(q.pre_iv, np.sum(weights * component, axis=1), "integrated fixed IV")


def masks(q, root, c):
    f = read(root / "factors.csv")
    high = f.prob_stress >= c["prob_threshold"]
    require(np.array_equal(f.date.to_numpy()[q.idx], q.date), "Misaligned regime dates")
    stress = high.to_numpy()[q.idx]
    switch = stress != high.to_numpy()[q.idx - 1]
    require(
        np.array_equal(q.regime, np.where(stress, "stress", "normal")),
        "Regime mismatch",
    )
    require(np.array_equal(q.switch, switch), "Transition mismatch")
    liquid = q.liquid.to_numpy()
    groups = dict(
        liquid=liquid,
        all_quotes=np.ones(len(q), bool),
        normal=liquid & ~stress,
        stress=liquid & stress,
        transition=liquid & switch,
        put=liquid & (q.cp.values < 0),
        call=liquid & (q.cp.values > 0),
        **{
            "7_30d": liquid & (q.days.values <= 30),
            "31_90d": liquid & (q.days.values > 30),
        },
    )
    for year in np.unique(q.date // 10000):
        groups[str(year)] = liquid & (q.date.values // 10000 == year)
    return groups


def draw_counts(n, draws, length, seed):
    """Count circularly resampled dates. One selection is shared by every strike and model."""
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, n, (draws, (n + length - 1) // length))
    counts = np.zeros((draws, n))
    rows = np.arange(draws)[:, None]
    for offset in range(length):
        blocks = starts[:, np.arange(starts.shape[1]) * length + offset < n]
        np.add.at(counts, (rows, (blocks + offset) % n), 1.0)
    require((counts.sum(axis=1) == n).all(), "Incorrect bootstrap length")
    return counts


def recompute(q, root, c, metrics, comparisons):
    groups = masks(q, root, c)
    dates = np.unique(q.date)
    weights = draw_counts(len(dates), c["bootstrap"], c["block"], c["seed"])
    matched = 0
    for sample, keep in groups.items():
        if not keep.any():
            continue
        current = q.loc[keep]
        use = metrics[metrics["sample"] == sample]
        daily = {}
        for row in use.itertuples():
            pred = current[row.task + "_" + row.model].to_numpy()
            err = pred - current.mid1.to_numpy()
            abs_err = np.abs(err)
            inside = (pred >= current.bid1.values) & (pred <= current.ask1.values)
            require(
                (row.n, row.dates) == (len(err), current.date.nunique()),
                "Count mismatch",
            )
            close(
                [row.rmse, row.mae, row.bias, row.p95, row.rmse_bp, row.inside_pct],
                [
                    np.linalg.norm(err) / np.sqrt(len(err)),
                    abs_err.mean(),
                    err.mean(),
                    np.percentile(abs_err, 95),
                    1e4 * np.sqrt(np.mean((err / current.F.values) ** 2)),
                    100 * np.mean(inside),
                ],
                f"{sample}/{row.task}/{row.model}",
            )
            daily[row.task, row.model] = (
                pd.Series(err**2, index=current.date.values)
                .groupby(level=0)
                .sum()
                .reindex(dates, fill_value=0)
                .to_numpy()
            )
        contrasts = comparisons[comparisons["sample"] == sample]
        if contrasts.empty:
            continue
        aggregated = weights @ np.column_stack(list(daily.values()))
        simulations = dict(zip(daily, aggregated.T))
        for pair in contrasts.itertuples():
            m = pair.task, pair.model
            ref = pair.task, pair.reference
            good = simulations[ref] > 0
            require(int(good.sum()) == pair.n_valid, "Bootstrap support mismatch")
            gain = 100 * (1 - np.sqrt(daily[m].sum() / daily[ref].sum()))
            simulated = 100 * (
                1 - np.sqrt(simulations[m][good] / simulations[ref][good])
            )
            lo, hi = np.percentile(simulated, [2.5, 97.5])
            close(
                [pair.gain_pct, pair.low_pct, pair.high_pct],
                [gain, lo, hi],
                f"{sample}/{pair.task}/{pair.model}/{pair.reference}",
            )
            matched += 1
    require(matched == len(comparisons), "Unchecked contrasts")


def check_diagnostics(data):
    for name in ("calibration", "ssvi", "arima", "hybrid"):
        groups = [data[name]]
        if name != "calibration":
            groups.append(data[name]["conditional"])
        for item in groups:
            require(
                item["violations"] == 0
                and item["min_forward_variance"] > 0
                and item["max_abs_rho"] < 1
                and item["max_wing_bound"] < 4
                and item["max_butterfly_bound"] <= 4,
                f"SSVI bound failed for {name}",
            )
    require(0 <= data["martingale_max_abs_error"] <= 1e-12, "Martingale residual")
    for variant in ("opt", "ablation"):
        for task in TASKS:
            entry = data[f"qp_{variant}_{task}"]
            require(
                0 <= entry["after_max"] <= 1e-8, f"Projection residual {variant}/{task}"
            )


def audit(root, panel):
    ref = REFERENCE / panel
    print(f"[1/4] {panel} | File hashes and diagnostics", flush=True)
    verify_files(root)
    c = json.loads((root / "summary.json").read_text(encoding="utf-8"))["config"]
    diag = json.loads((root / "audit.json").read_text(encoding="utf-8"))
    saved = json.loads((ref / "diagnostics.json").read_text(encoding="utf-8"))["config"]
    for key in (
        "code_version",
        "protocol_version",
        "test_from",
        "last",
        "grid_type",
        "seed",
        "bootstrap",
        "block",
        "manifest_sha256",
        "extra_sha256",
        "observed",
        "liquid",
    ):
        require(c.get(key) == saved.get(key), f"Unexpected {key} for {panel}")
    check_diagnostics(diag)
    print(f"[2/4] {panel} | Matched quotes and fixed-IV benchmarks", flush=True)
    q = read(root / "predictions.csv.gz")
    check_prices(root, q, c)
    print(f"[3/4] {panel} | Compare both pricing tables to reference", flush=True)
    metrics = price_table(root / "metrics.csv").drop(
        columns=["rmse_futures_spread", "rmse_roundtrip", "mean_futures_spread"]
    )
    comparisons = price_table(root / "comparisons.csv")
    check_table(metrics, read(ref / "metrics.csv"), ["sample", "task", "model"])
    check_table(
        comparisons,
        read(ref / "comparisons.csv"),
        ["sample", "task", "model", "reference"],
    )
    check_table(
        read(root / "validation.csv"),
        read(REFERENCE / "validation.csv"),
        ["alpha", "beta"],
    )
    print(
        f"[4/4] {panel} | Recompute metrics and {c['bootstrap']} paired draws",
        flush=True,
    )
    recompute(q, root, c, metrics, comparisons)
    return {
        "status": "PASS",
        "panel": panel,
        "metrics": len(metrics),
        "comparisons": len(comparisons),
        "matched": len(q),
        "liquid": int(q.liquid.sum()),
        "draws": c["bootstrap"],
        "block": c["block"],
        "seed": c["seed"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--panel", required=True, choices=["recent", "december"])
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    outcome = audit(args.run, args.panel)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    with args.out.open("x", encoding="utf-8") as f:
        json.dump(outcome, f, indent=2, allow_nan=False)
        f.write("\n")
    print("PRICING AUDIT PASS", args.out, flush=True)


if __name__ == "__main__":
    main()
