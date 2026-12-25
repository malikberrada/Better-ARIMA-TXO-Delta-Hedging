"""Recompute headline statistics directly from exported rows, without Better-ARIMA."""

import argparse
import hashlib
import io
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import ndtr
from scipy.stats import norm

REFS = ["black", "hw"]
MODELS = ["adaptive", *REFS]


def require(ok, what):
    if not ok:
        raise ValueError(what)


def validate(folder, name="SHA256SUMS"):
    for line in (folder / name).read_text(encoding="utf-8").splitlines():
        digest, filename = line.split(maxsplit=1)
        p = (folder / filename).resolve()
        require(
            p.is_relative_to(folder.resolve())
            and hashlib.sha256(p.read_bytes()).hexdigest() == digest,
            "Invalid digest for " + filename,
        )


def holm2(p):
    a, b = p
    return np.minimum(1, [max(a, 2 * min(a, b)), max(b, 2 * min(a, b))])


def gain(t):
    return 100 * (1 - np.sqrt(t[..., 0:1] / t[..., 1:]))


def one_test(daily, reps, seed, block=10):
    # Compare Bartlett HAC with a sum of squares of rolling sums including boundary terms.
    d = daily[:, 1:] - daily[:, 0:1]
    u = d - d.mean(axis=0)
    v = np.array(
        [np.sum(np.convolve(x, np.ones(block), mode="full") ** 2) / block for x in u.T]
    )
    z = d.sum(axis=0) / np.sqrt(v)
    rng = np.random.default_rng(seed)
    n = len(daily)
    gains = []
    for i in range(0, reps, 200):
        m = min(200, reps - i)
        starts = rng.integers(0, n, size=(m, (n + block - 1) // block))
        ix = ((starts[:, :, None] + np.arange(block)) % n).reshape(m, -1)[:, :n]
        gains.append(gain(daily[ix].sum(axis=1)))
        if i % 4000 == 0 or i + m == reps:
            print(f"  Bootstrap direct {i + m}/{reps}", flush=True)
    bounds = np.percentile(np.vstack(gains), [2.5, 97.5], axis=0)
    return z, holm2(norm.sf(z)), holm2(2 * norm.sf(abs(z))), bounds


def old_deltas(old, matched, panel):
    if old is None:
        return None
    if old.is_dir():
        old = old / "predictions.csv.gz"
    if old.suffix.lower() == ".zip":
        with zipfile.ZipFile(old) as f:
            parts = [
                s for s in f.namelist() if s.split("/")[-1] == "predictions.csv.gz"
            ]
            require(len(parts) == 1, "Need a single 1.0.1 run")
            df = pd.read_csv(io.BytesIO(f.read(parts[0])), compression="gzip")
    else:
        df = pd.read_csv(old)
    fields = ["date", "series", "K", "cp", "liquid", "mid", "mid1", "F", "F1", "cash"]
    np.testing.assert_allclose(
        df[fields].to_numpy(float),
        matched[fields].to_numpy(float),
        rtol=1e-14,
        atol=1e-10,
    )
    diff = {}
    for col in ["hedge_black", "hedge_hw"]:
        err = float(abs(df[col].to_numpy() - matched[col].to_numpy()).max())
        require(err < 1e-7, "Reference deltas differ")
        diff[col] = err

    def loss(x, col):
        return (x.mid1 - x.cash - x[col] * (x.F1 - x.F)).to_numpy() ** 2

    a = matched.loc[matched.liquid]
    b = df.loc[df.liquid]
    ad = loss(a, "hedge_adaptive")
    out = {}
    for k in ["opt", "unshrunk", "hybrid", "ablation", "arima", "black", "hw"]:
        base = loss(b, "hedge_" + k)
        out[k] = dict(
            rmse=float(np.sqrt(base.mean())),
            adaptive_gain_pct=float(100 * (1 - np.sqrt(ad.sum() / base.sum()))),
        )
    return dict(
        panel=panel,
        matched=len(df),
        liquid=len(a),
        max_abs_error=diff,
        input_sha256=hashlib.sha256(old.read_bytes()).hexdigest(),
        baseline=out,
    )


def audit_leave_out(path, daily, counts):
    """Independently add up the contributions that remain after each exclusion."""
    table = pd.read_csv(path)
    keys = ["unit", "omitted", "reference"]
    require(not table.duplicated(keys).any(), "Duplicate leave-out row")
    got = table.set_index(keys)
    idx = daily.index.to_numpy()
    x = daily[MODELS].to_numpy()
    expected = {}
    for unit, labels in [("day", idx), ("year", idx // 10000)]:
        for level in np.unique(labels):
            kept = labels != level
            if not counts[kept].sum():
                continue
            parts = x[kept].sum(axis=0)
            for n, ref in enumerate(REFS, 1):
                if parts[n] > 0:
                    expected[(unit, int(level), ref)] = (
                        100 * (1 - np.sqrt(parts[0] / parts[n])),
                        100 * x[~kept, n].sum() / x[:, n].sum(),
                    )
    extra = set(got.index) - set(expected)
    missing = set(expected) - set(got.index)
    require(
        not extra and not missing,
        f"Invalid leave_out.csv entries {sorted(extra)[:3]}, missing {sorted(missing)[:3]}",
    )
    if expected:
        np.testing.assert_allclose(
            got.loc[list(expected), ["gain_pct", "reference_sse_share_pct"]].to_numpy(),
            np.asarray(list(expected.values())),
            rtol=1e-8,
            atol=1e-7,
        )
    print("  Valid leave-out rows", len(expected), flush=True)


def check(folder, old=None):
    validate(folder)
    s = json.loads((folder / "summary.json").read_text())
    c = s["config"]
    q = pd.read_csv(folder / "predictions.csv.gz")
    require(
        len(q) == c["eligible"]
        and not q.duplicated(["date", "series", "K", "cp"]).any(),
        "Bad entry count or key",
    )
    q = q.loc[q.observed].copy().reset_index(drop=True)
    require(len(q) == c["matched"], "Bad match count")
    delta = (
        pd.to_datetime(q.next, format="%Y%m%d")
        - pd.to_datetime(q.date, format="%Y%m%d")
    ).dt.days
    require((delta == q.gap).all(), "Wrong holding time")
    np.testing.assert_allclose(q.F, (q.fb + q.fa) / 2, rtol=1e-12)
    np.testing.assert_allclose(q.F1, (q.fb1 + q.fa1) / 2, rtol=1e-12)
    np.testing.assert_allclose(q.mid, (q.ask + q.bid) / 2, rtol=1e-12)
    np.testing.assert_allclose(q.mid1, (q.ask1 + q.bid1) / 2, rtol=1e-12)
    tau = q.days / 365
    x = q.iv * np.sqrt(tau)
    d1 = np.log(q.F / q.K) / x + x / 2
    delta76 = np.exp(-c["rate"] * tau) * q.cp * ndtr(q.cp * d1)
    price = delta76 * q.F - np.exp(-c["rate"] * tau) * q.cp * q.K * ndtr(
        q.cp * (d1 - x)
    )
    np.testing.assert_allclose(price, q.mid, atol=1e-7, rtol=1e-8)
    np.testing.assert_allclose(delta76, q.hedge_black, atol=1e-9, rtol=1e-8)
    np.testing.assert_allclose(-4 * q.n_TX_long_option, q.hedge_adaptive, atol=2e-12)
    require((abs(q.hedge_adaptive - q.hedge_black) <= 0.12000001).all(), "Cap")
    cash = q.mid * np.exp(c["rate"] * delta / 365)
    np.testing.assert_allclose(cash, q.cash)
    liq = (
        (q.ask1 - q.bid1 <= np.maximum(2.5, 0.2 * q.mid1))
        & (q.fa1 - q.fb1 <= np.maximum(9, 0.0007 * q.F1))
        & (q.volume1 > 0)
    )
    require(
        (q.liquid == liq).all() and int(liq.sum()) == c["liquid"], "Liquidity filter"
    )
    daily = (
        pd.DataFrame(
            {
                name: (q.mid1 - cash - q["hedge_" + name] * (q.F1 - q.F))
                .pow(2)
                .where(liq, 0)
                for name in MODELS
            }
        )
        .groupby(q.date)
        .sum()
    )
    require(
        len(daily) == c["trading_dates"]
        and int(q.loc[liq, "date"].nunique()) == c["liquid_dates"],
        "Dates",
    )
    orig = pd.read_csv(folder / "daily_sse.csv", index_col="date")
    np.testing.assert_array_equal(daily.index, orig.index)
    np.testing.assert_allclose(
        daily, orig[["liquid_" + k for k in MODELS]], rtol=1e-9, atol=1e-6
    )
    audit_leave_out(
        folder / "leave_out.csv",
        daily,
        liq.groupby(q.date).sum().reindex(daily.index).to_numpy(),
    )
    a = daily.to_numpy()
    rms = np.sqrt(a.sum(axis=0) / liq.sum())
    np.testing.assert_allclose(
        rms, [next(r["rmse"] for r in s["metrics"] if r["model"] == k) for k in MODELS]
    )
    print("  RMSE", rms, flush=True)
    est = gain(a.sum(axis=0))
    primary = [next(r for r in s["primary"] if r["reference"] == k) for k in REFS]
    np.testing.assert_allclose(est, [r["gain_pct"] for r in primary])
    out = {
        "result": "PASS",
        "dates": len(daily),
        "liquid_dates": c["liquid_dates"],
        "pairs": c["liquid"],
        "rmse": dict(zip(MODELS, rms)),
        "gain_pct": dict(zip(REFS, est)),
    }
    if len(a) >= 30:
        z, p, p2, bounds = one_test(a, c["bootstrap"], c["seed"])
        for k, v in [
            ("z_hac", z),
            ("p_holm", p),
            ("low_pct", bounds[0]),
            ("high_pct", bounds[1]),
        ]:
            np.testing.assert_allclose(v, [r[k] for r in primary], rtol=1e-8, atol=1e-8)
        require(
            bool(((p < 0.05) & (bounds[0] > 0)).all()) == s["joint_criteria"],
            "Joint decision",
        )
        out.update(
            p_one_sided_holm=p.tolist(),
            p_two_sided_holm_diagnostic=p2.tolist(),
            ci95=bounds.T.tolist(),
            reference_order=REFS,
        )
        for idx, ref in enumerate(REFS):
            worst = daily.nlargest(3, ref)
            mask = ~daily.index.isin(worst.index)
            out["largest3_" + ref] = {
                "opening_dates": list(map(int, worst.index)),
                "reference_sse_pct": float(100 * worst[ref].sum() / daily[ref].sum()),
                "gain_omitting_three_pct": float(gain(a[mask].sum(axis=0))[idx]),
            }
        yr = daily.groupby(daily.index // 10000).sum().to_numpy()
        influences = gain(a.sum(axis=0) - yr)
        out.update(
            positive_years=(gain(yr) > 0).sum(axis=0).tolist(),
            years=len(yr),
            min_excluding_year=influences.min(axis=0).tolist(),
            min_excluding_day=gain(a.sum(axis=0) - a).min(axis=0).tolist(),
        )
    out["legacy"] = old_deltas(old, q, c["panel"])
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--cuda-main", type=Path)
    ap.add_argument("--cuda-december", type=Path)
    args = ap.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    validate(args.run)
    result = {}
    for panel, table in json.loads((args.run / "summary.json").read_text()).items():
        require(
            panel in ("historical", "recent", "december"),
            "Supply the parent study directory",
        )
        require(
            json.loads((args.run / panel / "summary.json").read_text()) == table,
            "Root summary mismatch",
        )
        print("Checking", panel, flush=True)
        result[panel] = check(
            args.run / panel,
            {"recent": args.cuda_main, "december": args.cuda_december}.get(panel),
        )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    print("PASS", args.out)


if __name__ == "__main__":
    main()
