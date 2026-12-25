"""Cluster losses by opening session. Keep the same block draws across all models."""

import numpy as np
import pandas as pd
from scipy.special import ndtr
from .hedge_rule import BLOCK, REFERENCES


def holm(p):
    vals = np.asarray(p, dtype=float)
    idx = np.argsort(vals)
    out = np.zeros_like(vals)
    out[idx] = np.minimum(
        1, np.maximum.accumulate(vals[idx] * np.arange(len(idx), 0, -1))
    )
    return out


def hac(diff, lag=9):
    """One-sided normal approximation for mean(reference SSE - candidate SSE)."""
    x = np.asarray(diff, dtype=float)
    if x.ndim != 1 or len(x) <= lag or not np.isfinite(x).all():
        raise ValueError("Expected a finite series longer than the lag")
    u = x - x.mean()
    var = u @ u + 2 * sum(
        (1 - j / (lag + 1)) * (u[j:] @ u[:-j]) for j in range(1, lag + 1)
    )
    if var <= 1e-24:
        return 0.0, 1.0
    z = x.sum() / np.sqrt(var)
    return float(z), float(ndtr(-z))


def block_sums(a, reps, block, seed, pr=None, name="09/10 Bootstrap"):
    """Exactly the circular block draws in statistics.bootstrap_draws, with bounded RAM."""
    a = np.asarray(a, float)
    n = len(a)
    if not 0 < block <= n:
        raise ValueError("Invalid block length")
    gen = np.random.default_rng(seed)
    q, r = divmod(n, block)
    idx = np.arange(n)

    def wrap(k):
        return sum(a[(idx + t) % n] for t in range(k))

    full = wrap(block)
    tail = wrap(r) if r else None
    out = np.zeros((reps, a.shape[1]))
    if pr:
        pr.show(name, 0, reps)
    # Restrict memory per batch, including the three-dimensional gather.
    size = max(8, min(500, 3500000 // max(1, q * a.shape[1])))
    for i in range(0, reps, size):
        m = min(size, reps - i)
        starts = gen.integers(n, size=(m, q + int(r > 0)))
        draws = full[starts[:, :q]].sum(axis=1)
        if r:
            draws += tail[starts[:, q]]
        out[i : i + m] = draws
        if pr:
            pr.show(name, i + m, reps)
    return out


def leave_one_out(date, counts, primary, names, models):
    """Exclude only groups leaving a nonempty sample with positive benchmark loss."""
    cols = ["unit", "omitted", "reference", "gain_pct", "reference_sse_share_pct"]
    rows = []
    for unit, labels in (("day", date), ("year", date // 10000)):
        levels, group = np.unique(labels, return_inverse=True)
        group = group.ravel()
        remaining = counts.sum() - np.bincount(
            group, weights=counts, minlength=len(levels)
        )
        for ref in REFERENCES:
            loss = primary[:, [names, models.index(ref)]]
            totals = loss.sum(axis=0)
            sums = np.stack([np.bincount(group, weights=x) for x in loss.T], axis=1)
            left = totals - sums
            for i in np.flatnonzero(remaining > 0):
                # Avoid cancellation when one group explains almost all of the loss.
                pair = left[i]
                if np.any(pair <= totals * 1e-10):
                    pair = loss[group != i].sum(axis=0)
                num, den = pair
                if den > 0:
                    rows.append(
                        (
                            unit,
                            int(levels[i]),
                            ref,
                            100 * (1 - np.sqrt(num / den)),
                            100 * sums[i, 1] / totals[1],
                        )
                    )
    return pd.DataFrame(rows, columns=cols)


def score(o, out, reps, seed, pr):
    date, j = np.unique(o.date.values, return_inverse=True)
    n = len(date)
    j = j.ravel()
    clean = o.liquid.to_numpy(bool)
    masks = [
        ("liquid", clean),
        ("all_quotes", np.ones(len(o), bool)),
        ("stress", clean & o.stress.values),
        ("normal", clean & ~o.stress.values),
        ("switch", clean & o.switch.values),
        ("call", clean & (o.cp.values > 0)),
        ("put", clean & (o.cp.values < 0)),
        ("7_30d", clean & (o.days.values <= 30)),
        ("31_90d", clean & (o.days.values > 30)),
    ]
    masks.extend(
        (str(yr), clean & (o.date.values // 10000 == yr))
        for yr in np.unique(date // 10000)
    )
    models = [c[6:] for c in o.columns if c.startswith("hedge_")]
    hedge = o[["hedge_" + m for m in models]].to_numpy()
    y = (o.mid1 - o.cash).values[:, None]
    move = (o.F1 - o.F).values[:, None]
    err = y - hedge * move
    if not np.isfinite(err).all():
        raise ValueError("Non-finite matched error")

    def losses(e, sel):
        return np.stack(
            [np.bincount(j[sel], weights=v[sel] ** 2, minlength=n) for v in e.T], axis=1
        )

    combos = []
    points = []
    scores = []
    metadata = []
    daily = {"date": date}
    names = models.index("adaptive")

    def compare(tag, t, refs):
        for ref in refs:
            loc = models.index(ref)
            val = t[:, [names, loc]]
            if np.any(val.sum(axis=0) <= 0):
                continue
            combos.append(val)
            metadata.append((tag, ref))

    for tag, sel in masks:
        if not sel.any():
            continue
        t = losses(err, sel)
        counts = np.bincount(j[sel], minlength=n)
        for l, m in enumerate(models):
            e = err[sel, l]
            scores.append(
                dict(
                    sample=tag,
                    model=m,
                    pairs=int(sel.sum()),
                    dates=int(np.count_nonzero(counts)),
                    rmse=np.sqrt(np.mean(e * e)),
                    mae=np.mean(np.abs(e)),
                    bias=e.mean(),
                    p95=np.quantile(np.abs(e), 0.95),
                )
            )
        if tag in ("liquid", "all_quotes"):
            for l, m in enumerate(models):
                daily[tag + "_" + m] = t[:, l]
            daily[tag + "_n"] = counts
        compare(
            tag,
            t,
            (
                [m for m in models if m != "adaptive"]
                if tag in ("liquid", "all_quotes")
                else REFERENCES
            ),
        )
    ft = 0.5 * (o.fa - o.fb + o.fa1 - o.fb1).values[:, None]
    opt = 0.5 * ((o.ask - o.bid) * (o.cash / o.mid) + (o.ask1 - o.bid1)).values[:, None]
    # Long option, futures bought or sold. Costs are stylized half-spreads on both dates.
    scaled = err / o.F.values[:, None] * 1e4
    variants = [
        ("bp", scaled),
        ("futures_spread", err - ft * np.abs(hedge)),
        ("roundtrip", err - ft * np.abs(hedge) - opt),
    ]
    for options in [1, 20, 100]:
        # The future multiplier is four times the TXO multiplier.
        h = 4 * np.rint(hedge * options / 4) / options
        variants.append((f"lot_{options}", y - move * h))
        variants.append(
            (f"lot_{options}_roundtrip", y - move * h - ft * np.abs(h) - opt)
        )
    for tag, e in variants:
        compare(tag, losses(e, clean), REFERENCES)
    primary = losses(err, clean)
    counts = np.bincount(j[clean], minlength=n)
    compare("equal_day", primary / np.maximum(counts[:, None], 1), REFERENCES)
    submodels = ["adaptive", *REFERENCES]
    rms = pd.DataFrame(scores)
    rms.to_csv(out / "metrics.csv", index=False)
    pd.DataFrame(daily).to_csv(out / "daily_sse.csv", index=False)
    leave_one_out(date, counts, primary, names, models).to_csv(
        out / "leave_out.csv", index=False
    )
    # Deduplicate daily columns to keep bootstrap allocation small.
    arr = np.concatenate(combos, axis=1)
    index = {}
    rev = []
    cols = []
    for col in arr.T:
        k = col.tobytes()
        if k not in index:
            index[k] = len(cols)
            cols.append(col)
        rev.append(index[k])
    reverse = np.asarray(rev).reshape(-1, 2)
    # The December diagnostic has 15 dates. Keep point estimates only on short panels.
    if n < 3 * BLOCK:
        for (tag, ref), t in zip(metadata, combos):
            points.append(
                dict(
                    sample=tag,
                    reference=ref,
                    block=BLOCK,
                    gain_pct=100 * (1 - np.sqrt(t[:, 0].sum() / t[:, 1].sum())),
                    low_pct=None,
                    high_pct=None,
                    n_valid=0,
                    z_hac=None,
                    p_one_sided=None,
                    p_holm=None,
                )
            )
        pr.show("09/10 Short series", 1, msg="Descriptive only / no inference")
        pd.DataFrame(points).to_csv(out / "comparisons.csv", index=False)
        return dict(
            primary=[
                dict(v, both_criteria=None)
                for v in points
                if v["sample"] == "liquid" and v["reference"] in REFERENCES
            ],
            metrics=rms[
                (rms["sample"] == "liquid") & rms.model.isin(submodels)
            ].to_dict("records"),
            joint_criteria=None,
        )
    for block in [BLOCK, 5, 20]:
        if n < block:
            continue
        main = block == BLOCK
        if main:
            ids = list(range(len(combos)))
        else:
            ids = [
                i
                for i, (tag, ref) in enumerate(metadata)
                if tag in ("liquid", "all_quotes") and ref in REFERENCES
            ]
        loc, sub = np.unique(reverse[ids].ravel(), return_inverse=True)
        sub = sub.reshape(-1, 2)
        draws = block_sums(
            np.stack([cols[k] for k in loc], axis=1),
            reps,
            block,
            seed,
            pr,
            "09/10 Bootstrap L=" + str(block),
        )
        for k, (x, b) in zip(ids, sub):
            tag, ref = metadata[k]
            t = combos[k]
            u = draws[:, x]
            d = draws[:, b]
            ok = d > 0
            q = 100 * (1 - np.sqrt(u[ok] / d[ok]))
            gain = 100 * (1 - np.sqrt(t[:, 0].sum() / t[:, 1].sum()))
            lo, hi = np.quantile(q, [0.025, 0.975])
            z, p = hac(t[:, 1] - t[:, 0], block - 1)
            points.append(
                dict(
                    sample=tag,
                    reference=ref,
                    block=block,
                    gain_pct=gain,
                    low_pct=lo,
                    high_pct=hi,
                    n_valid=int(ok.sum()),
                    z_hac=z,
                    p_one_sided=p,
                )
            )
    tab = pd.DataFrame(points)
    tab["p_holm"] = np.nan
    ix = (
        tab["sample"].eq("liquid")
        & tab.block.eq(BLOCK)
        & tab.reference.isin(REFERENCES)
    )
    if ix.sum() != 2:
        raise ValueError("Two primary comparisons required")
    tab.loc[ix, "p_holm"] = holm(tab.loc[ix, "p_one_sided"].values)
    tab.to_csv(out / "comparisons.csv", index=False)
    headline = tab[ix].copy()
    headline["both_criteria"] = (headline.p_holm < 0.05) & (headline.low_pct > 0)
    headline = headline.to_dict("records")
    base_table = rms[(rms["sample"] == "liquid") & rms.model.isin(submodels)].to_dict(
        "records"
    )
    return dict(
        primary=headline,
        metrics=base_table,
        joint_criteria=all(r["both_criteria"] for r in headline),
    )
