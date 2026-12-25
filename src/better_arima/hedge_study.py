"""Reproducible, separate transfer test and modern diagnostic on TAIFEX quotes."""

from pathlib import Path
import json
import time
import numpy as np
import pandas as pd
from . import dynamics as dyn
from . import hedge_rule as rule
from .backend import Engine
from .data import DATA, load, sha
from .experiment import hull_white
from .hedge_stats import score
from .progress import Progress
from .surface import prepare


def design_matches():
    folder = Path(__file__).parent
    lock = folder / "gel.sha256"
    if not lock.is_file():
        return False
    for line in lock.read_text(encoding="utf-8").splitlines():
        digest, filename = line.split(maxsplit=1)
        rel = filename.removeprefix("src/better_arima/").removeprefix("docs/")
        target = folder / rel
        if not target.is_file() or sha(target) != digest:
            return False
    return True


def inputs(o):
    o["liquid"] = (
        (o.ask1 - o.bid1 <= np.maximum(2.5, 0.20 * o.mid1))
        & (o.fa1 - o.fb1 <= np.maximum(9, 0.0007 * o.F1))
        & (o.volume1 > 0)
    )
    return o


def exposure(q, features, z, coef, nodes, eng, rate=rule.RATE):
    book = q[rule.INPUTS].copy()
    full = rule.quadrature(book, z, coef, nodes, eng, rate)
    sub = rule.quadrature(book, z, coef, nodes, eng, rate, mode="frozen")
    h = rule.compute(book, features, full)
    h["frozen_surface"] = rule.compute(book, features, sub)["adaptive"]
    h["scenario"] = full
    return h


def save_state(path, dates, start, z, coef, mix, sig, hw):
    np.savez_compressed(
        path,
        date=dates[start:],
        z=z[start:],
        coef=coef[start:],
        mix=np.array(mix)[:, start:, :],
        feedback=sig[start:],
        hw=hw[start:],
    )


def run_panel(
    out,
    panel="historical",
    device="auto",
    workers=0,
    ordinal=0,
    bootstrap=rule.BOOTSTRAP,
    root=DATA,
    quiet=False,
    progress=None,
):
    if bootstrap < 100:
        raise ValueError("Use at least 100 bootstrap draws")
    out = Path(out)
    root = Path(root)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Choose a fresh output directory: {out}")
    out.mkdir(exist_ok=True, parents=True)
    pr = progress or Progress(out, quiet)
    pr.show("01/10 SHA256 + engine")
    path = root / "historical" if panel == "historical" else root
    raw = load(path)
    hashes = [sha(path / "manifest.json")]
    if panel == "december":
        extra = load(root / "december")
        hashes.append(sha(root / "december" / "manifest.json"))
        raw = tuple(pd.concat([x, y], ignore_index=True) for x, y in zip(raw, extra))
    first, test_year = {
        "historical": (20060101, 20080101),
        "recent": (20220101, 20240101),
        "december": (20220101, 20261201),
    }[panel]
    with Engine(device, workers, ordinal) as eng:
        pr.show("01/10 SHA256 + engine", 1, msg=f"{eng.device} {len(raw[0]):,} quotes")
        dates, r, z, rms, pairs, attr = prepare(raw, eng, rule.RATE, pr)
        start = int(np.searchsorted(dates, first))
        params, state, _ = dyn.estimate(eng, r, start, pr)
        mix, stress, aux, _ = dyn.regime_features(r, params, state, -4.0)
        _, coef = dyn.forecast(z, r, stress, aux, start, pr)
        nodes = dyn.nodes(mix, rule.ORDER)
        pr.show("06/10 Causal feedback + HW")
        q = inputs(pairs)
        q["hedge_black"] = q.delta
        q["hedge_hw"], hw_params = hull_white(q, start, len(dates))
        sig = rule.feedback(q, dates, r, z)
        threshold = np.quantile(stress[1:start], 0.8)
        pr.show("06/10 Causal feedback + HW", 1)
        pr.show("07/10 Quadrature + controls")
        test = q[q.date >= test_year].copy().reset_index(drop=True)
        for key, h in exposure(test, sig, z, coef, nodes, eng).items():
            test["hedge_" + key] = h
        test["stress"] = stress[test.idx] >= threshold
        test["switch"] = test.stress != (stress[test.idx - 1] >= threshold)
        test["p_high"] = stress[test.idx]
        test["n_TX_long_option"] = -test.hedge_adaptive / 4
        test["planned_gap"] = rule.planning_gap(test.date.values)
        pr.show("07/10 Quadrature + controls", 1)
        engine = eng.device
        fallback = eng.reason
    pr.show("08/10 Audit + CSV")
    test.to_csv(
        out / "predictions.csv.gz",
        index=False,
        compression={"method": "gzip", "compresslevel": 3, "mtime": 0},
    )
    attr.to_csv(out / "availability.csv", index=False)
    pd.DataFrame(
        dict(
            date=dates,
            response=sig[:, 0],
            leverage=sig[:, 1],
            trend=sig[:, 2],
            p_high=stress,
            iv_fit_rmse=rms,
        )
    ).to_csv(out / "signals.csv", index=False)
    save_state(
        out / "hedge_state.npz",
        dates,
        np.searchsorted(dates, test_year),
        z,
        coef,
        mix,
        sig,
        hw_params,
    )
    a = test[test.observed].copy().reset_index(drop=True)
    pr.show("08/10 Audit + CSV", 1, msg=f"{len(a):,} matched")
    info = score(a, out, bootstrap, rule.SEED, pr)
    pr.show("10/10 Results + hashes")
    cfg = dict(
        version="1.1.0",
        design_matches=design_matches(),
        protocol_sha256=sha(Path(__file__).with_name("protocole-avant-test.md")),
        panel=panel,
        engine=engine,
        reason=fallback,
        train_until=int(dates[start - 1]),
        from_date=int(a.date.min()),
        last_exit=int(a.next.max()),
        eligible=len(test),
        matched=len(a),
        liquid=int(a.liquid.sum()),
        trading_dates=a.date.nunique(),
        liquid_dates=a[a.liquid].date.nunique(),
        calendar_differences=int((a.gap != a.planned_gap).sum()),
        manifest_sha256=hashes,
        rule_sha256=sha(Path(rule.__file__)),
        filter_parameters=params.tolist(),
        seed=rule.SEED,
        block=rule.BLOCK,
        bootstrap=bootstrap,
        rate=rule.RATE,
        order=rule.ORDER,
        alpha=rule.ALPHA,
        seconds=round(time.monotonic() - pr.start, 3),
    )
    info["config"] = cfg
    info["status"] = (
        "historical_transfer"
        if panel == "historical"
        and bootstrap == rule.BOOTSTRAP
        and root == DATA
        and cfg["design_matches"]
        else "exploratory"
    )
    (out / "summary.json").write_text(json.dumps(info, indent=2, allow_nan=False))
    (out / "DATA_NOTICE.md").write_bytes(
        Path(__file__).with_name("DATA_NOTICE.md").read_bytes()
    )
    (out / "SHA256SUMS").write_text(
        "".join(
            f"{sha(p)}  {p.name}\n"
            for p in sorted(out.iterdir())
            if p.is_file() and p.name not in ("SHA256SUMS", "status.json")
        )
    )
    pr.show("10/10 Results + hashes", 1, msg=str(out / "summary.json"))
    return info


class PanelProgress(Progress):
    def __init__(self, parent, label):
        super().__init__(quiet=True)
        self.parent = parent
        self.label = label

    def show(self, name, *args, **kwargs):
        self.parent.show(self.label + " " + name, *args, **kwargs)


def hedge_study(
    out,
    panel="all",
    device="auto",
    workers=0,
    ordinal=0,
    bootstrap=rule.BOOTSTRAP,
    quiet=False,
    root=DATA,
):
    """Run the three nonoverlapping evaluations without pooling them."""
    out = Path(out)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Use a fresh directory: {out}")
    labels = ("historical", "recent", "december")
    if panel not in (*labels, "all"):
        raise ValueError(panel)
    panels = labels if panel == "all" else (panel,)
    pr = Progress(out, quiet)
    results = {}
    try:
        for i, name in enumerate(panels, 1):
            progress = PanelProgress(pr, f"[{i}/{len(panels)}] {name}")
            results[name] = run_panel(
                out / name,
                name,
                device,
                workers,
                ordinal,
                bootstrap,
                root,
                quiet,
                progress,
            )
        (out / "summary.json").write_text(
            json.dumps(results, indent=2, allow_nan=False), encoding="utf-8"
        )
        (out / "SHA256SUMS").write_text(
            "".join(
                f"{sha(out / name)}  {name}\n"
                for name in ["summary.json", *[k + "/SHA256SUMS" for k in results]]
            ),
            encoding="utf-8",
        )
        pr.show("10/10 Hedge study complete", 1, msg=str(out / "summary.json"))
    except (KeyboardInterrupt, Exception) as exc:
        status = out / "status.json"
        if status.is_file():
            import os

            obj = json.loads(status.read_text(encoding="utf-8"))
            obj["error"] = str(exc) or "Interrupted"
            tmp = out / "error.tmp"
            tmp.write_text(json.dumps(obj), encoding="utf-8")
            os.replace(tmp, status)
        raise
    return results


def hedge_book(model, date, book=None, device="auto", workers=0, ordinal=0):
    """Replay an as-of close state. No future inputs. TX quantity for one long TXO."""
    model = Path(model)
    cfg = json.loads((model / "summary.json").read_text(encoding="utf-8"))["config"]
    if cfg.get("rule_sha256") != sha(Path(rule.__file__)):
        raise ValueError("The state does not match this hedge rule")
    state = model / "hedge_state.npz"
    checks = {
        line.split()[1]: line.split()[0]
        for line in (model / "SHA256SUMS").read_text().splitlines()
    }
    if sha(state) != checks[state.name]:
        raise ValueError("State checksum mismatch")
    with np.load(state, allow_pickle=False) as a:
        where = np.flatnonzero(a["date"] == date)
        if where.size != 1:
            raise ValueError("No saved state for this date")
        i = int(where[0])
        z = a["z"][[i]]
        coef = a["coef"][[i]]
        mix = tuple(a["mix"][:, i : i + 1, :])
        features = a["feedback"][[i]]
        params = a["hw"][i]
    cols = ["F", "K", "days", "cp", "mid"]
    included = book is None
    if included:
        folder = {"historical": "historical", "recent": "", "december": "december"}[
            cfg["panel"]
        ]
        path = DATA / folder
        if sha(path / "manifest.json") != cfg["manifest_sha256"][-1]:
            raise ValueError("For custom data, provide a same-date --book")
        p = load(path)[0]
        keep = (
            (p.date == date)
            & (p.cp * p.k >= 0)
            & (p.k.abs() <= 0.085)
            & (p.mid >= 5)
            & (p.volume > 0)
            & p.days.between(7, 90)
            & (p.ask - p.bid <= np.maximum(2.5, 0.20 * p.mid))
            & (p.fa - p.fb <= np.maximum(9, 0.0007 * p.F))
        )
        book = p.loc[keep, cols]
    if book.empty or not set(cols).issubset(book):
        raise ValueError("Supply a nonempty F,K,days,cp,mid book for this date")
    if "date" in book and (book.date != date).any():
        raise ValueError("Book date and state date differ")
    o = book[cols].astype(float).reset_index(drop=True)
    if (
        not np.isfinite(o.to_numpy()).all()
        or (o[["F", "K", "mid"]].to_numpy() <= 0).any()
        or not o.days.between(7, 90).all()
        or (o.days % 1 != 0).any()
        or not o.cp.isin([-1, 1]).all()
        or (o.groupby("days").F.nunique() > 1).any()
    ):
        raise ValueError(
            "Invalid prices, cp, or days. One future per expiry, 7–90 days."
        )
    o.insert(0, "date", int(date))
    o["idx"] = 0
    o["t"] = o.days / 365
    with Engine(device, workers, ordinal) as engine:
        x = engine.evaluate(
            0, np.column_stack([o.F, o.K, o.t, o.cp, np.full(len(o), rule.RATE), o.mid])
        )
        o["iv"], o["delta"], o["vega"] = x[:, 0], x[:, 2], x[:, 4]
        if included:
            o = o[o.iv.between(0.025, 1.50)].reset_index(drop=True)
        if o.empty or not o.iv.between(0.025, 1.50).all():
            raise ValueError("At least one IV outside the study range")
        o["hedge_black"] = o.delta
        design = rule.sensitivity(o.vega, o.F, o.t)[:, None] * np.column_stack(
            [np.ones(len(o)), o.delta, o.delta**2]
        )
        o["hedge_hw"] = o.delta + (design * params[(o.cp.values > 0).astype(int)]).sum(
            axis=1
        )
        new = exposure(o, features, z, coef, dyn.nodes(mix, rule.ORDER), engine)
        o["hedge_adaptive"] = new["adaptive"]
        o["n_TX_long_option"] = -o.hedge_adaptive / 4
    return o.drop(columns=["idx", "delta", "t"])
