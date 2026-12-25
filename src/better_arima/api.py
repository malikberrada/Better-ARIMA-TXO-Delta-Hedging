"""Public one-step forecast interface. No next-day premium accepted as a regressor."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .backend import Engine
from .correction import apply
from .dynamics import nodes
from .experiment import benchmarks, predict
from .progress import Progress
from .surface import decode, fit_slice, price


def forecast_book(
    run_dir, date, book, gap=1, shock=0.0, device="auto", quiet=True, grid=None
):
    """Input F, K, days, cp (+1/-1), mid, optional scenario F1. Shock is log-return.
    The scenario affects only conditional pricing. The ex-ante and delta columns
    depend on the current book, the day gap and the saved state at date.
    """
    run_dir = Path(run_dir)
    cfg = json.loads((run_dir / "summary.json").read_text())["config"]
    d = int(str(date).replace("-", ""))
    with np.load(run_dir / "state.npz", allow_pickle=False) as s:
        ids = np.where(s["date"] == d)[0]
        if not len(ids) or d < 20240101:
            raise ValueError("Choose an out-of-sample state date in this run")
        i = ids[0]
        z = s["z"][i : i + 1]
        coef = s["coef"][i : i + 1]
        base = s["base"][i : i + 1]
        hw = s["hw"][i]
        mix = s["mix"][:, i : i + 1, :]
    rate = cfg["rate"]
    o = pd.DataFrame(book).copy().reset_index(drop=True)
    required = ["F", "K", "days", "cp", "mid"]
    if (
        not len(o)
        or not np.isfinite(o[required].values).all()
        or not np.isfinite(shock)
    ):
        raise ValueError("Empty or nonfinite book")
    if (
        gap <= 0
        or (o.days <= gap).any()
        or (o[["F", "K", "mid"]] <= 0).any().any()
        or (o.cp.abs() != 1).any()
    ):
        raise ValueError("Require prices > 0, days > gap > 0 and cp in {-1,1}")
    o["date"] = d
    o["idx"] = 0
    o["gap"] = gap
    o["series"] = o.days
    o["t"] = o.days / 365
    o["t1"] = (o.days - gap) / 365
    o["cash"] = o.mid * np.exp(rate * gap / 365)
    if "F1" not in o:
        o["F1"] = o.F * np.exp(shock)
    if (o.F1 <= 0).any() or o.groupby("series")[
        ["F", "F1"]
    ].nunique().to_numpy().max() != 1:
        raise ValueError("One positive forward per expiry is required")
    pr = Progress(quiet=quiet)
    with Engine(device) as eng:
        mat = np.column_stack([o.F, o.K, o.t, o.cp, np.full(len(o), rate)])
        v = eng.evaluate(0, np.column_stack([mat, o.mid]))
        if (v[:, 0] <= 0).any():
            raise ValueError("At least one mid outside the Black inversion range")
        o["iv"] = v[:, 0]
        o["delta"] = v[:, 2]
        o["vega"] = v[:, 4]
        feat = (o.vega / o.F / np.sqrt(o.t)).values[:, None] * np.stack(
            [np.ones(len(o)), o.delta, o.delta**2], axis=1
        )
        o["hedge_hw"] = o.delta + (feat * hw[(o.cp.values > 0).astype(int)]).sum(axis=1)
        sv = eng.evaluate(
            2, np.column_stack([mat, np.repeat(decode(z), len(o), axis=0)])
        )
        o["p0ssvi"] = sv[:, 0]
        for j, k in enumerate(
            [
                "delta_ssvi",
                "gamma_ssvi",
                "iv_ssvi",
                "vega_black_ssvi",
                "theta_ssvi",
                "rho_ssvi",
            ],
            1,
        ):
            o[k] = sv[:, j]
        benchmarks(o, mix, rate, eng)
        node = nodes(mix, cfg["order"])
        for model in pr.track(["ssvi", "arima", "hybrid"], "01/02 Scenario projection"):
            p, h, c, _ = predict(
                o,
                z,
                coef,
                base,
                np.array([0.0, shock]),
                node,
                eng,
                rate,
                model,
                cfg["alpha"],
            )
            o["pre_" + model] = p
            o["cond_" + model] = c
            o["hedge_" + model] = (
                h if model != "hybrid" else o.delta + cfg["beta"] * (h - o.delta)
            )
        apply(
            o,
            {k: np.array(v) for k, v in cfg["correction"].items()},
            mix,
            rate,
            pr,
            {},
            grid or cfg["grid_type"],
            prefix="02/02",
        )
    return o


def fit_ssvi(F, K, T, vol, spread=None, vega=None):
    """Fit one full date from IV quotes. Vols as decimals, time in years."""
    x = np.broadcast_arrays(
        F, K, T, vol, 1.0 if spread is None else spread, 1.0 if vega is None else vega
    )
    a = np.column_stack([v.ravel() for v in x])
    if not np.isfinite(a).all() or (a <= 0).any() or len(a) < 6:
        raise ValueError("Provide at least six valid positive nodes")
    f, k, t, vol, s, v = a.T
    z, rms = fit_slice(np.column_stack([t, np.log(k / f), vol, s, v]))
    return decode(z), float(rms)


def price_on_date(run_dir, date, forward, strike, days, kind, device="cpu"):
    """Value a European option on the saved date's fitted surface, in index points."""
    root = Path(run_dir)
    date = int(str(date).replace("-", ""))
    if kind not in ("put", "call"):
        raise ValueError("kind must be call or put")
    if (
        not np.isfinite([forward, strike, days]).all()
        or min(forward, strike, days) <= 0
        or int(days) != days
    ):
        raise ValueError(
            "Use positive finite futures and strike prices, and whole calendar days"
        )
    cfg = json.loads((root / "summary.json").read_text(encoding="utf-8"))["config"]
    factors = pd.read_csv(root / "factors.csv", float_precision="round_trip")
    selected = factors.loc[factors.date == date, ["v0", "v1", "v2", "rho", "eta"]]
    if len(selected) != 1:
        raise ValueError("Choose a unique calibration date in factors.csv")
    rate = cfg["rate"]
    outcome = price(
        forward,
        strike,
        days / 365,
        1 if kind == "call" else -1,
        selected.iloc[0].to_numpy(),
        rate,
        device,
    )
    return {
        "date": date,
        "type": kind,
        "forward": float(forward),
        "strike": float(strike),
        "days": int(days),
        "rate": rate,
        "units": "index points",
        **{name: float(value) for name, value in outcome.items()},
    }
