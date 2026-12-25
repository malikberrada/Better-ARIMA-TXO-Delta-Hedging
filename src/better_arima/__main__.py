import argparse
import json
import time
from pathlib import Path

import pandas as pd

from . import __version__, forecast_book, hedge_book, hedge_study, price_on_date, run
from .backend import compile_ptx
from .data import DATA, load, rebuild
from .verify import benchmark, verify


def main(argv=None):
    cli = argparse.ArgumentParser(
        prog="better-arima",
        description="TXO quantitative research. Progress on stderr, results on stdout.",
    )
    cli.add_argument("--version", action="version", version=__version__)
    sub = cli.add_subparsers(dest="command", required=True)
    core = argparse.ArgumentParser(add_help=False)
    core.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    core.add_argument("--ordinal", type=int, default=0, help="CUDA device index")
    core.add_argument(
        "--workers", type=int, default=0, help="CPU worker threads (0 = automatic)"
    )
    h = sub.add_parser(
        "hedge-study",
        parents=[core],
        help="Evaluate the fixed 1.1.0 hedge, panel by panel",
    )
    h.add_argument("--out", type=Path, required=True)
    h.add_argument(
        "--panel", choices=["all", "historical", "recent", "december"], default="all"
    )
    h.add_argument(
        "--bootstrap",
        type=int,
        default=19999,
        help="Values other than 19999 are exploratory",
    )
    h.add_argument("--quiet", action="store_true")
    h.add_argument("--data", dest="root", type=Path, default=DATA)
    bk = sub.add_parser(
        "hedge-book", parents=[core], help="Replay hedges for a saved date"
    )
    bk.add_argument("--run", dest="model", type=Path, required=True)
    bk.add_argument("--date", type=int, required=True)
    bk.add_argument(
        "--book", type=Path, help="Optional CSV, F,K,days,cp,mid for the same date"
    )
    bk.add_argument("--out", type=Path, required=True)
    dl = sub.add_parser(
        "download-history", help="Rebuild the separate 2002–2017 archive"
    )
    dl.add_argument("--cache", type=Path, required=True)
    dl.add_argument("--out", type=Path, required=True)
    quote = sub.add_parser(
        "price", help="Value one TXO with a saved SSVI surface and report Greeks"
    )
    quote.add_argument("--run", dest="run_dir", type=Path, required=True)
    quote.add_argument(
        "--date", type=int, required=True, help="Saved calibration date (YYYYMMDD)"
    )
    quote.add_argument(
        "--forward", type=float, required=True, help="Same-expiry TX futures price"
    )
    quote.add_argument("--strike", type=float, required=True)
    quote.add_argument(
        "--days", type=int, required=True, help="Calendar days to expiry"
    )
    quote.add_argument("--type", dest="kind", choices=("call", "put"), required=True)
    quote.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    r = sub.add_parser(
        "run",
        aliases=["pricing"],
        parents=[core],
        help="Walk-forward pricing (pricing defaults to shared grid, run to local)",
    )
    r.add_argument("--out", type=Path, required=True)
    r.add_argument("--data", dest="root", type=Path, default=DATA)
    r.add_argument("--rate", type=float, default=0.01)
    r.add_argument("--bootstrap", type=int, default=3000)
    r.add_argument("--block", type=int, default=10)
    r.add_argument("--seed", type=int, default=20261223)
    r.add_argument(
        "--order", type=int, default=9, help="Gauss-Hermite nodes per component"
    )
    r.add_argument("--tilt", type=float, default=-4.0)
    r.add_argument("--window", type=int, default=756)
    r.add_argument("--ridge", type=float, default=60)
    r.add_argument(
        "--grid", dest="grid_type", choices=["local", "shared"], default=None
    )
    r.add_argument(
        "--december",
        action="store_true",
        help="Separate Dec 2026 holdout, shared grid, blocks <=3",
    )
    r.add_argument("--quiet", action="store_true")
    sub.add_parser(
        "verify",
        parents=[core],
        help="Test data digests and numerics, including CPU/CUDA parity on GPU",
    )
    b = sub.add_parser(
        "bench", parents=[core], help="Time the native one-step pricing projection"
    )
    b.add_argument("--n", type=int, default=100000)
    s = sub.add_parser("status", help="Inspect the status file from a second terminal")
    s.add_argument("out", type=Path)
    s.add_argument("--watch", action="store_true")
    d = sub.add_parser(
        "download", help="Rebuild from the TAIFEX annual and monthly archives"
    )
    d.add_argument("--cache", type=Path, required=True)
    d.add_argument("--out", type=Path, required=True)
    c = sub.add_parser("ptx", help="Compile CUDA offline with the NVRTC extra")
    c.add_argument("--arch", type=int, default=86)
    f = sub.add_parser(
        "forecast", help="Use a fitted state with a current book or an included date"
    )
    f.add_argument("--run", dest="model", type=Path, required=True)
    f.add_argument("--date", type=int, required=True, help="YYYYMMDD")
    f.add_argument(
        "--gap", type=int, default=1, help="Calendar days to the next session"
    )
    f.add_argument(
        "--book", type=Path, help="CSV with columns F,K,days,cp,mid and optionally F1"
    )
    f.add_argument("--out", type=Path, required=True)
    f.add_argument(
        "--shock",
        type=float,
        default=0.0,
        help="Scenario log move for conditional columns only",
    )
    f.add_argument("--device", choices=["cpu", "auto", "cuda"], default="auto")
    args = vars(cli.parse_args(argv))
    cmd = args.pop("command")
    if cmd == "price":
        print(json.dumps(price_on_date(**args), indent=2, allow_nan=False))
        return
    if cmd in ("pricing", "run") and args["grid_type"] is None:
        args["grid_type"] = "shared" if cmd == "pricing" else "local"
    if cmd == "hedge-study":
        result = hedge_study(**args)
        for panel, data in result.items():
            cfg = data["config"]
            print(
                f"Better-ARIMA {__version__} | {panel} | {data['status']} | {cfg['engine']} | {cfg['liquid']} pairs | {cfg['liquid_dates']} dates"
            )
            if cfg["reason"]:
                print("CPU fallback", cfg["reason"])
            for row in data["primary"]:
                line = f"adaptive vs {row['reference']}: {row['gain_pct']:+.3f}%"
                if row["p_holm"] is not None:
                    line += f"  95% CI [{row['low_pct']:.3f}, {row['high_pct']:.3f}]  one-sided p(Holm)={row['p_holm']:.6f}"
                print(line)
            if data["status"] == "historical_transfer":
                print("Joint criterion:", "PASS" if data["joint_criteria"] else "FAIL")
            else:
                print("Exploratory only")
        print("Results:", args["out"] / "summary.json")
        return
    if cmd == "hedge-book":
        target = args.pop("out")
        if target.exists():
            raise FileExistsError(target)
        if args["book"]:
            args["book"] = pd.read_csv(args["book"])
        df = hedge_book(**args)
        target.parent.mkdir(exist_ok=True, parents=True)
        df.to_csv(target, index=False, mode="x")
        print(len(df), "rows saved to", target)
        return
    if cmd == "download-history":
        if args["out"].exists() and any(args["out"].iterdir()):
            raise FileExistsError("Choose an empty output directory")
        rebuild(args["cache"], args["out"], historical=True)
        return
    if cmd == "verify":
        print(json.dumps(verify(**args), indent=2))
        return
    if cmd == "bench":
        print(json.dumps(benchmark(**args), indent=2))
        return
    if cmd == "ptx":
        code = compile_ptx(args["arch"], diagnostic=True)
        expected = f".target sm_{args['arch']}".encode()
        if expected not in code or b".entry run(" not in code:
            raise RuntimeError(
                "Unexpected target or missing Better-ARIMA entry point in PTX"
            )
        print("PTX bytes", len(code), "|", expected.decode(), "| run | PASS")
        return
    if cmd == "status":
        last = None
        if args["watch"]:
            for _ in range(100):
                if (args["out"] / "status.json").exists():
                    break
                time.sleep(0.2)
        while True:
            snap = json.loads((args["out"] / "status.json").read_text(encoding="utf-8"))
            if last != snap:
                print(json.dumps(snap, ensure_ascii=False), flush=True)
                last = snap
            if (
                not args["watch"]
                or "error" in snap
                or (
                    snap["stage"].startswith(("10/10", "4/4"))
                    and snap["done"] == snap["total"]
                )
            ):
                return
            time.sleep(1)
    if cmd == "download":
        if args["out"].exists() and any(args["out"].iterdir()):
            raise FileExistsError("Choose an empty output directory")
        rebuild(args["cache"], args["out"])
        rebuild(args["cache"], args["out"] / "december", True)
        return
    if cmd == "forecast":
        if args["out"].exists():
            raise FileExistsError(args["out"])
        if args["book"]:
            book = pd.read_csv(args["book"])
        else:
            a = load(DATA / "december" if args["date"] >= 20261201 else DATA)[0]
            import numpy as np

            book = a[
                (a.date == args["date"])
                & (a.k.abs() <= 0.085)
                & (a.cp * a.k >= 0)
                & (a.days.between(7, 90))
                & (a.mid >= 5)
                & (a.volume > 0)
                & (a.ask - a.bid <= np.maximum(2.5, 0.2 * a.mid))
                & (a.fa - a.fb <= np.maximum(9, 0.0007 * a.F))
            ][["F", "K", "days", "cp", "mid"]]
        res = forecast_book(
            args["model"],
            args["date"],
            book,
            args["gap"],
            args["shock"],
            args["device"],
            quiet=False,
        )
        args["out"].parent.mkdir(exist_ok=True, parents=True)
        res.to_csv(args["out"], index=False)
        print(len(res), "rows saved to", args["out"])
        return
    dest = args["out"]
    status = dest / "status.json"
    if (dest / "summary.json").exists():
        raise FileExistsError("Use a new directory")
    try:
        res = run(**args)
    except (KeyboardInterrupt, Exception) as exc:
        if status.exists():
            obj = json.loads(status.read_text(encoding="utf-8"))
            obj["error"] = str(exc) or "Interrupted"
            status.write_text(json.dumps(obj), encoding="utf-8")
        raise
    cfg = res["config"]
    print(
        f"Better-ARIMA {__version__} | {cfg['engine']} | {cfg['grid_type']} | liquid {cfg['liquid']} / matched {cfg['observed']}"
    )
    if cfg["auto_reason"]:
        print("Auto CPU reason:", cfg["auto_reason"])
    for row in res["comparisons"]:
        if row["sample"] == "liquid":
            print(
                f"{row['task']:6} opt vs {row['reference']}: {row['gain_pct']:+.3f}%  95% CI [{row['low_pct']:.3f}, {row['high_pct']:.3f}]"
            )
    print(
        "See",
        dest / "metrics.csv",
        "and",
        dest / "comparisons.csv",
        "for all baselines and regimes.",
    )


if __name__ == "__main__":
    main()
