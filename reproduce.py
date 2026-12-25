"""Rebuild the native wheel and replicate the corrected TXO study from source."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REF = ROOT / "reference"
PKG = ROOT / "src/better_arima"
PY = ROOT / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
PANELS = {"historical": 4890, "recent": 1384, "december": 30}
RTOL = 1e-7
ATOL = 1e-7


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_inputs():
    lock = ROOT / "docs/gel.sha256"
    for name in ("gel.sha256", "protocole-avant-test.md"):
        if digest(ROOT / "docs" / name) != digest(PKG / name):
            raise ValueError(f"Packaged copy differs from docs/{name}")
    if digest(ROOT / "DATA_NOTICE.md") != digest(PKG / "DATA_NOTICE.md"):
        raise ValueError("Data attribution differs between source and package")
    lines = lock.read_text(encoding="utf-8").splitlines()
    if len(lines) != 8:
        raise ValueError("Expected eight frozen entries")
    for line in lines:
        want, filename = line.split(maxsplit=1)
        if digest(ROOT / filename) != want:
            raise ValueError(f"Frozen SHA-256 mismatch for {filename}")
    meta = read_json(REF / "provenance.json")["panels"]
    expected = read_json(REF / "expected.json")
    for label, panel, subdir in [
        ("2002-2017", "historical", "historical"),
        ("2018-2026-11", "recent", ""),
        ("2026-12-01-22", "december", "december"),
    ]:
        path = PKG / "data" / subdir
        if (
            digest(path / "manifest.json")
            != expected[panel]["config"]["manifest_sha256"][-1]
        ):
            raise ValueError(f"Manifest SHA-256 mismatch for {label}")
        for key, name in [("quotes", "txo.csv.gz"), ("futures", "tx.csv")]:
            if digest(path / name) != meta[label]["sha256"][key]:
                raise ValueError(f"Data SHA-256 mismatch for {label}/{name}")
    print("PASS | 8 frozen entries, 3 manifests and 6 input files", flush=True)


def compare(expected, actual, key="root"):
    """Check the entire structure, including omitted values, booleans and keys."""
    if type(expected) is not type(actual):
        raise ValueError(f"{key}: wrong type {type(actual).__name__}")
    if isinstance(expected, dict):
        if expected.keys() != actual.keys():
            raise ValueError(f"{key}: key mismatch {expected.keys() ^ actual.keys()}")
        for name, item in expected.items():
            compare(item, actual[name], f"{key}.{name}")
    elif isinstance(expected, list):
        if len(expected) != len(actual):
            raise ValueError(
                f"{key}: expected {len(expected)} entries, got {len(actual)}"
            )
        for i, item in enumerate(expected):
            compare(item, actual[i], f"{key}[{i}]")
    elif isinstance(expected, float):
        if not math.isfinite(actual) or not math.isclose(
            expected, actual, rel_tol=RTOL, abs_tol=ATOL
        ):
            raise ValueError(f"{key}: expected {expected}, got {actual}")
    elif expected != actual:
        raise ValueError(f"{key}: expected {expected!r}, got {actual!r}")


def read_table(path):
    with path.open(encoding="utf-8", newline="") as f:
        rows = list(csv.reader(f))
    head = rows[0]
    labels = {"sample", "reference", "model"}
    counts = {"block", "pairs", "dates", "n_valid"}
    for i, row in enumerate(rows[1:], 2):
        if len(row) != len(head):
            raise ValueError(f"Malformed row {i} in {path.name}")
        for j, field in enumerate(head):
            if field not in labels and row[j] != "":
                row[j] = int(row[j]) if field in counts else float(row[j])
    return rows


def check_output(out, device):
    study = out / "study"
    actual = read_json(study / "summary.json")
    for panel in PANELS:
        cfg = actual[panel]["config"]
        if cfg.pop("engine") != device or cfg.pop("reason"):
            raise ValueError(f"Unexpected backend for {panel}")
        cfg.pop("seconds")
    compare(read_json(REF / "expected.json"), actual, "study")
    compare(read_json(REF / "audit.json"), read_json(out / "audit.json"), "audit")
    rows = 0
    for panel, count in PANELS.items():
        for name in ("metrics.csv", "comparisons.csv"):
            want = read_table(REF / panel / name)
            compare(want, read_table(study / panel / name), f"{panel}/{name}")
            rows += len(want) - 1
        with (study / panel / "leave_out.csv").open(encoding="utf-8", newline="") as f:
            omissions = list(csv.DictReader(f))
        if len(omissions) != count or (
            panel == "december" and any(r["unit"] != "day" for r in omissions)
        ):
            raise ValueError(f"{panel}: unexpected leave-one-out sample")
        print(f"PASS | {panel} | {count} leave-one-out rows", flush=True)
    return {"reference_rows": rows, "leave_out_rows": sum(PANELS.values())}


def check_pricing(folder, panel, device):
    """The 1.0.1 console record reports only three decimal places."""
    base = REF / "pricing" / panel
    ref = read_json(
        REF / "pricing.json" if panel == "recent" else base / "console.json"
    )
    result = read_json(folder / "summary.json")
    cfg = result["config"]
    if cfg["engine"] != device or cfg["auto_reason"]:
        raise ValueError("Unexpected pricing backend")
    compare(ref["config"], {k: cfg[k] for k in ref["config"]}, "pricing.config")
    snapshot = read_json(base / "diagnostics.json")
    actual = {
        k: v for k, v in cfg.items() if k not in ("engine", "auto_reason", "seconds")
    }
    compare(snapshot["config"], actual, f"{panel}.pricing.config")
    compare(
        snapshot["diagnostics"],
        read_json(folder / "audit.json"),
        f"{panel}.pricing.diagnostics",
    )
    observed = []
    for row in result["comparisons"]:
        if row["sample"] == "liquid" and row["model"] == "opt":
            observed.append(
                {
                    k: round(row[k], 3) if k.endswith("_pct") else row[k]
                    for k in ref["comparisons"][0]
                }
            )
    compare(ref["comparisons"], observed, "pricing.liquid")
    print("PASS | 3 pricing and legacy hedge comparisons", flush=True)


def reproduce(out, args):
    start = time.monotonic()
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    env.pop("BETTER_ARIMA_CROSS", None)
    env.update(OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1")
    py = [PY, "-I"]
    ba = [*py, "-m", "better_arima"]
    hardware = ["--device", args.device, "--workers", str(args.workers)]
    total = 7 + 3 * int(not args.pricing_only) + int(args.replay)
    phase = 0
    report = {
        "device": args.device,
        "workers": args.workers,
        "replay": args.replay,
        "pricing_only": args.pricing_only,
        "rtol": RTOL,
        "atol": ATOL,
        "status": "RUNNING",
    }

    def save():
        report["elapsed_s"] = round(time.monotonic() - start, 2)
        tmp = out / "validation.tmp"
        tmp.write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        os.replace(tmp, out / "validation.json")

    def stage(label, command=None):
        nonlocal phase
        phase += 1
        report["stage"] = f"{phase}/{total} {label}"
        save()
        print(
            f"\n=== {report['stage']} | elapsed {report['elapsed_s']} s ===", flush=True
        )
        if command:
            subprocess.run(command, cwd=ROOT, env=env, check=True)

    try:
        stage("Verify inputs and fixed design")
        check_inputs()
        flags = ["--verify-gpu"] if args.device == "cuda" else []
        stage(
            "Build, install and verify",
            [sys.executable, "-I", "build_install.py", "--locked", *flags],
        )
        if not args.pricing_only:
            stage(
                "Hedge study",
                [
                    *ba,
                    "hedge-study",
                    *hardware,
                    "--bootstrap",
                    "19999",
                    "--out",
                    out / "study",
                ],
            )
            stage(
                "Independent audit",
                [
                    *py,
                    "audit_hedge.py",
                    "--run",
                    out / "study",
                    "--out",
                    out / "audit.json",
                ],
            )
            stage("Compare with the corrected CUDA reference")
            report.update(check_output(out, args.device))
        report["pricing"] = {}
        for panel, name, extra in (
            ("recent", "pricing", []),
            ("december", "pricing_december", ["--december"]),
        ):
            folder = out / name
            stage(
                f"Pricing | {panel}",
                [
                    *ba,
                    "pricing",
                    *hardware,
                    "--grid",
                    "shared",
                    "--bootstrap",
                    "3000",
                    *extra,
                    "--out",
                    folder,
                ],
            )
            audit_file = out / f"{name}_audit.json"
            stage(
                f"Independent pricing audit | {panel}",
                [
                    *py,
                    "audit_pricing.py",
                    "--run",
                    folder,
                    "--panel",
                    panel,
                    "--out",
                    audit_file,
                ],
            )
            check_pricing(folder, panel, args.device)
            report["pricing"][panel] = read_json(audit_file)
        report["pricing_rows"] = sum(
            t["metrics"] + t["comparisons"] for t in report["pricing"].values()
        )
        report["console_rows"] = 6
        env["BA_TEST_RUN"] = str(out / "pricing")
        stage(
            "Unit and integration tests",
            [*py, "-m", "unittest", "discover", "-s", "tests", "-v"],
        )
        if args.replay:
            stage(
                "Six as-of replays and legacy comparison",
                [
                    *py,
                    "replay_hedge.py",
                    *hardware,
                    "--run",
                    out / "study",
                    "--out",
                    out / "replay",
                ],
            )
        report["status"] = "PASS"
    except (Exception, KeyboardInterrupt) as exc:
        report.update(status="FAIL", error=str(exc) or "Interrupted")
        raise
    finally:
        save()
    print(
        f"\nREPRODUCTION PASS | {report['elapsed_s']} s | {out / 'validation.json'}",
        flush=True,
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    cli.add_argument(
        "--workers",
        type=int,
        default=0,
        help="Native CPU threads. 0 selects automatically.",
    )
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument(
        "--pricing-only",
        action="store_true",
        help="Build and audit pricing on both periods without the adaptive hedge study.",
    )
    mode.add_argument(
        "--replay",
        action="store_true",
        help="Also replay six dates with future input removed.",
    )
    cli.add_argument(
        "--out", type=Path, help="New directory. Default is runs/<UTC timestamp>."
    )
    args = cli.parse_args()
    if (
        sys.version_info[:2] != (3, 12)
        or sys.implementation.name != "cpython"
        or sys.maxsize < 2**32
    ):
        cli.error("Use CPython 3.12 x64. On Windows run py -3.12 reproduce.py")
    if args.workers < 0:
        cli.error("--workers must be nonnegative")
    out = (
        args.out
        or ROOT / "runs" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    ).resolve()
    try:
        out.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        cli.error(f"Choose a new --out directory. Already exists: {out}")
    print(f"Output: {out}", flush=True)
    reproduce(out, args)


if __name__ == "__main__":
    main()
