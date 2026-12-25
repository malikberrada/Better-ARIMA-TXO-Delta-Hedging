"""TAIFEX public regular-session records, Taiwan OGDL v1.0. See DATA_NOTICE.md."""

import calendar
import datetime as dt
import gzip
import hashlib
import json
import time
import urllib.request as url
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from .progress import Progress

DATA = Path(__file__).with_name("data")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def sources(december_only=False, historical=False):
    if historical:
        for year in range(2002, 2018):
            for kind in ("fut", "opt"):
                yield (
                    f"{kind}{year}.zip",
                    f"https://www.taifex.com.tw/cht/3/{kind}DataDown?down_type=2&his_year={year}",
                )
        return
    if december_only:
        for kind, asset in [("fut", "TX"), ("opt", "TXO")]:
            yield (
                kind + "202612.csv",
                f"https://www.taifex.com.tw/cht/3/{kind}DataDown?down_type=1&commodity_id={asset}&commodity_id2=&queryStartDate=2026%2F12%2F01&queryEndDate=2026%2F12%2F22",
            )
        return
    for year in range(2018, 2027):
        for mo in [0] if year <= 2025 else range(1, 12):
            for kind, asset in [("fut", "TX"), ("opt", "TXO")]:
                base = f"https://www.taifex.com.tw/cht/3/{kind}DataDown?"
                if mo == 0:
                    yield f"{kind}{year}.zip", base + f"down_type=2&his_year={year}"
                else:
                    pre = f"{year}%2F{mo:02d}%2F"
                    yield (
                        f"{kind}{year}{mo:02d}.csv",
                        base
                        + f"down_type=1&commodity_id={asset}&commodity_id2=&queryStartDate={pre}01&queryEndDate={pre}{calendar.monthrange(year, mo)[1]}",
                    )


def fetch(job):
    root, name, link = job
    path = root / name
    for j in range(4):
        try:
            if not path.exists():
                temp = path.with_suffix(".part")
                with url.urlopen(link, timeout=100) as response:
                    temp.write_bytes(response.read())
                temp.replace(path)
            with path.open("rb") as f:
                if not f.read(18).startswith((b"PK", "交易日期".encode("cp950"))):
                    raise ValueError(f"Invalid TAIFEX file {name}")
            return sha(path)
        except Exception:
            if j == 3:
                raise
            time.sleep(1 + j * 2)


def _day(date):
    y, m, d = date.split(b"/")
    return 10000 * int(y) + 100 * int(m) + int(d)


def extract(job):
    root, name, _ = job
    path = root / name
    opt = name[:3] == "opt"
    token = b",TXO," if opt else b",TX,"
    reg = "一般".encode("cp950")
    call = "買權".encode("cp950")
    put = "賣權".encode("cp950")
    acc = []
    closes = []

    def parse(stream):
        header = stream.readline().decode("cp950", errors="replace").split(",")
        historic = int(name[3:7]) < 2017
        if header[12] != "最後最佳買價" or (
            not historic and header[17].strip() != "交易時段"
        ):
            raise ValueError((name, header))
        for line in stream:
            if token not in line:
                continue
            s = line.split(b",")
            series = s[2].strip()
            if (
                len(series) != 6
                or not series.isdigit()
                or (not historic and s[17].strip() != reg)
            ):
                continue
            if opt and s[4] not in (call, put):
                raise ValueError(line)
            if not opt and s[6] not in (b"-", b"") and float(s[6]) > 0:
                closes.append((_day(s[0]), int(series), float(s[6])))
            a, b = s[12:14]
            if a in (b"-", b"") or b in (b"-", b""):
                continue
            bid, ask = float(a), float(b)
            if not (ask >= bid > 0):
                continue
            v = int(float(s[9])) if s[9] not in (b"-", b"") else 0
            acc.append(
                (
                    _day(s[0]),
                    int(series),
                    int(float(s[3])) if opt else 0,
                    (1 if s[4] == call else -1) if opt else 0,
                    bid,
                    ask,
                    v,
                )
            )

    if path.suffix == ".zip":
        with zipfile.ZipFile(path) as z:
            for n in sorted(z.namelist()):
                if n.lower().endswith(".csv"):
                    with z.open(n) as f:
                        parse(f)
    else:
        with path.open("rb") as f:
            parse(f)
    if not acc:
        raise ValueError(f"No matching quotes in {path}")
    return closes, pd.DataFrame(
        acc, columns=["date", "series", "K", "cp", "bid", "ask", "volume"]
    )


def rebuild(root, out, december_only=False, historical=False):
    root = Path(root)
    out = Path(out)
    root.mkdir(exist_ok=True, parents=True)
    out.mkdir(exist_ok=True, parents=True)
    p = Progress(out)
    jobs = [(root, n, u) for n, u in sources(december_only, historical)]
    with ThreadPoolExecutor(2) as ex:
        vals = [ex.submit(fetch, j) for j in jobs]
        digests = [f.result() for f in p.track(vals, "1/4 Download + SHA256")]
        dfs = [extract(j) for j in p.track(jobs, "2/4 TX + TXO decoding")]
    p.show("3/4 Match monthly TXO")
    closes = pd.DataFrame(
        [r for c, _ in dfs for r in c], columns=["date", "series", "close"]
    ).sort_values(["date", "series"])
    closes.to_csv(out / "tx.csv", index=False, lineterminator="\n")
    rec = pd.concat([frame for _, frame in dfs], ignore_index=True)
    fut = (
        rec[rec.cp == 0]
        .drop(columns=["K", "cp"])
        .rename(columns={"bid": "fb", "ask": "fa", "volume": "fv"})
    )
    opts = rec[rec.cp != 0]
    x = opts.merge(fut, on=["date", "series"], validate="many_to_one")
    expiry = {
        int(s): int(
            (
                dt.date(s // 100, s % 100, 15)
                + dt.timedelta(days=(2 - dt.date(s // 100, s % 100, 15).weekday()) % 7)
            ).strftime("%Y%m%d")
        )
        for s in x.series.unique()
    }
    # Third Wednesday moved for Lunar New Year. Verified against last TX trading sessions.
    expiry.update({202301: 20230130, 202602: 20260223})
    if historical:
        # Holidays known before trading. Emergency closures are not used to adjust forecasts.
        expiry.update(
            {
                200401: 20040127,
                200702: 20070226,
                201002: 20100222,
                201006: 20100617,
                201502: 20150224,
            }
        )
    x["expiry"] = x.series.map(expiry)
    x["days"] = (
        pd.to_datetime(x.expiry, format="%Y%m%d")
        - pd.to_datetime(x.date, format="%Y%m%d")
    ).dt.days
    x = x[
        x.days.between(1, 100) & (np.abs(np.log(2 * x.K / (x.fb + x.fa))) <= 0.19)
    ].sort_values(["date", "series", "K", "cp"])
    if x.duplicated(["date", "series", "K", "cp"]).any():
        raise ValueError("duplicate key")
    p.show("3/4 Match monthly TXO", 1)
    p.show("4/4 Compress archive")
    path = out / "txo.csv.gz"
    with (
        path.open("wb") as f,
        gzip.GzipFile(
            filename="", fileobj=f, mode="wb", compresslevel=6, mtime=0
        ) as gz,
    ):
        x.to_csv(gz, index=False, float_format="%.6g", lineterminator="\n")
    doc = {
        "provenance": "TAIFEX, Taiwan, FSC, 2002-2017. Modified. OGDL 1.0. See DATA_NOTICE.md"
        if historical
        else "TAIFEX, Taiwan, FSC, 2018-2026. Modified. OGDL 1.0. See DATA_NOTICE.md",
        "archive_sha256": sha(path),
        "tx_sha256": sha(out / "tx.csv"),
        "rows": len(x),
        "dates": int(x.date.nunique()),
        "sources": [
            {"file": j[1], "url": j[2], "sha256": d} for j, d in zip(jobs, digests)
        ],
    }
    (out / "manifest.json").write_text(json.dumps(doc, indent=2))
    p.show("4/4 Compress archive", 1, msg=f"{len(x):,} quotes")


def load(root=DATA):
    root = Path(root)
    path = root / "txo.csv.gz"
    if sha(path) != json.loads((root / "manifest.json").read_text())["archive_sha256"]:
        raise ValueError("TAIFEX SHA256 mismatch")
    if (
        sha(root / "tx.csv")
        != json.loads((root / "manifest.json").read_text())["tx_sha256"]
    ):
        raise ValueError("TX SHA256 mismatch")
    x = pd.read_csv(path)
    x["F"] = (x.fb + x.fa) / 2
    x["mid"] = (x.bid + x.ask) / 2
    x["k"] = np.log(x.K / x.F)
    x["t"] = x.days / 365.0
    return x, pd.read_csv(root / "tx.csv")
