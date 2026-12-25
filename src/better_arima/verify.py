"""Numerical self-check for distributed binaries and optional GPU."""

from time import perf_counter

import numpy as np

from .backend import Engine
from .data import DATA, load
from .dynamics import parameters
from .progress import Progress
from .projection import project_calls
from .surface import price


def verify(device="auto", ordinal=0, workers=0, quiet=False):
    pr = Progress(quiet=quiet)
    pr.show("1/3 Data digests")
    load()
    load(DATA / "december")
    load(DATA / "historical")
    pr.show("1/3 Data digests", 1)
    pr.show("2/3 Initialize engines")
    with Engine("cpu", workers) as cpu, Engine(device, workers, ordinal) as eng:
        pr.show("2/3 Initialize engines", 1, msg=eng.device + " " + eng.reason)
        rng = np.random.default_rng(355)
        n = 12000
        f = rng.uniform(92, 108, n)
        mat = np.column_stack(
            [
                f,
                np.full(n, 100.0),
                rng.uniform(0.12, 0.68, n),
                np.where(f > 100, -1, 1),
                np.full(n, 0.01),
            ]
        )
        vol = np.column_stack([mat, rng.uniform(0.15, 0.36, n)])
        prices = cpu.evaluate(1, vol)
        y = np.column_stack([mat, prices[:, 1]])
        surf = np.column_stack([mat, np.tile([0.04, 0.05, 0.06, -0.58, 0.72], (n, 1))])
        prm = np.array(list(parameters(rng.normal(0, 0.01, 366))))[:200]
        r = rng.normal(0, 0.01, 360)
        b = np.tile([1.0, 1.0 / 31, 0.04, 0.05, 0.06, -0.58, 0.72], (1, 31, 1))
        b[0, :, 0] = np.linspace(0.94, 1.06, 31)
        proj = np.column_stack([y, np.zeros(n)])
        trials = [
            (0, y, None),
            (1, vol, None),
            (2, surf, None),
            (3, proj, b),
            (4, prm, r),
            (5, prm[:1], r),
        ]
        err = {}
        for op, x, t in pr.track(trials, "3/3 Native parity"):
            ref = cpu.evaluate(op, x, t)
            actual = eng.evaluate(op, x, t)
            np.testing.assert_allclose(
                actual, ref, atol=2e-7 if op == 2 else 1e-8, rtol=2e-7
            )
            if op == 0:
                np.testing.assert_allclose(actual[:, 0], vol[:, 5], atol=1e-9)
            err[op] = float(np.max(np.abs(ref - actual)))
        np.testing.assert_allclose(
            price(100, 100, 1, 1, [0.04, 0.04, 0.04, 0.0, 0.1], 0.0)["price"],
            7.965567455405804,
            atol=1e-11,
        )
        _c, _, a = project_calls(
            [1, 1, 1, 2, 2, 2], [0.9, 1.0, 1.1] * 2, [0.2, 0.19, 0.01, 0.1, 0.02, -0.01]
        )
        if a > 1e-8:
            raise ArithmeticError("Constraints")
        return {
            "status": "PASS",
            "backend": eng.device,
            "gpu_arch": eng.gpu.arch if eng.gpu else None,
            "fallback": eng.reason,
            "max_abs_error": err,
        }


def benchmark(device="auto", n=100000, workers=0, ordinal=0):
    """End-to-end batch timing after warmup. Includes device transfers."""
    pr = Progress()
    mat = np.tile([105.0, 100.0, 0.25, 1.0, 0.01, 8.0, 0.0], (n, 1))
    mat[:, 1] = np.linspace(82.0, 125.0, n)
    tab = np.tile([1.0, 1 / 108, 0.04, 0.041, 0.042, -0.45, 0.78], (1, 108, 1))
    tab[0, :, 0] = np.linspace(0.91, 1.10, 108)
    with Engine(device, workers, ordinal) as en:
        en.evaluate(3, mat[:100], tab)
        times = []
        for _ in pr.track(range(5), "Integration 108 nodes"):
            t = perf_counter()
            en.evaluate(3, mat, tab)
            times.append(perf_counter() - t)
        return {
            "engine": en.device,
            "n": n,
            "median_seconds": float(np.median(times)),
            "prices_per_second": int(n / np.median(times)),
            "nodes": 108,
        }
