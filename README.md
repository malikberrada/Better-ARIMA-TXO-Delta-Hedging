# Better-ARIMA · TXO Delta Hedging

[Guide en français](README.fr.md) · [Research design](docs/protocole-avant-test.md) · [Hedge specification](docs/delta-110.md) · [Reference results](reference/README.md)

Can forecasting the implied volatility surface improve a one-session hedge? This repository tests an adaptive hedge for TAIFEX index options (TXO) using same-expiry futures (TX). It includes the filtered market data, a Python package with native C++17 and CUDA kernels, and an independent audit of the exported losses.

On **58,869 liquid pairs from 2008–2017**, the adaptive hedge reduced root mean squared error by **8.26% against Black-76** and **5.51% against an adapted Hull–White hedge**. Both comparisons met the historical decision rule. The newer development sample missed the joint threshold. These are retrospective errors in index points, with fractional positions before trading costs.

![Hedge RMSE reduction with 95% intervals and one-sided Holm-adjusted p-values](docs/hedge-gains.svg)

## Reproduce from a clean checkout

Use **64-bit CPython 3.12** on Windows x64 or Linux x86-64. Start in the repository root. The first build uses PyPI. All 904,284 filtered quotes are included.

**Windows PowerShell with an NVIDIA GPU**

```powershell
py -3.12 .\reproduce.py --device cuda --workers 12 --out runs\replica --replay
```

**Linux with a C++17 compiler**

```bash
python3.12 reproduce.py --device cpu --workers 4 --out runs/replica --replay
```

On Windows without a GPU, use `--device cpu`. The Windows build uses Zig from pip. CUDA uses the driver and the pinned NVRTC package. No CMake, Visual Studio or nvcc installation is required. Explicit CUDA mode checks six operations against CPU and fails if CUDA is unavailable.

The command creates or reuses the project-local `.venv`, installs hash-checked dependencies, builds a wheel in `dist/`, runs both experiments and checks the results. Use a dedicated checkout. Omit `--out` for a new timestamped directory. Omit `--replay` to skip the six additional truncated-history checks and the legacy hedge comparison.

Look for **REPRODUCTION PASS** and `runs/replica/validation.json`. A mismatch returns a nonzero exit code. The validation report tracks the current phase. During the hedge study, follow progress and estimated times from a second terminal.

```powershell
.\.venv\Scripts\better-arima.exe status runs\replica\study --watch
```

## What the experiments measure

| Experiment | Information available | Main result |
|---|---|---|
| Adaptive hedge · `hedge-study` | At the opening close | 2008–2017 RMSE of 9.035 points, versus 9.848 for Black-76 and 9.562 for adapted Hull–White |
| Price forecast · `run` | Before the next futures move | 2024–Nov 2026 RMSE reduction of 0.636% versus fixed IV, 95% interval [−0.075, 1.299]% |
| Conditional repricing · `run` | After observing the next futures price | 11.452% reduction versus fixed IV, 95% interval [4.349, 18.229]% |
| Legacy hedge · `run` | Original 1.0.1 protocol | 1.124% reduction versus Black-76, 95% interval [−2.246, 3.612]% |

The hedge combines rolling ARIMAX forecasts of constrained SSVI factors with a two-speed volatility filter, regime probabilities, a jump mixture and empirical hedge corrections. The surface constraints address static arbitrage. The historical experiment tests the **complete hedge**. Removing its quadrature component changes the historical RMSE gain by only 0.269% relative to that ablation, with a 95% interval of [−0.080, 0.569]%. This leaves the individual contribution of ARIMA unresolved.

The design used later data before transfer to 2008–2017. The [internal protocol](docs/protocole-avant-test.md) records the choices. File hashes identify the frozen version and supply no independent timestamp. Exit liquidity is evaluated after the hedge is placed. Missing exits are excluded. See [all observed pairs and ablations](reference/historical/comparisons.csv) for sensitivity checks. No live profit or prospective advantage is established.

## Find the evidence

| Location | Contents |
|---|---|
| [src/better_arima](src/better_arima) | Model, engine, CLI and [data manifests](src/better_arima/data) |
| [reproduce.py](reproduce.py) · [build_install.py](build_install.py) | End-to-end replication and standalone wheel build |
| [audit_hedge.py](audit_hedge.py) · [replay_hedge.py](replay_hedge.py) | Independent loss calculations and checks with future observations removed |
| [reference](reference) · [tests](tests) | Corrected Windows CUDA benchmarks, audit outputs and automated tests |
| [Pricing methods](docs/methodes.md) · [Hedging methods](docs/delta-110.md) | Equations, assumptions, sensitivity analysis and literature in French |

To build and install just the wheel, run `py -3.12 build_install.py --locked --verify-gpu` on Windows or `python3.12 build_install.py --locked` on Linux. The installed command is `better-arima`. Use `--help` to inspect subcommands.

## Attribution

Cite [Abdelmalik Berrada, Better-ARIMA-TXO-Delta-Hedging, version 1.1.0](CITATION.cff) and the commit used. The modified TAIFEX data carry [Taiwan's Open Government Data License 1.0 and attribution notice](DATA_NOTICE.md). The code has no separate redistribution license in this version.
