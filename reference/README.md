# Corrected reference results

## Pricing

The [pricing tables and audit](pricing/README.md) cover next-session forecasts and conditional repricing for 2024–November 2026 and December 2026. The full run and the pricing-only run both check all 694 pricing rows. These tables are separate from the adaptive hedge study.

## Delta hedging

The following files preserve the reported Windows x64 CUDA results for Better-ARIMA 1.1.0. The experiment runs from the packaged TXO and TX extracts. It never reads a reference loss as an input to model fitting.

| Evaluation period | Liquid pairs | Opening dates with liquid pairs | Black-76 RMSE | Adapted Hull–White RMSE | Adaptive RMSE |
|---|---:|---:|---:|---:|---:|
| [Jan 2008–Dec 2017](historical/metrics.csv) | 58,869 | 2,429 | 9.84845 | 9.56196 | 9.03544 |
| [Jan 2024–Nov 2026](recent/metrics.csv) | 17,821 | 686 | 65.30211 | 64.67520 | 60.86710 |
| [1–22 Dec 2026](december/metrics.csv) | 624 | 15 | 101.88631 | 101.02730 | 87.13178 |

RMSE is in index points per option. The primary statistic is 100 × (1 − adaptive RMSE / benchmark RMSE). The historical sample has 59,956 eligible entries, 59,806 observed exits and 58,869 liquid exits. Data for fitting and initialization precede each evaluation.

## Decision rule

Both comparisons must have a positive lower endpoint of the paired 95% block-bootstrap interval and a one-sided Holm-adjusted HAC p-value below 0.05. The seed is 20261223. There are 19,999 resamples of circular blocks of 10 opening dates. The HAC statistic uses daily differences in summed squared errors and nine lags. It answers a different statistical question from percentile intervals on a nonlinear RMSE ratio. The two inferences can disagree.

| Period | Benchmark | Gain | 95% interval | Adjusted p | Interpretation |
|---|---|---:|---:|---:|---|
| [Historical](historical/comparisons.csv) | Black-76 | 8.255% | [3.443, 12.040]% | 0.008402 | Pass |
| Historical | Adapted Hull–White | 5.506% | [2.698, 7.759]% | 0.003958 | Pass |
| [Recent](recent/comparisons.csv) | Black-76 | 6.792% | [0.576, 12.133]% | 0.055278 | Misses threshold |
| Recent | Adapted Hull–White | 5.888% | [1.860, 9.404]% | 0.035046 | Exploratory |
| [December](december/comparisons.csv) | Black-76 | 14.481% | — | — | Descriptive |
| December | Adapted Hull–White | 13.754% | — | — | Descriptive |

The historical study is retrospective. The later sample informed model development. December has too few dates for formal inference. Keep all periods separate.

## How replication is checked

- [provenance.json](provenance.json) records the original runtime, parity results and input digests. The two source archive hashes identify the private originals. Neither original is needed for reproduction.
- [expected.json](expected.json) contains the study summary without device, fallback message and wall time. Replication separately checks that the requested device ran without fallback.
- [audit.json](audit.json) holds independently recomputed statistics. A successful audit means the calculations agree, even when the statistical test fails.
- The six hedge CSVs preserve all 610 metric and comparison rows. The verifier checks labels, missing fields, row order and counts. Numeric values are compared using Python's math.isclose with absolute and relative tolerances of 1e-7. Input hashes, integer fields and decisions must match exactly.
- [pricing.json](pricing.json) records the original 1.0.1 shared-grid console results to their three displayed decimal places. The code version is 1.1.0. Its legacy protocol uses 3,000 draws. This is a separate check.
- The corrected leave-one-out calculation drops exclusions with no remaining support. The independent audit recomputes 4,890 historical, 1,384 recent and 30 December entries. Removing the sole year of December would empty the sample. The December report contains 15 dates for each benchmark and no yearly row.

## Generated files

Within the chosen run directory, consult `validation.json`, `study/summary.json`, `audit.json` and the summaries under `pricing/` and `pricing_december/`. In each study subdirectory, inspect `predictions.csv.gz`, `daily_sse.csv`, `signals.csv`, `availability.csv`, `leave_out.csv` and `SHA256SUMS`. These local files include timing and platform-dependent outputs. Git tracks only the compact references. The optional replay generates `replay/truncation.csv` and `replay/legacy.csv`.

To check the figure, run `python scripts/render_results.py --check` from the project root. Omit the flag to regenerate it.
