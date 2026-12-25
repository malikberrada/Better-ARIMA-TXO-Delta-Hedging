# TXO option pricing

[Reproduction guide](../../README.md) · [Guide en français](../../README.fr.md) · [Equations and data filters](../../docs/methodes.md) · [Independent audit](../../audit_pricing.py)

**How much of tomorrow's option premium can we predict before seeing the futures move?** On 17,821 liquid pairs, the forecast reduces RMSE by 0.636% relative to a fixed-IV forecast. Its interval includes zero and carrying forward the latest option midpoint works about as well. Once the next futures price is observed, the conditional repricer reduces RMSE by 11.452% relative to Black-76 with unchanged IV.

![Forecast and conditional repricing performance by regime](../../docs/pricing-gains.svg)

## Reading the prices

| Output | Interpretation | Inputs |
|---|---|---|
| `price` or `p0ssvi` | Fitted current option value | Current TX futures price, strike, remaining maturity and the date's calibrated SSVI parameters |
| `pre_opt` | Forecast of the next closing midpoint | Current option book and conditional distribution of futures moves. The historical protocol uses the actual calendar gap |
| `cond_opt` | Repricing conditional on a futures move | Current book, next futures price and common return factor. For a scenario, supply a hypothetical move |

The current fitted price uses quotes from the calibration date. Its fit is in-sample. The forecast integrates 108 scenarios under the physical return model. Repricing uses the realized futures move in the experiment. Both target the next observed option midpoint. The next option bid and ask enter evaluation and the liquid exit filter. The option forecast is distinct from a risk-neutral value at the current close.

## Benchmarks and errors

All prices and errors below are in index points per option. Each reported gain is 100 × (1 − RMSE of the projected model / RMSE of the benchmark) on identical pairs. A positive number favors the model.

| Period | Task | Benchmark | Benchmark RMSE | Model RMSE | Gain | 95% interval for gain |
|---|---|---|---:|---:|---:|---:|
| Jan 2024 – Nov 2026 | Forecast | Fixed IV | 183.002 | 181.839 | +0.636% | [−0.075, +1.299]% |
| Jan 2024 – Nov 2026 | Forecast | Last midpoint | 181.809 | 181.839 | −0.016% | [−0.213, +0.213]% |
| Jan 2024 – Nov 2026 | Conditional | Fixed IV | 40.328 | 35.710 | +11.452% | [+4.349, +18.229]% |
| Dec 1–22, 2026 | Forecast | Fixed IV | 413.769 | 408.844 | +1.190% | [−0.372, +4.175]% |
| Dec 1–22, 2026 | Forecast | Last midpoint | 410.876 | 408.844 | +0.495% | [−0.126, +1.243]% |
| Dec 1–22, 2026 | Conditional | Fixed IV | 50.887 | 36.206 | +28.851% | [−3.279, +43.159]% |

The primary panel covers 25,421 matched pairs over 689 dates. The liquid sample spans 686 dates. In December, 624 of 1,004 pairs qualify as liquid over 15 dates. December is a small descriptive check. The date-block intervals here follow the legacy pricing protocol. The independent adaptive hedge study suppresses inference on this short panel.

- **Forecast benchmark.** The contract's current IV stays fixed as the futures price varies across the same return distribution. `mid` carries the option midpoint forward unchanged.
- **Conditional benchmark.** Black-76 uses the next futures mark, residual time and today's contract IV. The conditional MAE drops from 22.993 to 20.963 points. The share within the next bid–ask spread rises from 27.10% to 28.65%.
- **Sensitivity.** The recent conditional gain falls to 3.130% when all observed exits are included. Against the specification refitted without the hybrid and ARIMA forecast features, the liquid conditional gain is 2.950% with interval [0.096, 5.491]%. This removes several features together and cannot isolate ARIMA.
- **Regimes.** The conditional gain reaches 14.598% in stress and 5.304% in normal conditions. The corresponding intervals are [4.510, 22.268]% and [−1.666, 14.008]%. These separate intervals do not test the difference between regimes.

## Reproduction

Start at the repository root with 64-bit CPython 3.12. On Windows with CUDA, run the following.

```powershell
py -3.12 .\reproduce.py --pricing-only --device cuda --workers 12 --out runs\prices
```

On Linux x86-64 with C++17, use the CPU command.

```bash
python3.12 reproduce.py --pricing-only --device cpu --workers 4 --out runs/prices
```

The runner builds and installs the wheel, generates both experiments, checks the exported files, audits the price errors and runs the tests. The full reproduction also includes both pricing periods. A new output directory is required for each run.

| Period | Generated subdirectory | Full results | Diagnostics |
|---|---|---|---|
| Jan 2024 – Nov 2026 | `pricing/` | [180 metric rows](recent/metrics.csv) · [208 comparisons](recent/comparisons.csv) | [Configuration and checks](recent/diagnostics.json) |
| Dec 1–22, 2026 | `pricing_december/` | [150 metric rows](december/metrics.csv) · [156 comparisons](december/comparisons.csv) | [Configuration and checks](december/diagnostics.json) |

The pricing library also exports the original 1.0.1 hedge results for compatibility. The reference tables here retain the price tasks only. They come from a locked Linux CPU run. The original CUDA console records for [the main sample](../pricing.json) and [December](december/console.json) are checked separately to the three decimals displayed. The CPU and CUDA records have different precision.

## One contract and one scenario

After reproducing to `runs/prices`, the following commands use the November 30, 2026 close. The 41,100 put has 16 calendar days remaining. Its same-expiry TX future is 41,284 and its observed option midpoint is 1,430 points.

```powershell
.\.venv\Scripts\better-arima.exe price --run runs\prices\pricing --date 20261130 --forward 41284 --strike 41100 --days 16 --type put --device cpu
.\.venv\Scripts\better-arima.exe forecast --run runs\prices\pricing --date 20261130 --gap 1 --shock=-0.01 --device cpu --out runs\prices\scenario.csv
```

The first command gives a fitted value of **1,449.203**, implied volatility of **44.778%** and a surface delta of **−0.40667**. It also returns gamma, Black vega per unit volatility, annualized theta and rate sensitivity with the future held fixed. The pricing delta differs from the separate adaptive hedge.

The second command uses the full eligible opening book. For the same put, the forecast is **1,428.669** points and the conditional price is **1,607.766** for a hypothetical −0.01 log move. Changing the scenario leaves the forecast unchanged. Grid projection can change when pricing a smaller book. A scenario value is a model output, distinct from an observed closing mark.

The Python API uses the same compiled implementation.

```python
from better_arima import price_on_date

quote = price_on_date(
    "runs/prices/pricing", 20261130, forward=41284, strike=41100,
    days=16, kind="put", device="cpu"
)
print(quote["price"], quote["iv"], quote["delta"])
```

## Protocol and audit

The initial filter uses 2018–2021. The [validation grid](validation.csv) uses 17,679 liquid pairs from 2022–2023, selecting α = 0.75 and β = 0.50. The published tests use a shared normalized-strike grid selected during development. Their results are exploratory. The data do not support a prospective claim or an advantage for the simple ARIMA baseline.

The matched-pair bootstrap uses 3,000 common circular date-block draws with seed 20261223, block length 10 in the main period and 3 in December. Dates are sampled from all matched exits, even when a subgroup has no liquid pair that day. All contracts on a selected date stay together. Percentile intervals are pointwise, without multiple-testing adjustment or model refitting.

The audit verifies the hashes, matching, liquidity, time gaps, fixed-IV prices and regime flags. It recomputes errors, daily losses and bootstrap intervals independently of the pricing package. It checks the engine's reported SSVI bounds, the auxiliary martingale error and maximum normalized constraint residual after quadratic projection. A residual below 1e−8 applies to the grid. These checks do not establish dynamic no-arbitrage across forecast dates.

To audit an existing output separately, choose a fresh audit filename.

```powershell
.\.venv\Scripts\python.exe -I audit_pricing.py --run runs\prices\pricing --panel recent --out runs\prices\recent_check.json
.\.venv\Scripts\python.exe -I audit_pricing.py --run runs\prices\pricing_december --panel december --out runs\prices\december_check.json
```
