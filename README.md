# RMT Correlation Denoising

Random Matrix Theory denoising of equity correlation matrices, following
Laloux, Cizeau, Bouchaud & Potters (1999): eigenvalues of the sample
correlation matrix that fall inside the Marchenko–Pastur noise band carry no
information and are flattened, dramatically improving the conditioning of the
covariance estimate used for portfolio optimization.

## Pipeline

1. **Data** (`rmt/data.py`) — current S&P 500 constituents (Wikipedia), 10
   years of daily adjusted closes via yfinance, filtered to tickers with
   ≥99% coverage. Panel: **466 equities × 2,511 trading days**
   (2016-07-14 → 2026-07-10), cached in `data/prices.parquet`.
2. **Denoising** (`rmt/denoise.py`) — Marchenko–Pastur edges/density and
   eigenvalue clipping on the correlation matrix. The noise scale is
   corrected for the variance absorbed by the market mode
   (σ² = 1 − λ₁/N); eigenvalues below λ₊ are replaced by their mean so the
   trace (total variance) is preserved, and sample variances are reapplied.
3. **Backtest** (`rmt/backtest.py`) — walk-forward unconstrained
   minimum-variance portfolios over the last 1,200 trading days: 504-day
   trailing estimation window, 21-day rebalance, comparing raw sample
   covariance (pseudo-inverse), RMT-clipped covariance, and equal weight.

## Results (run of 2026-07-13)

Full-sample spectrum (q = N/T = 0.186, λ₊ = 1.34 after market-mode correction):

- **432 of 466 (92.7%) of correlation eigenvalues are indistinguishable from
  noise**; 34 signal factors survive, led by the market mode (λ₁ ≈ 162).
- Condition number falls from 5.6×10⁴ to 1.4×10³ — a **97.5% conditioning
  improvement** (99.8% on average in the 504-day estimation windows, where
  N ≈ T makes the sample matrix nearly singular; ~19 factors kept per window).

Out-of-sample minimum-variance backtest (1,200 days, 58 rebalances):

| portfolio            | ann. return | ann. vol | Sharpe | max DD |
|----------------------|------------:|---------:|-------:|-------:|
| min-var, sample cov  |        0.1% |    34.7% |   0.00 | −52.8% |
| min-var, RMT-clipped |        8.6% |    11.1% |   0.78 | −26.2% |
| equal weight         |        8.5% |    16.5% |   0.51 | −23.3% |

Clipping cuts realized volatility **68% vs. the sample-covariance portfolio**
(and 33% vs. equal weight) and lifts the Sharpe ratio from ~0.0 to 0.78 —
the sample estimator is near-singular in this N ≈ T regime, so its
"minimum-variance" weights are dominated by noise.

Outputs: `reports/mp_spectrum.png`, `reports/backtest_nav.png`,
`reports/performance.csv`.

## Caveats

- Universe is today's constituents, so the backtest carries survivorship
  bias; it inflates returns for *all three* portfolios but does not affect
  the sample-vs-clipped comparison, which is the object of study.
- No transaction costs; unconstrained (long/short) min-variance weights.

## Run

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python run_analysis.py   # first run downloads ~10y of prices
```
