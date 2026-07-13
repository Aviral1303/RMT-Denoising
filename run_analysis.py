"""End-to-end RMT correlation denoising study.

1. Download ~500 S&P 500 equities, 10 years of daily prices.
2. Full-sample Marchenko-Pastur analysis: what fraction of correlation
   eigenvalues is indistinguishable from noise, and how much does clipping
   improve covariance conditioning.
3. Walk-forward minimum-variance backtest (last 1,200 trading days):
   sample covariance vs. RMT-clipped covariance vs. equal weight.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from rmt.backtest import performance, run_backtest
from rmt.data import clean_returns, download_prices, get_sp500_tickers
from rmt.denoise import clip_covariance, condition_number, mp_edges, mp_pdf

START, END = "2016-07-13", "2026-07-13"
DATA = Path("data/prices.parquet")
REPORTS = Path("reports")


def main() -> None:
    REPORTS.mkdir(exist_ok=True)

    tickers = get_sp500_tickers()
    print(f"Universe: {len(tickers)} current S&P 500 constituents")
    prices = download_prices(tickers, START, END, cache=DATA)
    rets = clean_returns(prices)
    T, N = rets.shape
    print(f"Clean panel: {N} equities x {T} trading days "
          f"({rets.index[0].date()} .. {rets.index[-1].date()})")

    # ---- Full-sample Marchenko-Pastur analysis -------------------------
    res = clip_covariance(rets.to_numpy())
    n_noise = N - res.n_signal
    cov_s = np.cov(rets.to_numpy(), rowvar=False)
    k_s, k_c = condition_number(cov_s), condition_number(res.cov)
    print("\n=== Full-sample RMT analysis ===")
    print(f"q = N/T = {res.q:.3f}, MP upper edge lambda+ = {res.lambda_max:.3f}")
    print(f"Noise eigenvalues: {n_noise}/{N} = {100 * n_noise / N:.1f}%")
    print(f"Signal factors kept: {res.n_signal} "
          f"(top eigenvalue {res.eigenvalues[0]:.1f} = market mode)")
    print(f"Condition number: sample {k_s:.3e} -> clipped {k_c:.3e} "
          f"({100 * (1 - k_c / k_s):.1f}% improvement)")

    plot_spectrum(res, REPORTS / "mp_spectrum.png")

    # ---- Walk-forward minimum-variance backtest ------------------------
    bt = run_backtest(rets, oos_days=1200, est_window=504, rebalance_every=21)
    print(f"\n=== Min-variance backtest: {len(bt['returns'])} OOS days, "
          f"{len(bt['cond_sample'])} rebalances ===")
    print(f"Avg signal factors per window: {bt['n_signal'].mean():.1f}")
    print(f"Avg conditioning improvement per window: "
          f"{100 * (1 - bt['cond_clipped'] / bt['cond_sample']).mean():.1f}%")

    stats = {name: performance(r) for name, r in bt["returns"].items()}
    table = pd.DataFrame(stats).T
    table.index.name = "portfolio"
    print("\n" + table.round(4).to_string())
    vol_red = 1 - stats["clipped"]["ann_vol"] / stats["sample"]["ann_vol"]
    print(f"\nVolatility reduction (clipped vs sample): {100 * vol_red:.1f}%")
    print(f"Sharpe: {stats['sample']['sharpe']:.2f} -> "
          f"{stats['clipped']['sharpe']:.2f}")

    table.to_csv(REPORTS / "performance.csv")
    plot_nav(bt["returns"], REPORTS / "backtest_nav.png")
    print(f"\nSaved: {REPORTS}/mp_spectrum.png, {REPORTS}/backtest_nav.png, "
          f"{REPORTS}/performance.csv")


def plot_spectrum(res, path: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
    lo, hi = mp_edges(res.q)
    bulk = res.eigenvalues[res.eigenvalues < 1.5 * hi]
    ax1.hist(bulk, bins=80, density=True, alpha=0.6, label="empirical (bulk)")
    x = np.linspace(1e-4, 1.5 * hi, 400)
    ax1.plot(x, mp_pdf(x, res.q), "r-", lw=2, label="Marchenko-Pastur")
    ax1.axvline(res.lambda_max, color="k", ls="--", lw=1,
                label=f"$\\lambda_+$ = {res.lambda_max:.2f}")
    ax1.set(xlabel="eigenvalue", ylabel="density",
            title="Correlation spectrum vs. MP noise band")
    ax1.legend()
    ax2.semilogy(np.arange(1, len(res.eigenvalues) + 1), res.eigenvalues, ".")
    ax2.axhline(res.lambda_max, color="k", ls="--", lw=1)
    ax2.set(xlabel="rank", ylabel="eigenvalue",
            title=f"Full spectrum ({res.n_signal} signal factors above edge)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_nav(rets: pd.DataFrame, path: Path) -> None:
    nav = (1 + rets).cumprod()
    fig, ax = plt.subplots(figsize=(10, 5))
    labels = {"sample": "min-var, sample cov",
              "clipped": "min-var, RMT-clipped cov",
              "equal": "equal weight"}
    for col in nav:
        ax.plot(nav.index, nav[col], label=labels[col], lw=1.2)
    ax.set(ylabel="growth of $1", title="Out-of-sample minimum-variance portfolios")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
