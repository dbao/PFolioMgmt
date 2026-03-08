import argparse
import os
import pathlib
import sys
from typing import Dict, Tuple

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
_MPL_CACHE = ROOT / ".cache" / "matplotlib"
_MPL_CACHE.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(_MPL_CACHE))

import matplotlib.pyplot as plt

from example.example_data_utils import load_price_history_from_pickles


def _with_prefix_name(prefix: str, base_name: str) -> str:
    prefix = str(prefix).strip()
    return f"{prefix}-{base_name}" if prefix else base_name


def _load_core_outputs(output_dir: pathlib.Path, prefix: str) -> Tuple[pd.DataFrame, pd.DataFrame]:
    pf_daily_path = output_dir / _with_prefix_name(prefix, "portfolio-daily.csv")
    pf_total_path = output_dir / _with_prefix_name(prefix, "portfolio-total-daily.csv")
    if not pf_daily_path.exists():
        raise FileNotFoundError(f"Missing portfolio daily output: {pf_daily_path}")
    if not pf_total_path.exists():
        raise FileNotFoundError(f"Missing portfolio total output: {pf_total_path}")
    pf_daily = pd.read_csv(pf_daily_path)
    pf_total = pd.read_csv(pf_total_path)
    pf_daily["DATE"] = pd.to_datetime(pf_daily["DATE"])
    pf_total["DATE"] = pd.to_datetime(pf_total["DATE"])
    return pf_daily, pf_total


def _cum_return(v: pd.Series) -> pd.Series:
    s = pd.to_numeric(v, errors="coerce").dropna()
    if s.empty:
        return s
    return s / float(s.iloc[0]) - 1.0


def _drawdown(v: pd.Series) -> pd.Series:
    s = pd.to_numeric(v, errors="coerce").dropna()
    if s.empty:
        return s
    wealth = s / float(s.iloc[0])
    peak = wealth.cummax()
    return wealth / peak - 1.0


def _stock_strategy_vs_bh(
    pf_daily: pd.DataFrame, ticker: str
) -> Tuple[pd.Series, pd.Series]:
    d = (
        pf_daily[pf_daily["EQUITY"].astype(str).str.upper() == ticker.upper()]
        .copy(deep=True)
        .sort_values("DATE")
    )
    d["MARKET_VALUE"] = pd.to_numeric(d["MARKET_VALUE"], errors="coerce")
    d["CLOSE"] = pd.to_numeric(d["CLOSE"], errors="coerce")
    d["QUANTITY"] = pd.to_numeric(d["QUANTITY"], errors="coerce")
    d = d.dropna(subset=["DATE", "MARKET_VALUE", "CLOSE", "QUANTITY"])
    if d.empty:
        return pd.Series(dtype=float), pd.Series(dtype=float)
    strategy = pd.Series(d["MARKET_VALUE"].values, index=d["DATE"], name=f"{ticker}_strategy")
    first_qty = float(d["QUANTITY"].iloc[0])
    bh = pd.Series(first_qty * d["CLOSE"].values, index=d["DATE"], name=f"{ticker}_buyhold")
    return strategy, bh


def _portfolio_buyhold_baseline(
    pf_daily: pd.DataFrame,
    pf_total: pd.DataFrame,
    input_dir: pathlib.Path,
    prefix: str,
) -> pd.Series:
    pf_total = pf_total.sort_values("DATE").copy(deep=True)
    dates = pd.to_datetime(pf_total["DATE"])
    first_date = dates.iloc[0]
    first_rows = pf_daily[pd.to_datetime(pf_daily["DATE"]) == first_date].copy(deep=True)
    if first_rows.empty:
        return pd.Series(dtype=float)
    first_rows["QUANTITY"] = pd.to_numeric(first_rows["QUANTITY"], errors="coerce")
    first_rows = first_rows.dropna(subset=["QUANTITY"])
    init_qty = (
        first_rows.groupby(first_rows["EQUITY"].astype(str).str.upper())["QUANTITY"]
        .sum()
        .to_dict()
    )
    tickers = sorted(init_qty.keys())
    if not tickers:
        return pd.Series(dtype=float)
    prices = load_price_history_from_pickles(tickers=tickers, input_dir=input_dir, prefix=prefix)
    prices = prices.reindex(pd.DatetimeIndex(dates), method="ffill")
    prices = prices.dropna(how="any")
    if prices.empty:
        return pd.Series(dtype=float)
    pos_value = pd.Series(0.0, index=prices.index)
    for t in tickers:
        pos_value = pos_value + float(init_qty[t]) * pd.to_numeric(prices[t], errors="coerce")
    init_cash = float(pd.to_numeric(pf_total["CASH_BALANCE"], errors="coerce").iloc[0])
    return pos_value + init_cash


def _plot_portfolio_compare(
    out_dir: pathlib.Path, prefix: str, strategy_pf: pd.Series, bh_pf: pd.Series
) -> None:
    plt.style.use("seaborn-v0_8-darkgrid")
    plt.rcParams["figure.figsize"] = (10, 6)
    plt.rcParams["axes.titlesize"] = 14
    plt.rcParams["axes.labelsize"] = 12
    plt.rcParams["lines.linewidth"] = 2

    # cumulative returns
    fig, ax = plt.subplots()
    ax.plot(_cum_return(strategy_pf), label="Portfolio Strategy")
    if not bh_pf.empty:
        common = strategy_pf.index.intersection(bh_pf.index)
        ax.plot(_cum_return(bh_pf.loc[common]), label="Portfolio Buy&Hold")
    ax.axhline(0.0, color="black", linewidth=1.2)
    ax.set_title("Portfolio Cumulative Returns: Strategy vs Buy&Hold")
    ax.set_xlabel("Date")
    ax.set_ylabel("Cumulative Return")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / _with_prefix_name(prefix, "portfolio-cum-returns.png"), dpi=180)
    plt.close(fig)

    # drawdown
    fig, ax = plt.subplots()
    ax.plot(_drawdown(strategy_pf), label="Portfolio Strategy")
    if not bh_pf.empty:
        common = strategy_pf.index.intersection(bh_pf.index)
        ax.plot(_drawdown(bh_pf.loc[common]), label="Portfolio Buy&Hold")
    ax.axhline(0.0, color="black", linewidth=1.2)
    ax.set_title("Portfolio Drawdown: Strategy vs Buy&Hold")
    ax.set_xlabel("Date")
    ax.set_ylabel("Drawdown")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / _with_prefix_name(prefix, "portfolio-drawdown.png"), dpi=180)
    plt.close(fig)


def _plot_stock_grid(
    out_dir: pathlib.Path, prefix: str, stock_series: Dict[str, Tuple[pd.Series, pd.Series]]
) -> None:
    tickers = sorted(stock_series.keys())
    if not tickers:
        return
    n = len(tickers)
    ncols = 2
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows=nrows, ncols=ncols, figsize=(12, 4.2 * nrows), squeeze=False)
    for i, t in enumerate(tickers):
        ax = axes[i // ncols][i % ncols]
        strategy, bh = stock_series[t]
        ax.plot(_cum_return(strategy), label=f"{t} Strategy")
        ax.plot(_cum_return(bh), label=f"{t} Buy&Hold")
        ax.axhline(0.0, color="black", linewidth=1.0)
        ax.set_title(t)
        ax.set_xlabel("Date")
        ax.set_ylabel("Cumulative Return")
        ax.legend(fontsize=8)
    # hide unused subplots
    for j in range(n, nrows * ncols):
        axes[j // ncols][j % ncols].axis("off")
    fig.suptitle("Individual Stock Performance: Strategy vs Buy&Hold", y=1.01, fontsize=14)
    fig.tight_layout()
    fig.savefig(out_dir / _with_prefix_name(prefix, "stocks-cum-returns-grid.png"), dpi=180)
    plt.close(fig)


def main(prefix: str, output_dir: str, input_dir: str, chart_dir: str) -> None:
    out_dir = (ROOT / output_dir).resolve() if not pathlib.Path(output_dir).is_absolute() else pathlib.Path(output_dir)
    in_dir = (ROOT / input_dir).resolve() if not pathlib.Path(input_dir).is_absolute() else pathlib.Path(input_dir)
    charts_dir = pathlib.Path(chart_dir)
    if not charts_dir.is_absolute():
        charts_dir = out_dir / charts_dir
    charts_dir.mkdir(parents=True, exist_ok=True)

    pf_daily, pf_total = _load_core_outputs(output_dir=out_dir, prefix=prefix)
    pf_total = pf_total.sort_values("DATE")
    strategy_pf = pd.Series(
        pd.to_numeric(pf_total["TOTAL_VALUE"], errors="coerce").values,
        index=pd.to_datetime(pf_total["DATE"]),
        name="portfolio_strategy",
    ).dropna()
    bh_pf = _portfolio_buyhold_baseline(
        pf_daily=pf_daily, pf_total=pf_total, input_dir=in_dir, prefix=prefix
    )

    stock_series: Dict[str, Tuple[pd.Series, pd.Series]] = {}
    for t in sorted(pf_daily["EQUITY"].astype(str).str.upper().unique().tolist()):
        s, b = _stock_strategy_vs_bh(pf_daily, t)
        if s.empty or b.empty:
            continue
        stock_series[t] = (s, b)

    _plot_portfolio_compare(charts_dir, prefix, strategy_pf, bh_pf)
    _plot_stock_grid(charts_dir, prefix, stock_series)

    print(f"Saved charts to: {charts_dir}")
    print(f" - {_with_prefix_name(prefix, 'portfolio-cum-returns.png')}")
    print(f" - {_with_prefix_name(prefix, 'portfolio-drawdown.png')}")
    print(f" - {_with_prefix_name(prefix, 'stocks-cum-returns-grid.png')}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=(
            "Visualize individual stock and portfolio Strategy vs Buy&Hold "
            "performance using generated daily output files."
        )
    )
    parser.add_argument("--prefix", default="", help="Portfolio prefix, e.g. pf1")
    parser.add_argument(
        "--output-dir",
        default="data/output_data",
        help="Directory containing <prefix>-portfolio-daily.csv and <prefix>-portfolio-total-daily.csv",
    )
    parser.add_argument(
        "--input-dir",
        default="data/input_data",
        help="Directory containing equity-data-<ticker>.pkl files for Buy&Hold baseline prices.",
    )
    parser.add_argument(
        "--chart-dir",
        default="charts",
        help="Output chart directory (absolute, or relative to --output-dir).",
    )
    args = parser.parse_args()

    main(
        prefix=str(args.prefix).strip(),
        output_dir=args.output_dir,
        input_dir=args.input_dir,
        chart_dir=args.chart_dir,
    )
