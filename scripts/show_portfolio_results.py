#!/usr/bin/env python3
"""Show Strategy vs Buy&Hold results for stocks and portfolio.

Inputs are generated daily outputs:
- <prefix>-portfolio-daily.csv
- <prefix>-portfolio-total-daily.csv

Outputs:
- <prefix>-strategy-vs-buyhold-metrics.csv
- <prefix>-allocation-latest.csv
- charts under <output-dir>/<prefix>-<charts-subdir>/
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import typer

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from finquant.quants import sharpe_ratio
from finquant.returns import daily_returns, historical_mean_return

app = typer.Typer()


def _with_prefix_name(prefix: str, base_name: str) -> str:
    prefix = str(prefix).strip()
    return f"{prefix}-{base_name}" if prefix else base_name


def _load_core_outputs(prefix: str, output_dir: Path) -> Tuple[pd.DataFrame, pd.DataFrame]:
    pf_daily_path = output_dir / _with_prefix_name(prefix, "portfolio-daily.csv")
    pf_total_path = output_dir / _with_prefix_name(prefix, "portfolio-total-daily.csv")
    if not pf_daily_path.exists():
        raise FileNotFoundError(f"Missing required output file: {pf_daily_path}")
    if not pf_total_path.exists():
        raise FileNotFoundError(f"Missing required output file: {pf_total_path}")
    pf_daily = pd.read_csv(pf_daily_path)
    pf_total = pd.read_csv(pf_total_path)
    pf_daily["DATE"] = pd.to_datetime(pf_daily["DATE"])
    pf_total["DATE"] = pd.to_datetime(pf_total["DATE"])
    return pf_daily, pf_total


def _latest_allocation(portfolio_daily: pd.DataFrame) -> pd.DataFrame:
    p = portfolio_daily.copy(deep=True).sort_values(["DATE", "EQUITY"])
    d_last = p["DATE"].max()
    last = p[p["DATE"] == d_last].copy()
    last["MARKET_VALUE"] = pd.to_numeric(last["MARKET_VALUE"], errors="coerce")
    last["WEIGHT"] = pd.to_numeric(last["WEIGHT"], errors="coerce")
    return last[
        ["DATE", "EQUITY", "TYPE", "QUANTITY", "CLOSE", "MARKET_VALUE", "WEIGHT"]
    ].sort_values("MARKET_VALUE", ascending=False)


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


def _max_drawdown(value_series: pd.Series) -> float:
    dd = _drawdown(value_series)
    return float(dd.min()) if not dd.empty else np.nan


def _metrics_from_value_series(value_series: pd.Series, freq: int) -> Dict[str, float]:
    s = pd.to_numeric(value_series, errors="coerce").dropna()
    if len(s) < 2:
        return {
            "Cumulative Return": np.nan,
            "Sharpe Ratio": np.nan,
            "Standard Deviation": np.nan,
            "Annualized Volatility": np.nan,
            "Max Drawdown": np.nan,
            "Observations": float(len(s)),
        }
    value_df = pd.DataFrame({"V": s.values}, index=s.index)
    dr = daily_returns(value_df)["V"].dropna()
    std_dev = float(dr.std())
    ann_vol = float(std_dev * np.sqrt(freq))
    ann_ret = float(historical_mean_return(value_df, freq=freq).iloc[0])
    shp = float(sharpe_ratio(ann_ret, ann_vol, risk_free_rate=0.0)) if ann_vol > 0 else np.nan
    cum_ret = float(s.iloc[-1] / s.iloc[0] - 1.0)
    mdd = _max_drawdown(s)
    return {
        "Cumulative Return": cum_ret,
        "Sharpe Ratio": shp,
        "Standard Deviation": std_dev,
        "Annualized Volatility": ann_vol,
        "Max Drawdown": mdd,
        "Observations": float(len(s)),
    }


def _metrics_record(scope: str, ticker: str, variant: str, series: pd.Series, freq: int) -> Dict[str, float | str]:
    s = pd.to_numeric(series, errors="coerce").dropna()
    if s.empty:
        return {
            "Scope": scope,
            "Ticker": ticker,
            "Variant": variant,
            "Start Date": "",
            "End Date": "",
            **_metrics_from_value_series(s, freq=freq),
        }
    start_date = pd.Timestamp(s.index.min()).date().isoformat()
    end_date = pd.Timestamp(s.index.max()).date().isoformat()
    return {
        "Scope": scope,
        "Ticker": ticker,
        "Variant": variant,
        "Start Date": start_date,
        "End Date": end_date,
        **_metrics_from_value_series(s, freq=freq),
    }


def _load_trades(input_dir: Path, prefix: str) -> pd.DataFrame:
    p = input_dir / _with_prefix_name(prefix, "portfolio-trades.csv")
    if not p.exists():
        return pd.DataFrame()
    t = pd.read_csv(p)
    t.columns = [str(c).strip().upper() for c in t.columns]
    if {"DATE", "EQUITY", "ACTION", "QUANTITY"}.issubset(set(t.columns)):
        t["DATE"] = pd.to_datetime(t["DATE"])
        t["EQUITY"] = t["EQUITY"].astype(str).str.strip().str.upper()
        t["ACTION"] = (
            t["ACTION"]
            .fillna("")
            .astype(str)
            .str.strip()
            .str.upper()
            .replace({"BOUGHT": "BUY", "SOLD": "SELL", "TBD": "PAPER"})
        )
        t["QUANTITY"] = pd.to_numeric(t["QUANTITY"], errors="coerce")
    if "TX_PRICE" in t.columns:
        t["TX_PRICE"] = pd.to_numeric(t["TX_PRICE"], errors="coerce")
    return t


def _stock_window_pnl_return(
    pf_daily: pd.DataFrame, trades: pd.DataFrame, ticker: str
) -> Tuple[float, float, float, float]:
    d = (
        pf_daily[pf_daily["EQUITY"].astype(str).str.upper() == ticker.upper()]
        .copy(deep=True)
        .sort_values("DATE")
    )
    if d.empty:
        return (np.nan, np.nan, np.nan, np.nan)
    start_date = pd.Timestamp(d["DATE"].iloc[0])
    end_date = pd.Timestamp(d["DATE"].iloc[-1])
    end_qty = float(pd.to_numeric(d["QUANTITY"], errors="coerce").iloc[-1])
    end_close = float(pd.to_numeric(d["CLOSE"], errors="coerce").iloc[-1])
    end_value = end_qty * end_close

    strategy_pnl = np.nan
    strategy_ret = np.nan
    if not trades.empty and {"DATE", "EQUITY", "ACTION", "QUANTITY", "TX_PRICE"}.issubset(set(trades.columns)):
        tt = trades.copy(deep=True)
        tt = tt[
            (tt["EQUITY"] == ticker.upper())
            & (tt["ACTION"].isin(["BUY", "SELL"]))
            & (tt["DATE"] >= start_date)
            & (tt["DATE"] <= end_date)
        ].copy()
        tt["QUANTITY"] = pd.to_numeric(tt["QUANTITY"], errors="coerce")
        tt["TX_PRICE"] = pd.to_numeric(tt["TX_PRICE"], errors="coerce")
        tt = tt.dropna(subset=["QUANTITY", "TX_PRICE"])
        buy_notional = float((tt.loc[tt["ACTION"] == "BUY", "QUANTITY"] * tt.loc[tt["ACTION"] == "BUY", "TX_PRICE"]).sum())
        sell_notional = float((tt.loc[tt["ACTION"] == "SELL", "QUANTITY"] * tt.loc[tt["ACTION"] == "SELL", "TX_PRICE"]).sum())
        strategy_pnl = sell_notional + end_value - buy_notional
        strategy_ret = (strategy_pnl / buy_notional) if buy_notional > 0 else np.nan

    start_qty = float(pd.to_numeric(d["QUANTITY"], errors="coerce").iloc[0])
    start_close = float(pd.to_numeric(d["CLOSE"], errors="coerce").iloc[0])
    bh_cost = start_qty * start_close
    bh_end_value = start_qty * end_close
    bh_pnl = bh_end_value - bh_cost
    bh_ret = (bh_pnl / bh_cost) if bh_cost > 0 else np.nan
    return (strategy_pnl, strategy_ret, bh_pnl, bh_ret)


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
    input_dir: Path,
    prefix: str,
) -> pd.Series:
    from example.example_data_utils import load_price_history_from_pickles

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


def _compute_strategy_vs_bh_metrics(
    pf_daily: pd.DataFrame,
    pf_total: pd.DataFrame,
    input_dir: Path,
    prefix: str,
    freq: int,
) -> pd.DataFrame:
    records: List[Dict[str, float | str]] = []
    trades = _load_trades(input_dir=input_dir, prefix=prefix)
    tickers = sorted(pf_daily["EQUITY"].astype(str).str.upper().unique().tolist())
    for t in tickers:
        strategy, bh = _stock_strategy_vs_bh(pf_daily, t)
        if strategy.empty:
            continue
        rec_s = _metrics_record("Stock", t, "Strategy", strategy, freq=freq)
        rec_b = _metrics_record("Stock", t, "Buy&Hold", bh, freq=freq)
        s_pnl, s_ret, b_pnl, b_ret = _stock_window_pnl_return(
            pf_daily=pf_daily, trades=trades, ticker=t
        )
        rec_s["Window PnL"] = s_pnl
        rec_b["Window PnL"] = b_pnl
        rec_s["Window Return"] = s_ret
        rec_b["Window Return"] = b_ret
        # Make the headline return flow-aware.
        rec_s["Cumulative Return"] = s_ret
        rec_b["Cumulative Return"] = b_ret
        records.append(rec_s)
        records.append(rec_b)
    strategy_pf = pd.Series(
        pd.to_numeric(pf_total["TOTAL_VALUE"], errors="coerce").values,
        index=pd.to_datetime(pf_total["DATE"]),
        name="portfolio_strategy",
    ).dropna()
    bh_pf = _portfolio_buyhold_baseline(
        pf_daily=pf_daily, pf_total=pf_total, input_dir=input_dir, prefix=prefix
    )
    if not strategy_pf.empty:
        rec = _metrics_record("Portfolio", "ALL", "Strategy", strategy_pf, freq=freq)
        start_v = float(strategy_pf.iloc[0])
        end_v = float(strategy_pf.iloc[-1])
        pnl = end_v - start_v
        ret = (pnl / start_v) if start_v != 0 else np.nan
        rec["Window PnL"] = pnl
        rec["Window Return"] = ret
        rec["Cumulative Return"] = ret
        records.append(rec)
    if not bh_pf.empty:
        rec = _metrics_record("Portfolio", "ALL", "Buy&Hold", bh_pf, freq=freq)
        start_v = float(bh_pf.iloc[0])
        end_v = float(bh_pf.iloc[-1])
        pnl = end_v - start_v
        ret = (pnl / start_v) if start_v != 0 else np.nan
        rec["Window PnL"] = pnl
        rec["Window Return"] = ret
        rec["Cumulative Return"] = ret
        records.append(rec)
    return pd.DataFrame(records)


def _make_charts(
    prefix: str,
    charts_dir: Path,
    pf_daily: pd.DataFrame,
    pf_total: pd.DataFrame,
    input_dir: Path,
) -> List[Path]:
    mpl_cache_dir = ROOT / ".cache" / "matplotlib"
    mpl_cache_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(mpl_cache_dir))

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.style.use("seaborn-v0_8-darkgrid")
    plt.rcParams["figure.figsize"] = (10, 6)
    plt.rcParams["axes.titlesize"] = 14
    plt.rcParams["axes.labelsize"] = 12
    plt.rcParams["lines.linewidth"] = 2

    charts_dir.mkdir(parents=True, exist_ok=True)
    made: List[Path] = []

    # Portfolio strategy vs buy&hold
    total = pf_total.sort_values("DATE")
    strategy_pf = pd.Series(
        pd.to_numeric(total["TOTAL_VALUE"], errors="coerce").values,
        index=pd.to_datetime(total["DATE"]),
        name="portfolio_strategy",
    ).dropna()
    bh_pf = _portfolio_buyhold_baseline(
        pf_daily=pf_daily, pf_total=pf_total, input_dir=input_dir, prefix=prefix
    )
    if not strategy_pf.empty:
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
        out = charts_dir / _with_prefix_name(prefix, "portfolio-cum-returns.png")
        fig.tight_layout()
        fig.savefig(out, dpi=180)
        plt.close(fig)
        made.append(out)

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
        out = charts_dir / _with_prefix_name(prefix, "portfolio-drawdown.png")
        fig.tight_layout()
        fig.savefig(out, dpi=180)
        plt.close(fig)
        made.append(out)

    # Individual stocks grid (strategy vs buy&hold cumulative return)
    stock_series: Dict[str, Tuple[pd.Series, pd.Series]] = {}
    for t in sorted(pf_daily["EQUITY"].astype(str).str.upper().unique().tolist()):
        s, b = _stock_strategy_vs_bh(pf_daily, t)
        if s.empty or b.empty:
            continue
        stock_series[t] = (s, b)
    tickers = sorted(stock_series.keys())
    if tickers:
        n = len(tickers)
        ncols = 2
        nrows = int(np.ceil(n / ncols))
        fig, axes = plt.subplots(
            nrows=nrows, ncols=ncols, figsize=(12, 4.2 * nrows), squeeze=False
        )
        for i, t in enumerate(tickers):
            ax = axes[i // ncols][i % ncols]
            s, b = stock_series[t]
            ax.plot(_cum_return(s), label=f"{t} Strategy")
            ax.plot(_cum_return(b), label=f"{t} Buy&Hold")
            ax.axhline(0.0, color="black", linewidth=1.0)
            ax.set_title(t)
            ax.set_xlabel("Date")
            ax.set_ylabel("Cumulative Return")
            ax.legend(fontsize=8)
        for j in range(n, nrows * ncols):
            axes[j // ncols][j % ncols].axis("off")
        fig.suptitle(
            "Individual Stock Performance: Strategy vs Buy&Hold", y=1.01, fontsize=14
        )
        out = charts_dir / _with_prefix_name(prefix, "stocks-cum-returns-grid.png")
        fig.tight_layout()
        fig.savefig(out, dpi=180)
        plt.close(fig)
        made.append(out)

    return made


@app.command()
def main(
    prefix: str = typer.Option("", "--prefix", help="Portfolio prefix, e.g. pf1"),
    output_dir: str = typer.Option(
        os.path.join("data", "output_data"),
        "--output-dir",
        help="Directory containing generated daily output CSV files.",
    ),
    input_dir: str = typer.Option(
        os.path.join("data", "input_data"),
        "--input-dir",
        help="Directory containing equity-data-<ticker>.pkl files for Buy&Hold baseline.",
    ),
    charts_subdir: str = typer.Option(
        "charts",
        "--charts-subdir",
        help="Subdirectory name under output-dir for generated charts.",
    ),
    freq: int = typer.Option(252, "--freq", help="Trading days per year."),
    no_plots: bool = typer.Option(False, "--no-plots", help="Skip chart generation."),
):
    out_dir = (ROOT / output_dir).resolve() if not Path(output_dir).is_absolute() else Path(output_dir)
    in_dir = (ROOT / input_dir).resolve() if not Path(input_dir).is_absolute() else Path(input_dir)

    pf_daily, pf_total = _load_core_outputs(prefix=prefix, output_dir=out_dir)
    metrics_df = _compute_strategy_vs_bh_metrics(
        pf_daily=pf_daily, pf_total=pf_total, input_dir=in_dir, prefix=prefix, freq=freq
    )
    if metrics_df.empty:
        raise ValueError("No metrics generated. Check input/output data coverage.")
    alloc = _latest_allocation(pf_daily)

    metrics_path = out_dir / _with_prefix_name(prefix, "strategy-vs-buyhold-metrics.csv")
    alloc_path = out_dir / _with_prefix_name(prefix, "allocation-latest.csv")
    metrics_df.to_csv(metrics_path, index=False)
    alloc.to_csv(alloc_path, index=False)

    typer.echo("Strategy vs Buy&Hold Metrics")
    typer.echo(metrics_df.to_string(index=False))
    typer.echo(f"\nSaved metrics: {metrics_path}")
    typer.echo(f"Saved latest allocation: {alloc_path}")

    if not no_plots:
        charts_dir = out_dir / _with_prefix_name(prefix, charts_subdir)
        paths = _make_charts(
            prefix=prefix,
            charts_dir=charts_dir,
            pf_daily=pf_daily,
            pf_total=pf_total,
            input_dir=in_dir,
        )
        typer.echo("Saved charts:")
        for p in paths:
            typer.echo(f"  - {p}")


if __name__ == "__main__":
    app()
