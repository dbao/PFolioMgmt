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
import pickle
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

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


def _ticker_pickle_path(input_dir: Path, ticker: str, prefix: str = "") -> Optional[Path]:
    ticker_u = str(ticker).strip().upper()
    prefix_norm = str(prefix).strip()
    candidate_names = [
        f"equity-data-{ticker_u.lower()}.pkl",
        f"{prefix_norm}-equity-data-{ticker_u.lower()}.pkl" if prefix_norm else "",
        f"equity_data_{ticker_u.lower()}.pkl",
        f"{prefix_norm}-equity_data_{ticker_u.lower()}.pkl" if prefix_norm else "",
    ]
    candidate_names = [name for name in candidate_names if name]
    for name in candidate_names:
        p = input_dir / name
        if p.exists():
            return p
    return None


def _load_core_outputs(prefix: str, output_dir: Path, file_tag: str = "") -> Tuple[pd.DataFrame, pd.DataFrame]:
    tag_prefix = f"{file_tag}-" if file_tag else ""
    pf_daily_path = output_dir / _with_prefix_name(prefix, f"{tag_prefix}portfolio-daily.csv")
    pf_total_path = output_dir / _with_prefix_name(prefix, f"{tag_prefix}portfolio-total-daily.csv")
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
    if portfolio_daily.empty:
        return pd.DataFrame(
            columns=["DATE", "EQUITY", "TYPE", "QUANTITY", "CLOSE", "MARKET_VALUE", "WEIGHT"]
        )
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


def _book_has_meaningful_history(pf_daily: pd.DataFrame, pf_total: pd.DataFrame) -> bool:
    if pf_total.empty:
        return False
    if "POSITIONS_VALUE" in pf_total.columns:
        pos = pd.to_numeric(pf_total["POSITIONS_VALUE"], errors="coerce").fillna(0.0)
        if (pos > 0.0).any() and len(pf_total) >= 2:
            return True
    if not pf_daily.empty and len(pf_daily) >= 2:
        return True
    return False


def _portfolio_benchmark_series(
    pf_daily: pd.DataFrame,
    pf_total: pd.DataFrame,
    input_dir: Path,
    prefix: str,
) -> Tuple[str, pd.Series]:
    if pf_total.empty or pf_daily.empty:
        return ("BENCHMARK", pd.Series(dtype=float))
    tickers = sorted(pf_daily["EQUITY"].astype(str).str.strip().str.upper().unique().tolist())
    dates = pd.DatetimeIndex(pd.to_datetime(pf_total["DATE"]))
    start_value = float(pd.to_numeric(pf_total["TOTAL_VALUE"], errors="coerce").iloc[0])
    for ticker in tickers:
        pkl_path = _ticker_pickle_path(input_dir=input_dir, ticker=ticker, prefix=prefix)
        if pkl_path is None:
            continue
        try:
            with open(pkl_path, "rb") as f:
                env = pickle.load(f)
        except Exception:
            continue
        if not isinstance(env, dict):
            continue
        rows: List[Tuple[pd.Timestamp, float]] = []
        benchmark_symbol = "BENCHMARK"
        for k, day in env.items():
            try:
                dt = pd.Timestamp(k)
            except Exception:
                continue
            if not isinstance(day, dict):
                continue
            market_context = day.get("market_context") or {}
            benchmark = market_context.get("benchmark") or {}
            if not isinstance(benchmark, dict):
                continue
            close_px = benchmark.get("close")
            if close_px is None:
                continue
            benchmark_symbol = str(benchmark.get("symbol") or benchmark_symbol).strip().upper()
            try:
                rows.append((dt, float(close_px)))
            except Exception:
                continue
        if not rows:
            continue
        bench_df = (
            pd.DataFrame(rows, columns=["DATE", "CLOSE"])
            .drop_duplicates(subset=["DATE"], keep="last")
            .sort_values("DATE")
        )
        bench_series = pd.Series(bench_df["CLOSE"].values, index=pd.DatetimeIndex(bench_df["DATE"]))
        bench_series = bench_series.reindex(dates, method="ffill").dropna()
        if bench_series.empty:
            continue
        return (
            benchmark_symbol,
            pd.Series(start_value * (bench_series / float(bench_series.iloc[0])), index=bench_series.index),
        )
    return ("BENCHMARK", pd.Series(dtype=float))


def _load_trades(input_dir: Path, prefix: str, file_tag: str = "") -> pd.DataFrame:
    tag_prefix = f"{file_tag}-" if file_tag else ""
    p = input_dir / _with_prefix_name(prefix, f"{tag_prefix}portfolio-trades.csv")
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
    book_name: str = "Base",
    trades_file_tag: str = "",
    trades_dir: Path | None = None,
) -> pd.DataFrame:
    records: List[Dict[str, float | str]] = []
    if trades_dir is None:
        trades_dir = input_dir
    trades = _load_trades(input_dir=trades_dir, prefix=prefix, file_tag=trades_file_tag)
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
        rec_s["Trade PnL"] = s_pnl
        rec_b["Trade PnL"] = np.nan
        rec_s["Trade-Based Return"] = s_ret
        rec_b["Trade-Based Return"] = np.nan
        # Stock strategy rows mix repeated entries/exits with held-day time series,
        # so a single cumulative-return headline is misleading. Keep the explicit
        # trade-based return and leave cumulative return blank for that row.
        rec_s["Cumulative Return"] = np.nan
        rec_b["Cumulative Return"] = b_ret
        rec_s["Book"] = book_name
        rec_b["Book"] = book_name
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
        rec["Trade PnL"] = pnl
        rec["Trade-Based Return"] = np.nan
        rec["Cumulative Return"] = ret
        rec["Book"] = book_name
        records.append(rec)
    if not bh_pf.empty:
        rec = _metrics_record("Portfolio", "ALL", "Buy&Hold", bh_pf, freq=freq)
        start_v = float(bh_pf.iloc[0])
        end_v = float(bh_pf.iloc[-1])
        pnl = end_v - start_v
        ret = (pnl / start_v) if start_v != 0 else np.nan
        rec["Trade PnL"] = np.nan
        rec["Trade-Based Return"] = np.nan
        rec["Cumulative Return"] = ret
        rec["Book"] = book_name
        records.append(rec)
    benchmark_symbol, benchmark_pf = _portfolio_benchmark_series(
        pf_daily=pf_daily,
        pf_total=pf_total,
        input_dir=input_dir,
        prefix=prefix,
    )
    if not benchmark_pf.empty:
        rec = _metrics_record("Portfolio", benchmark_symbol, "Benchmark", benchmark_pf, freq=freq)
        start_v = float(benchmark_pf.iloc[0])
        end_v = float(benchmark_pf.iloc[-1])
        rec["Trade PnL"] = np.nan
        rec["Trade-Based Return"] = np.nan
        rec["Cumulative Return"] = (end_v - start_v) / start_v if start_v != 0 else np.nan
        rec["Book"] = book_name
        records.append(rec)
    return pd.DataFrame(records)


def _make_charts(
    prefix: str,
    charts_dir: Path,
    pf_daily: pd.DataFrame,
    pf_total: pd.DataFrame,
    input_dir: Path,
    paper_pf_daily: pd.DataFrame | None = None,
    paper_pf_total: pd.DataFrame | None = None,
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
    base_meaningful = _book_has_meaningful_history(pf_daily=pf_daily, pf_total=pf_total)
    paper_meaningful = (
        paper_pf_daily is not None
        and paper_pf_total is not None
        and _book_has_meaningful_history(pf_daily=paper_pf_daily, pf_total=paper_pf_total)
    )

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
    base_benchmark_symbol, base_benchmark_pf = _portfolio_benchmark_series(
        pf_daily=pf_daily, pf_total=pf_total, input_dir=input_dir, prefix=prefix
    )
    if (base_meaningful and not strategy_pf.empty) or paper_meaningful:
        fig, ax = plt.subplots()
        if base_meaningful and not strategy_pf.empty:
            ax.plot(_cum_return(strategy_pf), label="Base Strategy")
        if base_meaningful and not bh_pf.empty:
            common = strategy_pf.index.intersection(bh_pf.index)
            ax.plot(_cum_return(bh_pf.loc[common]), label="Base Buy&Hold")
        if base_meaningful and not base_benchmark_pf.empty:
            common = strategy_pf.index.intersection(base_benchmark_pf.index)
            ax.plot(_cum_return(base_benchmark_pf.loc[common]), label=f"Base {base_benchmark_symbol}")
        if paper_meaningful and paper_pf_total is not None and not paper_pf_total.empty:
            paper_total = paper_pf_total.sort_values("DATE")
            paper_strategy_pf = pd.Series(
                pd.to_numeric(paper_total["TOTAL_VALUE"], errors="coerce").values,
                index=pd.to_datetime(paper_total["DATE"]),
                name="paper_portfolio_strategy",
            ).dropna()
            paper_bh_pf = _portfolio_buyhold_baseline(
                pf_daily=paper_pf_daily if paper_pf_daily is not None else pf_daily,
                pf_total=paper_pf_total,
                input_dir=input_dir,
                prefix=prefix,
            )
            paper_benchmark_symbol, paper_benchmark_pf = _portfolio_benchmark_series(
                pf_daily=paper_pf_daily if paper_pf_daily is not None else pf_daily,
                pf_total=paper_pf_total,
                input_dir=input_dir,
                prefix=prefix,
            )
            if not paper_strategy_pf.empty:
                ax.plot(_cum_return(paper_strategy_pf), label="Paper Strategy")
            if not paper_bh_pf.empty:
                common = paper_strategy_pf.index.intersection(paper_bh_pf.index)
                ax.plot(_cum_return(paper_bh_pf.loc[common]), label="Paper Buy&Hold")
            if not paper_benchmark_pf.empty:
                common = paper_strategy_pf.index.intersection(paper_benchmark_pf.index)
                ax.plot(_cum_return(paper_benchmark_pf.loc[common]), label=f"Paper {paper_benchmark_symbol}")
        ax.axhline(0.0, color="black", linewidth=1.2)
        ax.set_title("Portfolio Cumulative Returns")
        ax.set_xlabel("Date")
        ax.set_ylabel("Cumulative Return")
        ax.legend()
        out = charts_dir / _with_prefix_name(prefix, "portfolio-cum-returns.png")
        fig.tight_layout()
        fig.savefig(out, dpi=180)
        plt.close(fig)
        made.append(out)

        fig, ax = plt.subplots()
        if base_meaningful and not strategy_pf.empty:
            ax.plot(_drawdown(strategy_pf), label="Base Strategy")
        if base_meaningful and not bh_pf.empty:
            common = strategy_pf.index.intersection(bh_pf.index)
            ax.plot(_drawdown(bh_pf.loc[common]), label="Base Buy&Hold")
        if base_meaningful and not base_benchmark_pf.empty:
            common = strategy_pf.index.intersection(base_benchmark_pf.index)
            ax.plot(_drawdown(base_benchmark_pf.loc[common]), label=f"Base {base_benchmark_symbol}")
        if paper_meaningful and paper_pf_total is not None and not paper_pf_total.empty:
            paper_total = paper_pf_total.sort_values("DATE")
            paper_strategy_pf = pd.Series(
                pd.to_numeric(paper_total["TOTAL_VALUE"], errors="coerce").values,
                index=pd.to_datetime(paper_total["DATE"]),
                name="paper_portfolio_strategy",
            ).dropna()
            paper_bh_pf = _portfolio_buyhold_baseline(
                pf_daily=paper_pf_daily if paper_pf_daily is not None else pf_daily,
                pf_total=paper_pf_total,
                input_dir=input_dir,
                prefix=prefix,
            )
            paper_benchmark_symbol, paper_benchmark_pf = _portfolio_benchmark_series(
                pf_daily=paper_pf_daily if paper_pf_daily is not None else pf_daily,
                pf_total=paper_pf_total,
                input_dir=input_dir,
                prefix=prefix,
            )
            if not paper_strategy_pf.empty:
                ax.plot(_drawdown(paper_strategy_pf), label="Paper Strategy")
            if not paper_bh_pf.empty:
                common = paper_strategy_pf.index.intersection(paper_bh_pf.index)
                ax.plot(_drawdown(paper_bh_pf.loc[common]), label="Paper Buy&Hold")
            if not paper_benchmark_pf.empty:
                common = paper_strategy_pf.index.intersection(paper_benchmark_pf.index)
                ax.plot(_drawdown(paper_benchmark_pf.loc[common]), label=f"Paper {paper_benchmark_symbol}")
        ax.axhline(0.0, color="black", linewidth=1.2)
        ax.set_title("Portfolio Drawdown")
        ax.set_xlabel("Date")
        ax.set_ylabel("Drawdown")
        ax.legend()
        out = charts_dir / _with_prefix_name(prefix, "portfolio-drawdown.png")
        fig.tight_layout()
        fig.savefig(out, dpi=180)
        plt.close(fig)
        made.append(out)

        # Single dashboard image with four panels.
        fig, axes = plt.subplots(2, 2, figsize=(14, 10), squeeze=False)

        ax = axes[0][0]
        if base_meaningful and not strategy_pf.empty:
            ax.plot(_cum_return(strategy_pf), label="Base Strategy")
        if base_meaningful and not bh_pf.empty:
            common = strategy_pf.index.intersection(bh_pf.index)
            ax.plot(_cum_return(bh_pf.loc[common]), label="Base Buy&Hold")
        if base_meaningful and not base_benchmark_pf.empty:
            common = strategy_pf.index.intersection(base_benchmark_pf.index)
            ax.plot(_cum_return(base_benchmark_pf.loc[common]), label=f"Base {base_benchmark_symbol}")
        if paper_meaningful and paper_pf_total is not None and not paper_pf_total.empty:
            paper_total = paper_pf_total.sort_values("DATE")
            paper_strategy_pf = pd.Series(
                pd.to_numeric(paper_total["TOTAL_VALUE"], errors="coerce").values,
                index=pd.to_datetime(paper_total["DATE"]),
                name="paper_portfolio_strategy",
            ).dropna()
            paper_bh_pf = _portfolio_buyhold_baseline(
                pf_daily=paper_pf_daily if paper_pf_daily is not None else pf_daily,
                pf_total=paper_pf_total,
                input_dir=input_dir,
                prefix=prefix,
            )
            paper_benchmark_symbol, paper_benchmark_pf = _portfolio_benchmark_series(
                pf_daily=paper_pf_daily if paper_pf_daily is not None else pf_daily,
                pf_total=paper_pf_total,
                input_dir=input_dir,
                prefix=prefix,
            )
            if not paper_strategy_pf.empty:
                ax.plot(_cum_return(paper_strategy_pf), label="Paper Strategy")
            if not paper_bh_pf.empty:
                common = paper_strategy_pf.index.intersection(paper_bh_pf.index)
                ax.plot(_cum_return(paper_bh_pf.loc[common]), label="Paper Buy&Hold")
            if not paper_benchmark_pf.empty:
                common = paper_strategy_pf.index.intersection(paper_benchmark_pf.index)
                ax.plot(_cum_return(paper_benchmark_pf.loc[common]), label=f"Paper {paper_benchmark_symbol}")
        ax.axhline(0.0, color="black", linewidth=1.0)
        ax.set_title("Portfolio Cumulative Returns")
        ax.set_xlabel("Date")
        ax.set_ylabel("Cumulative Return")
        ax.legend(fontsize=8)

        ax = axes[0][1]
        if base_meaningful and not strategy_pf.empty:
            ax.plot(_drawdown(strategy_pf), label="Base Strategy")
        if base_meaningful and not bh_pf.empty:
            common = strategy_pf.index.intersection(bh_pf.index)
            ax.plot(_drawdown(bh_pf.loc[common]), label="Base Buy&Hold")
        if base_meaningful and not base_benchmark_pf.empty:
            common = strategy_pf.index.intersection(base_benchmark_pf.index)
            ax.plot(_drawdown(base_benchmark_pf.loc[common]), label=f"Base {base_benchmark_symbol}")
        if paper_meaningful and paper_pf_total is not None and not paper_pf_total.empty:
            paper_total = paper_pf_total.sort_values("DATE")
            paper_strategy_pf = pd.Series(
                pd.to_numeric(paper_total["TOTAL_VALUE"], errors="coerce").values,
                index=pd.to_datetime(paper_total["DATE"]),
                name="paper_portfolio_strategy",
            ).dropna()
            paper_bh_pf = _portfolio_buyhold_baseline(
                pf_daily=paper_pf_daily if paper_pf_daily is not None else pf_daily,
                pf_total=paper_pf_total,
                input_dir=input_dir,
                prefix=prefix,
            )
            paper_benchmark_symbol, paper_benchmark_pf = _portfolio_benchmark_series(
                pf_daily=paper_pf_daily if paper_pf_daily is not None else pf_daily,
                pf_total=paper_pf_total,
                input_dir=input_dir,
                prefix=prefix,
            )
            if not paper_strategy_pf.empty:
                ax.plot(_drawdown(paper_strategy_pf), label="Paper Strategy")
            if not paper_bh_pf.empty:
                common = paper_strategy_pf.index.intersection(paper_bh_pf.index)
                ax.plot(_drawdown(paper_bh_pf.loc[common]), label="Paper Buy&Hold")
            if not paper_benchmark_pf.empty:
                common = paper_strategy_pf.index.intersection(paper_benchmark_pf.index)
                ax.plot(_drawdown(paper_benchmark_pf.loc[common]), label=f"Paper {paper_benchmark_symbol}")
        ax.axhline(0.0, color="black", linewidth=1.0)
        ax.set_title("Portfolio Drawdown")
        ax.set_xlabel("Date")
        ax.set_ylabel("Drawdown")
        ax.legend(fontsize=8)

        ax = axes[1][0]
        stock_ticks: List[str] = []
        if base_meaningful:
            stock_ticks.extend(sorted(pf_daily["EQUITY"].astype(str).str.upper().unique().tolist()))
        if paper_meaningful and paper_pf_daily is not None:
            stock_ticks.extend(sorted(paper_pf_daily["EQUITY"].astype(str).str.upper().unique().tolist()))
        for t in sorted(set(stock_ticks)):
            if paper_meaningful and paper_pf_daily is not None:
                s, b = _stock_strategy_vs_bh(paper_pf_daily, t)
                if not s.empty:
                    ax.plot(_cum_return(s), label=f"{t} Strategy")
                if not b.empty:
                    ax.plot(_cum_return(b), linestyle="--", label=f"{t} Buy&Hold")
            elif base_meaningful:
                s, b = _stock_strategy_vs_bh(pf_daily, t)
                if not s.empty:
                    ax.plot(_cum_return(s), label=f"{t} Strategy")
                if not b.empty:
                    ax.plot(_cum_return(b), linestyle="--", label=f"{t} Buy&Hold")
        ax.axhline(0.0, color="black", linewidth=1.0)
        ax.set_title("Stock Cumulative Returns")
        ax.set_xlabel("Date")
        ax.set_ylabel("Cumulative Return")
        if stock_ticks:
            ax.legend(fontsize=8)

        ax = axes[1][1]
        if base_meaningful and not pf_total.empty:
            base_total = pf_total.sort_values("DATE")
            ax.plot(
                pd.to_datetime(base_total["DATE"]),
                pd.to_numeric(base_total["INVESTED_WEIGHT"], errors="coerce"),
                label="Base Invested",
            )
            ax.plot(
                pd.to_datetime(base_total["DATE"]),
                pd.to_numeric(base_total["CASH_WEIGHT"], errors="coerce"),
                label="Base Cash",
                linestyle="--",
            )
        if paper_meaningful and paper_pf_total is not None and not paper_pf_total.empty:
            paper_total = paper_pf_total.sort_values("DATE")
            ax.plot(
                pd.to_datetime(paper_total["DATE"]),
                pd.to_numeric(paper_total["INVESTED_WEIGHT"], errors="coerce"),
                label="Paper Invested",
            )
            ax.plot(
                pd.to_datetime(paper_total["DATE"]),
                pd.to_numeric(paper_total["CASH_WEIGHT"], errors="coerce"),
                label="Paper Cash",
                linestyle="--",
            )
        ax.set_title("Invested vs Cash Weight")
        ax.set_xlabel("Date")
        ax.set_ylabel("Weight")
        ax.set_ylim(-0.02, 1.02)
        ax.legend(fontsize=8)

        fig.suptitle(f"{prefix or 'Portfolio'} Performance Dashboard", fontsize=16, y=0.98)
        dashboard_out = charts_dir / _with_prefix_name(prefix, "dashboard.png")
        fig.tight_layout(rect=[0, 0, 1, 0.97])
        fig.savefig(dashboard_out, dpi=180)
        plt.close(fig)
        made.append(dashboard_out)

    # Individual stocks grid (strategy vs buy&hold cumulative return)
    stock_series: Dict[str, Tuple[pd.Series, pd.Series]] = {}
    if base_meaningful:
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


def _open_chart_outputs(charts_dir: Path, paths: List[Path]) -> None:
    dashboard = next((p for p in paths if p.name.endswith("dashboard.png")), None)
    target = dashboard if dashboard is not None else (charts_dir if charts_dir.exists() else (paths[0] if paths else None))
    if target is None:
        return
    try:
        if sys.platform == "darwin":
            subprocess.Popen(["open", str(target)])
        elif os.name == "nt":
            os.startfile(str(target))  # type: ignore[attr-defined]
        elif sys.platform.startswith("linux"):
            subprocess.Popen(["xdg-open", str(target)])
    except Exception:
        pass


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

    pf_daily, pf_total = _load_core_outputs(prefix=prefix, output_dir=out_dir, file_tag="")
    frames: List[pd.DataFrame] = []
    if _book_has_meaningful_history(pf_daily=pf_daily, pf_total=pf_total):
        frames.append(
            _compute_strategy_vs_bh_metrics(
                pf_daily=pf_daily,
                pf_total=pf_total,
                input_dir=in_dir,
                prefix=prefix,
                freq=freq,
                book_name="Base",
                trades_file_tag="",
            )
        )
    paper_pf_daily = None
    paper_pf_total = None
    paper_daily_path = out_dir / _with_prefix_name(prefix, "paper-portfolio-daily.csv")
    paper_total_path = out_dir / _with_prefix_name(prefix, "paper-portfolio-total-daily.csv")
    if paper_daily_path.exists() and paper_total_path.exists():
        paper_pf_daily, paper_pf_total = _load_core_outputs(prefix=prefix, output_dir=out_dir, file_tag="paper")
        frames.append(
            _compute_strategy_vs_bh_metrics(
                pf_daily=paper_pf_daily,
                pf_total=paper_pf_total,
                input_dir=in_dir,
                prefix=prefix,
                freq=freq,
                book_name="Paper",
                trades_file_tag="paper",
                trades_dir=out_dir,
            )
        )
    metrics_df = pd.concat(frames, ignore_index=True)
    if metrics_df.empty:
        raise ValueError("No metrics generated. Check input/output data coverage.")
    alloc_frames: List[pd.DataFrame] = []
    base_alloc = _latest_allocation(pf_daily)
    if not base_alloc.empty:
        alloc_frames.append(base_alloc.assign(Book="Base"))
    if paper_pf_daily is not None:
        paper_alloc = _latest_allocation(paper_pf_daily)
        if not paper_alloc.empty:
            alloc_frames.append(paper_alloc.assign(Book="Paper"))
    alloc = pd.concat(alloc_frames, ignore_index=True) if alloc_frames else pd.DataFrame(
        columns=["DATE", "EQUITY", "TYPE", "QUANTITY", "CLOSE", "MARKET_VALUE", "WEIGHT", "Book"]
    )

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
            paper_pf_daily=paper_pf_daily,
            paper_pf_total=paper_pf_total,
        )
        typer.echo("Saved charts:")
        for p in paths:
            typer.echo(f"  - {p}")
        _open_chart_outputs(charts_dir=charts_dir, paths=paths)


if __name__ == "__main__":
    app()
