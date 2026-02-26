#!/usr/bin/env python3
"""One-command daily portfolio rebuild pipeline.

Pipeline:
1. (Optional, default on) Refresh *today's* market data via ``scripts/update_market_data.py``
2. Load active holdings from ``portfolio-trades.csv``
3. Load close prices from ``equity_data_<ticker>.pkl`` files
4. Reconstruct ``portfolio-daily.csv``
5. Sync ``cash-ledger.csv`` with trade settlement rows
6. Build ``cash-daily.csv``, ``portfolio-total-daily.csv``, ``performance-daily.csv``
"""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Dict, List, Optional
from datetime import date, datetime, time
import subprocess
from zoneinfo import ZoneInfo
import os

import pandas as pd
import typer

ROOT = Path(__file__).resolve().parent.parent
import sys

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from finquant.portfolio import (
    build_performance_daily,
    build_portfolio_total_daily,
    compute_cash_balance_daily,
    reconstruct_portfolio_history,
    sync_cash_ledger_with_trades,
)


app = typer.Typer()


def _active_symbols_from_trades(trades_df: pd.DataFrame) -> List[str]:
    df = trades_df.copy(deep=True)
    df.columns = [str(col).strip().upper() for col in df.columns.tolist()]
    required = {"EQUITY", "ACTION", "QUANTITY"}
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError("Trades CSV missing required columns: " + ", ".join(missing))
    df["EQUITY"] = df["EQUITY"].astype(str).str.strip().str.upper()
    df["ACTION"] = (
        df["ACTION"]
        .fillna("")
        .astype(str)
        .str.strip()
        .str.upper()
        .replace({"BOUGHT": "BUY", "SOLD": "SELL"})
    )
    df["QUANTITY"] = pd.to_numeric(df["QUANTITY"], errors="coerce")
    df = df[df["ACTION"].isin(["BUY", "SELL"]) & df["QUANTITY"].notna()]
    if df.empty:
        return []
    df["SIGNED_QTY"] = df["QUANTITY"].where(df["ACTION"] == "BUY", -df["QUANTITY"])
    net = df.groupby("EQUITY")["SIGNED_QTY"].sum()
    return sorted(net[net > 0].index.tolist())


def _load_close_prices_from_pickles(
    tickers: List[str], input_dir: Path, prefix: str = ""
) -> pd.DataFrame:
    series_map: Dict[str, pd.Series] = {}
    prefix_norm = str(prefix).strip()
    for ticker in tickers:
        candidate_names = []
        # Current convention (shared market-data cache, dash style)
        dash_name = f"equity-data-{ticker.lower()}.pkl"
        candidate_names.append(dash_name)
        # Backward-compatible prefixed dash style (older prefixed design)
        candidate_names.append(_with_prefix_name(prefix_norm, dash_name))
        # Backward-compatible legacy underscore style
        underscore_name = f"equity_data_{ticker.lower()}.pkl"
        candidate_names.append(underscore_name)
        # Backward-compatible prefixed underscore style (older prefixed design)
        candidate_names.append(_with_prefix_name(prefix_norm, underscore_name))

        pkl_path = next((input_dir / name for name in candidate_names if (input_dir / name).exists()), None)
        if pkl_path is None:
            raise FileNotFoundError(
                f"Missing market-data pickle for {ticker}. Tried: "
                + ", ".join(str(input_dir / n) for n in candidate_names)
            )
        with open(pkl_path, "rb") as f:
            env = pickle.load(f)
        values: Dict[pd.Timestamp, float] = {}
        for dt, day in env.items():
            close_bucket = day.get("close") or day.get("price") or {}
            if ticker not in close_bucket:
                continue
            values[pd.Timestamp(dt)] = float(close_bucket[ticker])
        if not values:
            raise ValueError(f"No close prices found in {pkl_path}")
        series_map[ticker] = pd.Series(values, name=ticker).sort_index()

    prices = pd.concat(series_map.values(), axis=1).sort_index()
    prices.index.name = "Date"
    # Keep reconstruction strict and deterministic for v2.
    prices = prices.dropna()
    return prices

def _with_prefix_name(prefix: str, base_name: str) -> str:
    """Build output filename with optional prefix."""
    prefix = str(prefix).strip()
    return f"{prefix}-{base_name}" if prefix else base_name


def _is_us_equity_market_open_now() -> bool:
    """Best-effort NYSE/Nasdaq session check (weekday + 09:30-16:00 ET).

    Note: This intentionally does not model holidays/early closes.
    """
    now_et = datetime.now(ZoneInfo("America/New_York"))
    if now_et.weekday() >= 5:  # Saturday/Sunday
        return False
    current_t = now_et.time()
    return time(9, 30) <= current_t <= time(16, 0)


def _previous_business_day(d: date) -> date:
    prev = d
    while True:
        prev = prev.fromordinal(prev.toordinal() - 1)
        if prev.weekday() < 5:
            return prev


def _latest_expected_market_close_date(now_et: Optional[datetime] = None) -> date:
    """Return the latest expected US market close date.

    Rules:
    - During market session (09:30-16:00 ET): previous business day.
    - After close on a weekday: today.
    - Before open on a weekday: previous business day.
    - Weekend: previous business day (Friday).
    """
    if now_et is None:
        now_et = datetime.now(ZoneInfo("America/New_York"))
    today_et = now_et.date()
    if today_et.weekday() >= 5:
        return _previous_business_day(today_et)
    if time(9, 30) <= now_et.time() < time(16, 0):
        return _previous_business_day(today_et)
    if now_et.time() >= time(16, 0):
        return today_et
    return _previous_business_day(today_et)

@app.command()
def main(
    prefix: str = typer.Option(
        "",
        "--prefix",
        help="Optional filename prefix for portfolio-specific inputs/outputs (trades, cash ledger, generated CSVs). Market-data pickle files are shared by ticker.",
    ),
    trades_file: str = typer.Option(
        "portfolio-trades.csv",
        "--trades-path",
        help="Trades CSV filename under --input-dir. If --prefix is set, '<prefix>-' is prepended.",
    ),
    cash_ledger_file: str = typer.Option(
        "cash-ledger.csv",
        "--cash-ledger-path",
        help="Cash-ledger CSV filename under --input-dir. If --prefix is set, '<prefix>-' is prepended.",
    ),
    input_dir: str = typer.Option(
        os.path.join("data","input_data"),
        "--input-dir",
        help="Directory containing shared equity-data-<ticker>.pkl files (legacy underscore and older prefixed names also supported).",
    ),
    output_dir: str = typer.Option(
        os.path.join("data","output_data"),
        "--output-dir",
        help="Directory to write generated CSV outputs.",
    ),
    currency: str = typer.Option("USD", "--currency", help="Cash currency to use."),
    update_cash_ledger: bool = typer.Option(
        True,
        "--update-cash-ledger/--no-update-cash-ledger",
        help="Overwrite cash-ledger CSV with synced AUTO_TRADES rows and recomputed balances.",
    ),
    refresh_market_data: bool = typer.Option(
        True,
        "--refresh-market-data/--no-refresh-market-data",
        help="Call scripts/update_market_data.py for the current date before rebuilding outputs.",
    ),
    require_market_open: bool = typer.Option(
        False,
        "--require-market-open/--no-require-market-open",
        help="Strict mode: abort market-data refresh when US market is not in session hours (ET).",
    ),
):
    in_dir = (ROOT / input_dir).resolve() if not Path(input_dir).is_absolute() else Path(input_dir)
    out_dir = (ROOT / output_dir).resolve() if not Path(output_dir).is_absolute() else Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    trades_path = in_dir / _with_prefix_name(prefix, trades_file)
    cash_path = in_dir / _with_prefix_name(prefix, cash_ledger_file)

    if refresh_market_data:
        refresh_end_date = _latest_expected_market_close_date()
        if require_market_open and not _is_us_equity_market_open_now():
            typer.echo(
                "Market data refresh aborted: US market appears closed "
                "(weekday/session check in ET). Use --no-require-market-open to override.",
                err=True,
            )
            raise typer.Exit(code=1)
        refresh_date_str = refresh_end_date.isoformat()
        update_script = ROOT / "scripts" / "update_market_data.py"
        cmd = [
            sys.executable,
            str(update_script),
            "--start-date",
            refresh_date_str,
            "--end-date",
            refresh_date_str,
            "--portfolio-path",
            str(trades_path),
            "--output",
            str(in_dir),
            "--update",
        ]
        if str(prefix).strip():
            cmd.extend(["--prefix", str(prefix).strip()])
        typer.echo(
            "Refreshing market data via update_market_data.py "
            f"up to latest expected close date {refresh_date_str}"
        )
        subprocess.run(cmd, check=True)

    trades_df = pd.read_csv(trades_path)
    tickers = _active_symbols_from_trades(trades_df)
    if not tickers:
        raise typer.BadParameter("No active holdings found in the trades file.")
    typer.echo(f"Active holdings: {', '.join(tickers)}")

    # Filter trades to active holdings to match the available ticker pickle set.
    trades_active = trades_df[
        trades_df["EQUITY"].astype(str).str.strip().str.upper().isin(tickers)
    ].copy()

    prices_df = _load_close_prices_from_pickles(
        tickers=tickers, input_dir=in_dir, prefix=prefix
    )
    portfolio_daily_path = out_dir / _with_prefix_name(prefix, "portfolio-daily.csv")
    typer.echo(f"Reconstructing portfolio history -> {portfolio_daily_path}")
    portfolio_daily = reconstruct_portfolio_history(
        trades=trades_active,
        data=prices_df,
        output_file=str(portfolio_daily_path),
    )

    typer.echo("Syncing cash ledger with trade settlement rows")
    cash_ledger_synced = sync_cash_ledger_with_trades(
        cash_ledger=str(cash_path),
        trades=trades_active,
        currency=currency,
        output_file=str(cash_path) if update_cash_ledger else None,
    )

    cash_daily_path = out_dir / _with_prefix_name(prefix, "cash-daily.csv")
    typer.echo(f"Building daily cash balances -> {cash_daily_path}")
    cash_daily = compute_cash_balance_daily(
        cash_ledger=cash_ledger_synced,
        portfolio_daily=portfolio_daily,
        currency=currency,
        output_file=str(cash_daily_path),
    )

    portfolio_total_daily_path = out_dir / _with_prefix_name(
        prefix, "portfolio-total-daily.csv"
    )
    typer.echo(f"Building portfolio totals -> {portfolio_total_daily_path}")
    portfolio_total_daily = build_portfolio_total_daily(
        portfolio_daily=portfolio_daily,
        cash_daily=cash_daily,
        output_file=str(portfolio_total_daily_path),
    )

    performance_daily_path = out_dir / _with_prefix_name(prefix, "performance-daily.csv")
    typer.echo(f"Building performance summary -> {performance_daily_path}")
    performance_daily = build_performance_daily(
        portfolio_total_daily=portfolio_total_daily,
        output_file=str(performance_daily_path),
    )

    typer.echo("Done.")
    typer.echo(
        f"Rows: portfolio_daily={len(portfolio_daily)}, "
        f"cash_daily={len(cash_daily)}, "
        f"portfolio_total_daily={len(portfolio_total_daily)}, "
        f"performance_daily={len(performance_daily)}"
    )


if __name__ == "__main__":
    app()
