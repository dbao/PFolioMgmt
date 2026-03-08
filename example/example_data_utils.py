"""Helpers for loading example data from trade-ledger CSV + per-ticker pickle files."""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd

from finquant.portfolio import reconstruct_portfolio_history


def _normalise_actions(actions: pd.Series) -> pd.Series:
    return (
        actions.fillna("")
        .astype(str)
        .str.strip()
        .str.upper()
        .replace({"BOUGHT": "BUY", "SOLD": "SELL"})
    )


def _active_symbols_from_trades(trades_df: pd.DataFrame) -> List[str]:
    df = trades_df.copy(deep=True)
    df.columns = [str(col).strip().upper() for col in df.columns]
    required = {"EQUITY", "ACTION", "QUANTITY"}
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(
            "Trades CSV missing required columns: " + ", ".join(missing)
        )
    df["EQUITY"] = df["EQUITY"].astype(str).str.strip().str.upper()
    df["ACTION"] = _normalise_actions(df["ACTION"])
    df["QUANTITY"] = pd.to_numeric(df["QUANTITY"], errors="coerce")
    df = df[df["ACTION"].isin(["BUY", "SELL"]) & df["QUANTITY"].notna()]
    if df.empty:
        return []
    df["SIGNED_QTY"] = df["QUANTITY"].where(df["ACTION"] == "BUY", -df["QUANTITY"])
    net = df.groupby("EQUITY")["SIGNED_QTY"].sum()
    return sorted(net[net > 0].index.tolist())


def load_price_history_from_pickles(
    tickers: List[str],
    input_dir: Path,
    drop_incomplete_rows: bool = True,
    prefix: str = "",
) -> pd.DataFrame:
    """Load a wide close-price DataFrame from per-ticker env pickle files."""
    series_by_ticker: Dict[str, pd.Series] = {}
    prefix = str(prefix).strip()
    for ticker in tickers:
        candidate_names = [
            # current shared naming
            f"equity-data-{ticker.lower()}.pkl",
            # legacy shared naming
            f"equity_data_{ticker.lower()}.pkl",
        ]
        if prefix:
            # backward-compatible prefixed naming
            candidate_names.extend(
                [
                    f"{prefix}-equity-data-{ticker.lower()}.pkl",
                    f"{prefix}-equity_data_{ticker.lower()}.pkl",
                ]
            )
        pkl_path = next(
            (input_dir / name for name in candidate_names if (input_dir / name).exists()),
            None,
        )
        if pkl_path is None:
            raise FileNotFoundError(
                f"Missing pickle file for {ticker}. Tried: "
                + ", ".join(str(input_dir / name) for name in candidate_names)
            )
        with open(pkl_path, "rb") as f:
            data = pickle.load(f)
        rows: Dict[pd.Timestamp, float] = {}
        for dt, day in data.items():
            close_bucket = day.get("close", {}) or day.get("price", {})
            if ticker not in close_bucket:
                continue
            rows[pd.Timestamp(dt)] = float(close_bucket[ticker])
        if not rows:
            raise ValueError(f"No close-price rows found in {pkl_path}")
        s = pd.Series(rows, name=ticker).sort_index()
        series_by_ticker[ticker] = s

    df_data = pd.concat(series_by_ticker.values(), axis=1).sort_index()
    df_data.index.name = "Date"
    if drop_incomplete_rows:
        df_data = df_data.dropna()
    return df_data


def load_trade_ledger_example_data(
    root: Path | None = None,
    prefix: str = "",
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return ``(trades_df, df_pf, df_data)`` for the examples.

    - ``trades_df``: raw trade ledger from ``data/input_data/portfolio-trades.csv``
    - ``df_pf``: latest allocation snapshot derived from reconstructed daily history
    - ``df_data``: wide close-price dataframe from ``equity_data_<ticker>.pkl``
    """
    project_root = (root or Path(__file__).resolve().parent.parent).resolve()
    input_dir = project_root / "data" / "input_data"
    prefix = str(prefix).strip()
    trades_name = "portfolio-trades.csv"
    if prefix:
        trades_name = f"{prefix}-portfolio-trades.csv"
    trades_path = input_dir / trades_name
    if not trades_path.exists() and prefix:
        # Fallback to default shared sample name when prefixed file is absent.
        trades_path = input_dir / "portfolio-trades.csv"
    if not trades_path.exists():
        # Backward-compatible fallback for older sample data naming such as
        # "<prefix>-portfolio-trades.csv".
        matches = sorted(input_dir.glob("*-portfolio-trades.csv"))
        if matches:
            trades_path = matches[0]
    trades_df = pd.read_csv(trades_path)

    tickers = _active_symbols_from_trades(trades_df)
    if not tickers:
        raise ValueError("No active holdings found in trade ledger.")
    # Filter the trade ledger to the currently active holdings only. This keeps the
    # examples compatible with a directory of per-symbol pickles that only contains
    # active positions.
    trades_df = trades_df[
        trades_df["EQUITY"].astype(str).str.strip().str.upper().isin(tickers)
    ].copy()
    df_data = load_price_history_from_pickles(
        tickers=tickers, input_dir=input_dir, prefix=prefix
    )

    portfolio_daily = reconstruct_portfolio_history(trades=trades_df, data=df_data)
    latest_date = portfolio_daily["DATE"].max()
    latest = portfolio_daily.loc[portfolio_daily["DATE"] == latest_date, ["EQUITY", "WEIGHT"]]
    df_pf = (
        latest.rename(columns={"EQUITY": "Name", "WEIGHT": "Allocation"})
        .sort_values("Name")
        .reset_index(drop=True)
    )
    return trades_df, df_pf, df_data
