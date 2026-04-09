import os
import pickle
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd
import typer


app = typer.Typer(name="build_signal_dataset")

ROOT = Path(__file__).resolve().parent.parent


PREFERRED_COLUMN_ORDER = [
    "date",
    "symbol",
    "portfolio_id",
    "target_horizon_days",
    "bullishness",
    "confidence",
    "risk",
    "signal_score",
    "realized_forward_return",
    "benchmark_forward_return",
    "target_excess_return",
    "summary_reason",
]


def _safe_symbol(symbol: str) -> str:
    return "".join(c.lower() if c.isalnum() else "_" for c in symbol).strip("_")


def _load_env(symbol: str, input_dir: Path) -> Dict:
    env_path = input_dir / f"equity-data-{_safe_symbol(symbol)}.pkl"
    with env_path.open("rb") as f:
        return pickle.load(f)


def _build_benchmark_forward_return_map(
    env_data: Dict,
    horizon: int,
) -> Dict[str, Optional[float]]:
    dates = sorted(env_data.keys())
    out: Dict[str, Optional[float]] = {}
    for idx, cur_date in enumerate(dates):
        future_idx = idx + horizon
        if future_idx >= len(dates):
            out[cur_date.isoformat()] = None
            continue
        cur_row = env_data[cur_date].get("market_context", {}).get("benchmark", {})
        fut_row = env_data[dates[future_idx]].get("market_context", {}).get("benchmark", {})
        cur_close = cur_row.get("close")
        fut_close = fut_row.get("close")
        if cur_close in (None, 0) or fut_close is None:
            out[cur_date.isoformat()] = None
            continue
        out[cur_date.isoformat()] = (float(fut_close) - float(cur_close)) / float(cur_close)
    return out


def _build_stock_forward_return_map(
    env_data: Dict,
    symbol: str,
    horizon: int,
) -> Dict[str, Optional[float]]:
    dates = sorted(env_data.keys())
    out: Dict[str, Optional[float]] = {}
    for idx, cur_date in enumerate(dates):
        future_idx = idx + horizon
        if future_idx >= len(dates):
            out[cur_date.isoformat()] = None
            continue
        cur_close = env_data[cur_date].get("close", {}).get(symbol)
        fut_close = env_data[dates[future_idx]].get("close", {}).get(symbol)
        if cur_close in (None, 0) or fut_close is None:
            out[cur_date.isoformat()] = None
            continue
        out[cur_date.isoformat()] = (float(fut_close) - float(cur_close)) / float(cur_close)
    return out


@app.command()
def main(
    run_dir: Path = typer.Option(
        ROOT / "data" / "model" / "train",
        "--run-dir",
        help="Directory containing per-run agent folders with signal_history.csv files.",
    ),
    input_dir: Path = typer.Option(
        ROOT / "data" / "input_data",
        "--input-dir",
        help="Directory containing market-data pickles.",
    ),
    output_csv: Path = typer.Option(
        ROOT / "data" / "model" / "signal" / "signal_dataset.csv",
        "--output-csv",
        help="Output CSV path for the merged downstream-model dataset.",
    ),
) -> None:
    csv_paths = sorted(run_dir.glob("*-h*/agent_1/signal_history.csv"))
    if not csv_paths:
        raise typer.BadParameter(f"No signal_history.csv files found under {run_dir}")

    rows: List[pd.DataFrame] = []
    benchmark_cache: Dict[tuple[str, int], Dict[str, Optional[float]]] = {}
    stock_cache: Dict[tuple[str, int], Dict[str, Optional[float]]] = {}

    for csv_path in csv_paths:
        df = pd.read_csv(csv_path)
        if df.empty:
            continue
        symbol = str(df["symbol"].iloc[0]).strip().upper()
        horizon = int(df["target_horizon_days"].iloc[0])
        cache_key = (symbol, horizon)
        if cache_key not in benchmark_cache:
            env_data = _load_env(symbol=symbol, input_dir=input_dir)
            benchmark_cache[cache_key] = _build_benchmark_forward_return_map(
                env_data=env_data,
                horizon=horizon,
            )
            stock_cache[cache_key] = _build_stock_forward_return_map(
                env_data=env_data,
                symbol=symbol,
                horizon=horizon,
            )
        benchmark_map = benchmark_cache[cache_key]
        stock_map = stock_cache[cache_key]
        df["realized_forward_return"] = (
            pd.to_numeric(df["realized_forward_return"], errors="coerce")
            .fillna(df["date"].map(stock_map))
        )
        df["benchmark_forward_return"] = df["date"].map(benchmark_map)
        df["target_excess_return"] = (
            pd.to_numeric(df["realized_forward_return"], errors="coerce")
            - pd.to_numeric(df["benchmark_forward_return"], errors="coerce")
        )
        rows.append(df)

    if not rows:
        raise typer.BadParameter("No non-empty signal histories found to build dataset.")

    out_df = pd.concat(rows, ignore_index=True)
    ordered_columns = [col for col in PREFERRED_COLUMN_ORDER if col in out_df.columns]
    remaining_columns = [col for col in out_df.columns if col not in ordered_columns]
    out_df = out_df[ordered_columns + remaining_columns]
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(output_csv, index=False)
    typer.echo(f"Wrote dataset: {output_csv}")
    typer.echo(f"Rows: {len(out_df)}")


if __name__ == "__main__":
    app()
