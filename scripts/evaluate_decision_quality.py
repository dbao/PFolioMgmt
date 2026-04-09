from pathlib import Path
from typing import Dict, List, Optional

import pickle
import re

import pandas as pd
import typer


app = typer.Typer(name="evaluate_decision_quality")

ROOT = Path(__file__).resolve().parent.parent


def _safe_symbol(symbol: str) -> str:
    return "".join(c.lower() if c.isalnum() else "_" for c in symbol).strip("_")


def _load_env(symbol: str, input_dir: Path) -> Dict:
    env_path = input_dir / f"equity-data-{_safe_symbol(symbol)}.pkl"
    with env_path.open("rb") as f:
        return pickle.load(f)


def _infer_horizon_from_log_name(path: Path) -> int:
    match = re.search(r"_h(\d+)_decision\.log$", path.name, flags=re.IGNORECASE)
    if match:
        return int(match.group(1))
    return 20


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


def _load_decision_dataset(run_dir: Path, input_dir: Path) -> pd.DataFrame:
    log_dir = ROOT / "data" / "logs"
    log_paths = sorted(log_dir.glob("*_decision.log"))
    if log_paths:
        parsed_rows: List[Dict[str, object]] = []
        block_pattern = re.compile(
            r"Date:\s*(?P<date>\d{4}-\d{2}-\d{2})\s*"
            r"Ticker:\s*(?P<ticker>[A-Z0-9._-]+)\s*"
            r"Decision:\s*(?P<decision>buy|sell|hold)\s*"
            r"(?:Signal Score:\s*(?P<signal_score>[^\n]+)\s*)?"
            r"(?:Predicted Excess Return:\s*(?P<predicted_excess_return>[^\n]+)\s*)?"
            r"Summary:\s*(?P<summary>.*?)(?=(?:\n-{20,}\n)|\Z)",
            flags=re.IGNORECASE | re.DOTALL,
        )
        for log_path in log_paths:
            horizon = _infer_horizon_from_log_name(log_path)
            text = log_path.read_text(encoding="utf-8", errors="ignore")
            dedup: Dict[tuple[str, int, str], Dict[str, object]] = {}
            for match in block_pattern.finditer(text):
                cur_date = match.group("date")
                symbol = str(match.group("ticker")).strip().upper()
                decision = str(match.group("decision")).strip().lower()
                summary = re.sub(r"\s+", " ", match.group("summary") or "").strip()
                signal_score = match.group("signal_score")
                predicted_excess_return = match.group("predicted_excess_return")
                row: Dict[str, object] = {
                    "date": cur_date,
                    "symbol": symbol,
                    "portfolio_id": "",
                    "target_horizon_days": horizon,
                    "investment_decision": decision,
                    "predicted_excess_return": pd.to_numeric(
                        pd.Series([predicted_excess_return]), errors="coerce"
                    ).iloc[0],
                    "signal_score": pd.to_numeric(
                        pd.Series([signal_score]), errors="coerce"
                    ).iloc[0],
                    "summary_reason": summary,
                    "policy_source": "decision_log",
                }
                dedup[(symbol, horizon, cur_date)] = row
            parsed_rows.extend(dedup.values())
        if parsed_rows:
            df = pd.DataFrame(parsed_rows)
            benchmark_cache: Dict[tuple[str, int], Dict[str, Optional[float]]] = {}
            stock_cache: Dict[tuple[str, int], Dict[str, Optional[float]]] = {}
            for cache_key in sorted(
                {
                    (str(row["symbol"]).strip().upper(), int(row["target_horizon_days"]))
                    for row in parsed_rows
                }
            ):
                symbol, horizon = cache_key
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
            realized_vals = []
            benchmark_vals = []
            for row in df.itertuples(index=False):
                cache_key = (str(row.symbol).strip().upper(), int(row.target_horizon_days))
                realized_vals.append(stock_cache[cache_key].get(str(row.date)))
                benchmark_vals.append(benchmark_cache[cache_key].get(str(row.date)))
            df["realized_forward_return"] = pd.to_numeric(pd.Series(realized_vals), errors="coerce")
            df["benchmark_forward_return"] = pd.to_numeric(pd.Series(benchmark_vals), errors="coerce")
            df["target_excess_return"] = (
                pd.to_numeric(df["realized_forward_return"], errors="coerce")
                - pd.to_numeric(df["benchmark_forward_return"], errors="coerce")
            )
            return df

    csv_paths = sorted(run_dir.glob("*-h*/agent_1/decision_history.csv"))
    if not csv_paths:
        raise typer.BadParameter(f"No decision_history.csv files found under {run_dir}")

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
        df["realized_forward_return"] = pd.to_numeric(df["date"].map(stock_map), errors="coerce")
        df["benchmark_forward_return"] = pd.to_numeric(df["date"].map(benchmark_map), errors="coerce")
        df["target_excess_return"] = (
            pd.to_numeric(df["realized_forward_return"], errors="coerce")
            - pd.to_numeric(df["benchmark_forward_return"], errors="coerce")
        )
        rows.append(df)

    if not rows:
        raise typer.BadParameter(f"No non-empty decision histories found under {run_dir}")

    return pd.concat(rows, ignore_index=True)


def _validate_decision_rows(df: pd.DataFrame, dataset_path: Path) -> pd.DataFrame:
    if "investment_decision" not in df.columns:
        raise typer.BadParameter(
            f"{dataset_path} does not contain an investment_decision column. "
            "Pass a decision_history.csv file or a run directory like data/model/test."
        )
    out = df.copy()
    out["investment_decision"] = (
        out["investment_decision"]
        .fillna("")
        .astype(str)
        .str.strip()
        .str.lower()
    )
    non_empty = out["investment_decision"].isin({"buy", "hold", "sell"})
    if not non_empty.any():
        raise typer.BadParameter(
            f"{dataset_path} contains no buy/hold/sell decisions. "
            "This usually means you passed a signal dataset instead of decision_history data. "
            "Use --dataset-csv data/model/test or a specific decision_history.csv file."
        )
    return out[non_empty].copy()


def _safe_mean(series: pd.Series) -> float:
    series = pd.to_numeric(series, errors="coerce").dropna()
    if series.empty:
        return float("nan")
    return float(series.mean())


def _safe_rate(mask: pd.Series) -> float:
    mask = mask.dropna()
    if mask.empty:
        return float("nan")
    return float(mask.mean())


def _fmt(value: float) -> str:
    if pd.isna(value):
        return ""
    return f"{value:.6f}"


def _print_key_value_blocks(rows: List[Dict[str, float | int | str]]) -> None:
    for row in rows:
        horizon = row.get("horizon")
        print(f"\n[h{horizon}]")
        for key, value in row.items():
            if key == "horizon":
                continue
            if isinstance(value, float):
                rendered = _fmt(value)
            else:
                rendered = str(value)
            print(f"{key:32} {rendered}")


def _evaluate_1d(cur: pd.DataFrame) -> Dict[str, float | int | str]:
    sell_df = cur[cur["investment_decision"] == "sell"].copy()
    hold_df = cur[cur["investment_decision"] == "hold"].copy()
    buy_df = cur[cur["investment_decision"] == "buy"].copy()

    sell_target = pd.to_numeric(sell_df["target_excess_return"], errors="coerce")
    hold_target = pd.to_numeric(hold_df["target_excess_return"], errors="coerce")
    buy_target = pd.to_numeric(buy_df["target_excess_return"], errors="coerce")

    return {
        "horizon": 1,
        "n": int(len(cur)),
        "buy_count": int(len(buy_df)),
        "hold_count": int(len(hold_df)),
        "sell_count": int(len(sell_df)),
        "avg_excess_return_after_sell": _safe_mean(sell_target),
        "avg_excess_return_after_hold": _safe_mean(hold_target),
        "avg_excess_return_after_buy": _safe_mean(buy_target),
        "sell_precision_negative": _safe_rate(sell_target < 0),
        "false_exit_rate_positive": _safe_rate(sell_target > 0),
        "hold_negative_rate": _safe_rate(hold_target < 0),
    }


def _evaluate_5d(cur: pd.DataFrame) -> Dict[str, float | int | str]:
    buy_df = cur[cur["investment_decision"] == "buy"].copy()
    hold_df = cur[cur["investment_decision"] == "hold"].copy()
    sell_df = cur[cur["investment_decision"] == "sell"].copy()

    buy_target = pd.to_numeric(buy_df["target_excess_return"], errors="coerce")
    hold_target = pd.to_numeric(hold_df["target_excess_return"], errors="coerce")
    sell_target = pd.to_numeric(sell_df["target_excess_return"], errors="coerce")

    avg_buy = _safe_mean(buy_target)
    avg_sell = _safe_mean(sell_target)

    return {
        "horizon": 5,
        "n": int(len(cur)),
        "buy_count": int(len(buy_df)),
        "hold_count": int(len(hold_df)),
        "sell_count": int(len(sell_df)),
        "avg_excess_return_after_buy": avg_buy,
        "avg_excess_return_after_hold": _safe_mean(hold_target),
        "avg_excess_return_after_sell": avg_sell,
        "buy_precision_positive": _safe_rate(buy_target > 0),
        "sell_precision_negative": _safe_rate(sell_target < 0),
        "buy_sell_spread": avg_buy - avg_sell if pd.notna(avg_buy) and pd.notna(avg_sell) else float("nan"),
    }


@app.command()
def main(
    dataset_csv: Path = typer.Option(
        ROOT / "data" / "model" / "test",
        "--dataset-csv",
        help="Decision-history CSV or directory containing per-run decision_history.csv files.",
    ),
    input_dir: Path = typer.Option(
        ROOT / "data" / "input_data",
        "--input-dir",
        help="Directory containing market-data pickles used to compute forward returns when --dataset-csv is a directory.",
    ),
    horizons: str = typer.Option(
        "1,5",
        "--horizons",
        help="Comma-separated horizons to evaluate. Supported: 1,5",
    ),
    output_csv: Optional[Path] = typer.Option(
        None,
        "--output-csv",
        help="Optional output CSV path for the summary metrics table.",
    ),
) -> None:
    if dataset_csv.is_dir():
        df = _load_decision_dataset(run_dir=dataset_csv, input_dir=input_dir)
    else:
        df = pd.read_csv(dataset_csv)
    if df.empty:
        raise typer.BadParameter(f"Empty dataset: {dataset_csv}")

    df = _validate_decision_rows(df=df, dataset_path=dataset_csv)
    df["target_horizon_days"] = pd.to_numeric(df["target_horizon_days"], errors="coerce")

    horizon_values: List[int] = []
    for part in str(horizons).split(","):
        part = part.strip()
        if part:
            horizon = int(part)
            if horizon not in {1, 5}:
                raise typer.BadParameter(
                    "evaluate_decision_quality.py supports only 1d and 5d. "
                    "20d should be evaluated with ranking/backtest logic, not discrete decision buckets."
                )
            horizon_values.append(horizon)
    horizon_values = sorted(set(horizon_values))

    rows: List[Dict[str, float | int | str]] = []
    for horizon in horizon_values:
        cur = df[df["target_horizon_days"] == horizon].copy()
        if cur.empty:
            continue
        decision_rows = cur[cur["investment_decision"].isin({"buy", "hold", "sell"})].copy()
        if decision_rows.empty:
            raise typer.BadParameter(
                f"No decision rows found for h{horizon}. "
                "This usually means you passed a signal dataset instead of decision_history data. "
                "Use --dataset-csv data/model/test or a specific decision_history.csv file."
            )
        if horizon == 1:
            rows.append(_evaluate_1d(decision_rows))
        elif horizon == 5:
            rows.append(_evaluate_5d(decision_rows))

    summary = pd.DataFrame(rows)
    if summary.empty:
        raise typer.BadParameter("No rows available for the requested horizons.")

    _print_key_value_blocks(rows)

    if output_csv is not None:
        output_csv.parent.mkdir(parents=True, exist_ok=True)
        summary.to_csv(output_csv, index=False)
        typer.echo(f"\nWrote metrics CSV: {output_csv}")


if __name__ == "__main__":
    app()
