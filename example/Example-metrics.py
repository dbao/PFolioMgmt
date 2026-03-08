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

from example.example_data_utils import load_price_history_from_pickles
from finquant.quants import sharpe_ratio
from finquant.returns import daily_returns, historical_mean_return


def _with_prefix_name(prefix: str, base_name: str) -> str:
    prefix = str(prefix).strip()
    return f"{prefix}-{base_name}" if prefix else base_name


def _max_drawdown(value_series: pd.Series) -> float:
    s = pd.to_numeric(value_series, errors="coerce").dropna()
    if s.empty:
        return np.nan
    wealth = s / float(s.iloc[0])
    peak = wealth.cummax()
    dd = wealth / peak - 1.0
    return float(dd.min())


def _metrics_from_value_series(value_series: pd.Series, freq: int = 252) -> Dict[str, float]:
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


def main(prefix: str, output_dir: str, input_dir: str, out_csv: str, freq: int) -> None:
    out_dir = (ROOT / output_dir).resolve() if not pathlib.Path(output_dir).is_absolute() else pathlib.Path(output_dir)
    in_dir = (ROOT / input_dir).resolve() if not pathlib.Path(input_dir).is_absolute() else pathlib.Path(input_dir)
    pf_daily, pf_total = _load_core_outputs(output_dir=out_dir, prefix=prefix)

    records = []
    tickers = sorted(pf_daily["EQUITY"].astype(str).str.upper().unique().tolist())
    for t in tickers:
        strategy, bh = _stock_strategy_vs_bh(pf_daily, t)
        if strategy.empty:
            continue
        s_metrics = _metrics_from_value_series(strategy, freq=freq)
        b_metrics = _metrics_from_value_series(bh, freq=freq)
        records.append({"Scope": "Stock", "Ticker": t, "Variant": "Strategy", **s_metrics})
        records.append({"Scope": "Stock", "Ticker": t, "Variant": "Buy&Hold", **b_metrics})

    pf_total = pf_total.sort_values("DATE")
    strategy_pf = pd.Series(
        pd.to_numeric(pf_total["TOTAL_VALUE"], errors="coerce").values,
        index=pd.to_datetime(pf_total["DATE"]),
        name="portfolio_strategy",
    ).dropna()
    bh_pf = _portfolio_buyhold_baseline(
        pf_daily=pf_daily, pf_total=pf_total, input_dir=in_dir, prefix=prefix
    )
    if not strategy_pf.empty:
        records.append(
            {
                "Scope": "Portfolio",
                "Ticker": "ALL",
                "Variant": "Strategy",
                **_metrics_from_value_series(strategy_pf, freq=freq),
            }
        )
    if not bh_pf.empty:
        records.append(
            {
                "Scope": "Portfolio",
                "Ticker": "ALL",
                "Variant": "Buy&Hold",
                **_metrics_from_value_series(bh_pf, freq=freq),
            }
        )

    df = pd.DataFrame(records)
    if df.empty:
        raise ValueError("No metrics rows generated. Check output/input files and date coverage.")

    output_path = pathlib.Path(out_csv)
    if not output_path.is_absolute():
        output_path = ROOT / output_path
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    print(df.to_string(index=False))
    print(f"\nSaved metrics CSV: {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=(
            "Compute Strategy vs Buy&Hold metrics per stock and for the overall portfolio "
            "from daily output files."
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
        "--out-csv",
        default="data/output_data/strategy-vs-buyhold-metrics.csv",
        help="Path to save computed metrics CSV.",
    )
    parser.add_argument("--freq", type=int, default=252, help="Trading days per year.")
    args = parser.parse_args()

    main(
        prefix=str(args.prefix).strip(),
        output_dir=args.output_dir,
        input_dir=args.input_dir,
        out_csv=args.out_csv,
        freq=int(args.freq),
    )
