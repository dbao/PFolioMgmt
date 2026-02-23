"""
One-shot data fetcher to build FinMem env_data.pkl for a single equity.

It pulls:
1) Prices via yfinance
2) News via Alpaca News API
3) 10-K / 10-Q filings via SEC API

Outputs a pickle at --output with the structure expected by puppy.environment.MarketEnvironment:
{
    date: {
        "open": {ticker: float},
        "high": {ticker: float},
        "low": {ticker: float},
        "close": {ticker: float},
        "filing_k": {ticker: str} | {},
        "filing_q": {ticker: str} | {},
        "news": {ticker: List[str]},
    },
    ...
}

Requirements:
- .env or environment vars: ALPACA_KEY, ALPACA_KEY_SECRET_KEY, SEC_KEY
- yfinance, httpx, pandas (already in project deps)
"""

import os
import sys
import pickle
import json
import httpx
import time
import yfinance as yf
import pandas as pd
import typer
import pathlib
from datetime import datetime, date, timedelta
from dotenv import load_dotenv
from typing import Dict, List, Optional, Any

ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

load_dotenv()

ALPACA_ENDPOINT = (
    "https://data.alpaca.markets/v1beta1/news?start={start}&end={end}&symbols={symbol}&limit=50"
)
ALPACA_PAGE_ENDPOINT = (
    "https://data.alpaca.markets/v1beta1/news?symbols={symbol}&limit=50&page_token={page}"
)
SEC_ENDPOINT = "https://api.sec-api.io?token={token}"
SEC_EXTRACT_ENDPOINT = (
    "https://api.sec-api.io/extractor?url={url}&token={token}&item={item}"
)
TEN_K_ITEMS = ["7"]
TEN_Q_ITEMS = ["part1item2"]

app = typer.Typer()


def daterange(start: date, end: date):
    cur = start
    while cur <= end:
        yield cur
        cur += timedelta(days=1)


def fetch_prices(symbol: str, start: str, end: str) -> Dict[date, Dict[str, float]]:
    # yfinance treats ``end`` as exclusive, but this script's CLI uses inclusive dates.
    try:
        end_exclusive = (
            datetime.strptime(end, "%Y-%m-%d").date() + timedelta(days=1)
        ).isoformat()
    except ValueError:
        end_exclusive = end
    df = yf.download(symbol, start=start, end=end_exclusive)
    if df.empty:
        raise ValueError(f"No price data returned for {symbol}")
    df = df.reset_index()
    df["Date"] = pd.to_datetime(df["Date"]).dt.date
    field_candidates = {
        "open": ["Open"],
        "high": ["High"],
        "low": ["Low"],
        "close": ["Adj Close", "Close"],
        "volume": ["Volume"],
    }
    field_series: Dict[str, pd.Series] = {}

    for out_field, candidates in field_candidates.items():
        selected = None
        if isinstance(df.columns, pd.MultiIndex):
            for col in candidates:
                key = (col, symbol)
                if key in df.columns:
                    selected = df[key]
                    break
        else:
            for col in candidates:
                if col in df.columns:
                    selected = df[col]
                    break
        if selected is None:
            raise KeyError(f"Required OHLCV field missing for {symbol}: {candidates}")
        field_series[out_field] = selected

    ohlcv_map: Dict[date, Dict[str, float]] = {}
    for idx, d in enumerate(df["Date"]):
        ohlcv_map[d] = {
            "open": float(field_series["open"].iloc[idx]),
            "high": float(field_series["high"].iloc[idx]),
            "low": float(field_series["low"].iloc[idx]),
            "close": float(field_series["close"].iloc[idx]),
            "volume": float(field_series["volume"].iloc[idx]),
        }
    return ohlcv_map


def _build_character_string(ticker: str, info: Dict[str, Any]) -> Optional[str]:
    name = info.get("shortName") or info.get("longName")
    sector = info.get("sector")
    industry = info.get("industry")
    summary = info.get("longBusinessSummary")
    if not (name or sector or industry or summary):
        return None
    parts = [f"{ticker} {name}".strip() if name else ticker]
    if sector:
        parts.append(sector)
    if industry:
        parts.append(industry)
    if summary:
        clean_summary = " ".join(summary.split())
        parts.append(clean_summary[:300])
    return " | ".join(parts)


# def update_portfolio_character_strings(portfolio_path: str) -> None:
#     with open(portfolio_path, "r", encoding="utf-8") as f:
#         portfolio = json.load(f)
#     for sub in portfolio.get("sub_portfolios", []):
#         for holding in sub.get("holdings", []):
#             ticker = holding.get("ticker")
#             if not ticker:
#                 holding["character_string"] = None
#                 continue
#             yf_ticker = ticker
#             if holding.get("asset_class", "").lower() == "crypto" and "-" not in ticker:
#                 yf_ticker = f"{ticker}-USD"
#             try:
#                 info = yf.Ticker(yf_ticker).info
#             except Exception:
#                 info = {}
#             holding["character_string"] = _build_character_string(ticker, info)
#     with open(portfolio_path, "w", encoding="utf-8") as f:
#         json.dump(portfolio, f, indent=2)


def _safe_symbol(symbol: str) -> str:
    return "".join([c.lower() if c.isalnum() else "_" for c in symbol]).strip("_")


def _latest_pickle_date(pkl_path: str) -> Optional[date]:
    """Return the latest date key found in an existing env-data pickle."""
    if not os.path.exists(pkl_path):
        return None
    try:
        with open(pkl_path, "rb") as f:
            existing = pickle.load(f)
    except Exception:
        return None
    if not isinstance(existing, dict) or not existing:
        return None
    valid_dates: List[date] = []
    for k in existing.keys():
        if isinstance(k, date):
            valid_dates.append(k)
        elif isinstance(k, datetime):
            valid_dates.append(k.date())
    if not valid_dates:
        return None
    return max(valid_dates)


def _load_portfolio_symbols(portfolio_path: str) -> List[Dict[str, Any]]:
    portfolio = pd.read_csv(portfolio_path)
    portfolio.columns = [str(col).strip().upper() for col in portfolio.columns]

    required_cols = {"EQUITY", "TYPE", "ACTION", "QUANTITY"}
    missing = sorted(required_cols - set(portfolio.columns))
    if missing:
        raise ValueError(
            "portfolio-trades.csv missing required columns: " + ", ".join(missing)
        )

    df = portfolio.copy(deep=True)
    df["EQUITY"] = df["EQUITY"].astype(str).str.strip().str.upper()
    df["TYPE"] = df["TYPE"].astype(str).str.strip().str.upper()
    df["ACTION"] = (
        df["ACTION"]
        .fillna("")
        .astype(str)
        .str.strip()
        .str.upper()
        .replace({"BOUGHT": "BUY", "SOLD": "SELL"})
    )
    df["QUANTITY"] = pd.to_numeric(df["QUANTITY"], errors="coerce")

    # Keep only valid buy/sell rows with parseable quantity.
    df = df[df["ACTION"].isin(["BUY", "SELL"])]
    df = df[df["QUANTITY"].notna()]
    if df.empty:
        return []

    df["SIGNED_QTY"] = df["QUANTITY"].where(df["ACTION"] == "BUY", -df["QUANTITY"])
    grouped = (
        df.groupby(["EQUITY", "TYPE"], as_index=False)["SIGNED_QTY"].sum()
        .sort_values(["EQUITY", "TYPE"])
        .reset_index(drop=True)
    )
    grouped = grouped[grouped["SIGNED_QTY"] > 0]

    holdings: List[Dict[str, Any]] = []
    for _, row in grouped.iterrows():
        ticker = str(row["EQUITY"])
        holding_type = str(row["TYPE"])
        asset_class = "equity" if holding_type == "STOCK" else "fund"
        holdings.append(
            {
                "ticker": ticker,
                "asset_class": asset_class,
                "type": holding_type,
                "quantity": float(row["SIGNED_QTY"]),
            }
        )
    return holdings


def fetch_alpaca_news(symbol: str, start: date, end: date) -> Dict[date, List[str]]:
    key = os.environ.get("ALPACA_KEY")
    secret = os.environ.get("ALPACA_KEY_SECRET_KEY")
    if not key or not secret:
        typer.echo("ALPACA_KEY/ALPACA_KEY_SECRET_KEY missing; skipping news.")
        return {}

    headers = {
        "Apca-Api-Key-Id": key,
        "Apca-Api-Secret-Key": secret,
    }
    news_by_date: Dict[date, List[str]] = {}

    # fetch by date window once; Alpaca will bound by start/end
    with httpx.Client() as client:
        url = ALPACA_ENDPOINT.format(
            start=start.strftime("%Y-%m-%d"),
            end=(end + timedelta(days=1)).strftime("%Y-%m-%d"),
            symbol=symbol,
        )
        page = None
        while True:
            cur_url = url if page is None else ALPACA_PAGE_ENDPOINT.format(symbol=symbol, page=page)
            resp = client.get(cur_url, headers=headers, timeout=30.0)
            if resp.status_code == 429:
                # Too many requests; back off and retry
                time.sleep(50)
                continue
            resp.raise_for_status()
            data = resp.json()
            for item in data.get("news", []):
                ts = item.get("created_at", "").rstrip("Z")
                if not ts:
                    continue
                dt = datetime.fromisoformat(ts).date()
                summary = item.get("summary") or item.get("headline") or ""
                if not summary:
                    continue
                news_by_date.setdefault(dt, []).append(summary)
            page = data.get("next_page_token")
            if not page:
                break
    return news_by_date


def _sec_search(symbol: str, form: str, token: str) -> List[Dict]:
    payload = {
        "query": {
            "query_string": {"query": f'ticker:{symbol} AND formType:"{form}"'}
        },
        "from": "0",
        "size": "50",
        "sort": [{"filedAt": {"order": "desc"}}],
    }
    with httpx.Client() as client:
        resp = client.post(SEC_ENDPOINT.format(token=token), json=payload, timeout=30.0)
        resp.raise_for_status()
        return resp.json().get("filings", [])


def _sec_extract(url: str, token: str, items: List[str]) -> Optional[str]:
    with httpx.Client() as client:
        for item in items:
            resp = client.get(
                SEC_EXTRACT_ENDPOINT.format(url=url, token=token, item=item),
                timeout=30.0,
            )
            if resp.status_code == 200 and resp.text:
                return resp.text
    return None


def fetch_sec_filings(
    symbol: str, start: date, end: date
) -> Dict[str, Dict[date, str]]:
    token = os.environ.get("SEC_KEY")
    if not token:
        typer.echo("SEC_KEY missing; skipping filings.")
        return {"filing_k": {}, "filing_q": {}}
    filings_k: Dict[date, Dict[str, str]] = {}
    filings_q: Dict[date, Dict[str, str]] = {}

    for form, bucket, items in [
        ("10-K", filings_k, TEN_K_ITEMS),
        ("10-Q", filings_q, TEN_Q_ITEMS),
    ]:
        for filing in _sec_search(symbol, form, token):
            filed_at = filing.get("filedAt")
            if not filed_at:
                continue
            filed_date = datetime.fromisoformat(filed_at.rstrip("Z")).date()
            if filed_date < start or filed_date > end:
                continue
            url = filing.get("linkToHtml") or filing.get("linkToFilingDetails")
            if not url:
                continue
            content = _sec_extract(url, token, items)
            if content:
                bucket[filed_date] = {symbol: content}
    return {"filing_k": filings_k, "filing_q": filings_q}


def build_env_data(
    symbol: str,
    start: date,
    end: date,
    prices: Dict[date, Dict[str, float]],
    news: Dict[date, List[str]],
    filings: Dict[str, Dict[date, Dict[str, str]]],
) -> Dict[date, Dict]:
    # restrict to trading days available in prices and within date window
    trading_days = sorted([d for d in prices if (d >= start and d <= end)])
    env: Dict[date, Dict] = {}
    for d in trading_days:
        price_row = prices[d]
        env[d] = {
            "open": {symbol: price_row["open"]},
            "high": {symbol: price_row["high"]},
            "low": {symbol: price_row["low"]},
            "close": {symbol: price_row["close"]},
            "volume": {symbol: price_row["volume"]},
            # Backward-compatible alias for downstream code expecting "price".
            "price": {symbol: price_row["close"]},
            "filing_k": filings["filing_k"].get(d, {}),
            "filing_q": filings["filing_q"].get(d, {}),
            "news": {symbol: news.get(d, [])},
        }
    return env


@app.command()
def main(
    symbol: Optional[str] = typer.Option(
        None, "--symbol", "-s", help="Ticker symbol, e.g., TSLA"
    ),
    start: str = typer.Option(..., "--start-date", "-st", help="YYYY-MM-DD start date"),
    end: str = typer.Option(..., "--end-date", "-et", help="YYYY-MM-DD end date"),
    output: str = typer.Option(
        "data/input_data/equity_data.pkl",
        "--output",
        "-o",
        help="Path to write equity_data.pkl",
    ),
    output_dir: Optional[str] = typer.Option(
        None,
        "--output-dir",
        help="Directory to write per-symbol equity_data_<symbol>.pkl files",
    ),
    update: bool = typer.Option(
        False,
        "--update",
        "-u",
        help="If true, merge new data into an existing equity_data.pkl instead of overwriting.",
    ),
    portfolio_path: Optional[str] = typer.Option(
        None,
        "--portfolio-path",
        "-p",
        help="Optional portfolio-trades.csv path to update character_string entries",
    ),
):
    start_dt = datetime.strptime(start, "%Y-%m-%d").date()
    end_dt = datetime.strptime(end, "%Y-%m-%d").date()
    if not output_dir:
        output_dir = "data/input_data"
    if portfolio_path and output_dir:
        holdings = _load_portfolio_symbols(portfolio_path)
        for holding in holdings:
            cur_symbol = holding.get("ticker")
            if not cur_symbol:
                continue
            safe_symbol = _safe_symbol(cur_symbol)
            output_path = os.path.join(output_dir, f"equity_data_{safe_symbol}.pkl")

            fetch_start_dt = start_dt
            fetch_end_dt = min(end_dt, date.today())
            if update:
                latest_dt = _latest_pickle_date(output_path)
                if latest_dt is not None:
                    fetch_start_dt = latest_dt + timedelta(days=1)
                    if fetch_start_dt > fetch_end_dt:
                        typer.echo(
                            f"{cur_symbol} already up to date (latest stored: {latest_dt})"
                        )
                        continue

            fetch_start = fetch_start_dt.strftime("%Y-%m-%d")
            fetch_end = fetch_end_dt.strftime("%Y-%m-%d")
            typer.echo(f"Fetching price for {cur_symbol} {fetch_start} to {fetch_end}")
            try:
                prices = fetch_prices(cur_symbol, fetch_start, fetch_end)
            except ValueError as exc:
                typer.echo(
                    f"Skipping {cur_symbol}: {exc}",
                    err=True,
                )
                continue
            news = {}
            filings = {"filing_k": {}, "filing_q": {}}
            if holding.get("asset_class", "").lower() == "equity":
                typer.echo(f"Fetching Alpaca news for {cur_symbol}")
                news = fetch_alpaca_news(cur_symbol, fetch_start_dt, fetch_end_dt)
                typer.echo(f"Fetching SEC filings for {cur_symbol}")
                filings = fetch_sec_filings(cur_symbol, fetch_start_dt, fetch_end_dt)
            env = build_env_data(
                cur_symbol, fetch_start_dt, fetch_end_dt, prices, news, filings
            )
            os.makedirs(output_dir, exist_ok=True)
            if update and os.path.exists(output_path):
                typer.echo(f"Updating existing {output_path}")
                with open(output_path, "rb") as f:
                    existing = pickle.load(f)
                existing.update(env)
                env = dict(sorted(existing.items()))
            with open(output_path, "wb") as f:
                pickle.dump(env, f)
            typer.echo(f"Saved equity data to {output_path}")
        # if str(portfolio_path).lower().endswith(".json"):
        #     typer.echo(f"Updating portfolio character_string in {portfolio_path}")
        #     update_portfolio_character_strings(portfolio_path)
        return

    if not symbol:
        raise typer.BadParameter("Missing option '--symbol' / '-s'.")

    # typer.echo(f"Fetching price for {symbol} {start} to {end}")
    # prices = fetch_prices(symbol, start, end)
    # typer.echo(f"Fetching Alpaca news for {symbol}")
    # news = fetch_alpaca_news(symbol, start_dt, end_dt)
    # typer.echo(f"Fetching SEC filings for {symbol}")
    # filings = fetch_sec_filings(symbol, start_dt, end_dt)
    # env = build_env_data(symbol, start_dt, end_dt, prices, news, filings)

    # os.makedirs(os.path.dirname(output), exist_ok=True)
    # if update and os.path.exists(output):
    #     typer.echo(f"Updating existing {output}")
    #     with open(output, "rb") as f:
    #         existing = pickle.load(f)
    #     existing.update(env)
    #     env = dict(sorted(existing.items()))
    # with open(output, "wb") as f:
    #     pickle.dump(env, f)
    # typer.echo(f"Saved env data to {output}")
    # if portfolio_path:
    #     typer.echo(f"Updating portfolio character_string in {portfolio_path}")
    #     update_portfolio_character_strings(portfolio_path)


if __name__ == "__main__":
    app()
