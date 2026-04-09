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
        "volume": {ticker: float},
        "price": {ticker: float},
        "filing_k": {ticker: str} | {},
        "filing_q": {ticker: str} | {},
        "news": {ticker: List[str]},
        "market_context": {
            "benchmark": {...} | {},
            "vix": {...} | {},
        },
        "yahoo_meta": {...},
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
from zoneinfo import ZoneInfo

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
SEC_SEARCH_SIZE = "20"
DEFAULT_BENCHMARK_SYMBOL = "SPY"
DEFAULT_VIX_SYMBOL = "^VIX"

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


def fetch_yahoo_snapshot(symbol: str) -> Dict[str, Any]:
    """Fetch a compact Yahoo metadata snapshot for prompt building."""
    ticker = yf.Ticker(symbol)
    try:
        info = ticker.info or {}
    except Exception:
        info = {}

    keep_fields = [
        "shortName",
        "longName",
        "sector",
        "industry",
        "marketCap",
        "beta",
        "forwardPE",
        "trailingPE",
    ]
    snapshot: Dict[str, Any] = {}
    for key in keep_fields:
        value = info.get(key)
        if pd.isna(value):
            value = None
        snapshot[key] = value
    return snapshot


def fetch_market_context(
    benchmark_symbol: str,
    vix_symbol: str,
    start: str,
    end: str,
) -> Dict[str, Dict[date, Dict[str, float]]]:
    """Fetch benchmark and VIX OHLCV context from Yahoo Finance."""
    context: Dict[str, Dict[date, Dict[str, float]]] = {"benchmark": {}, "vix": {}}
    try:
        context["benchmark"] = fetch_prices(benchmark_symbol, start, end)
    except Exception as exc:
        typer.echo(
            f"Benchmark fetch failed for {benchmark_symbol}: {exc}. Continuing without benchmark context."
        )
    try:
        context["vix"] = fetch_prices(vix_symbol, start, end)
    except Exception as exc:
        typer.echo(
            f"VIX fetch failed for {vix_symbol}: {exc}. Continuing without VIX context."
        )
    return context

def _safe_symbol(symbol: str) -> str:
    return "".join([c.lower() if c.isalnum() else "_" for c in symbol]).strip("_")


def _normalise_prefix(prefix: str) -> str:
    prefix = (prefix or "").strip()
    return f"{prefix}-" if prefix else ""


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


def _previous_business_day(d: date) -> date:
    prev = d
    while True:
        prev = prev.fromordinal(prev.toordinal() - 1)
        if prev.weekday() < 5:
            return prev


def _latest_expected_market_close_date(now_et: Optional[datetime] = None) -> date:
    if now_et is None:
        now_et = datetime.now(ZoneInfo("America/New_York"))
    today_et = now_et.date()
    if today_et.weekday() >= 5:
        return _previous_business_day(today_et)
    if now_et.hour > 16 or (now_et.hour == 16 and now_et.minute >= 0):
        return today_et
    return _previous_business_day(today_et)


def load_portfolio_symbols(portfolio_path: str) -> List[Dict[str, Any]]:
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
        .replace({"BOUGHT": "BUY", "SOLD": "SELL", "TBD": "PAPER"})
    )
    df["QUANTITY"] = pd.to_numeric(df["QUANTITY"], errors="coerce")

    # Active held symbols from BUY/SELL net quantity.
    exec_df = df[df["ACTION"].isin(["BUY", "SELL"]) & df["QUANTITY"].notna()].copy()
    held_grouped = pd.DataFrame(columns=["EQUITY", "TYPE", "SIGNED_QTY"])
    if not exec_df.empty:
        exec_df["SIGNED_QTY"] = exec_df["QUANTITY"].where(exec_df["ACTION"] == "BUY", -exec_df["QUANTITY"])
        held_grouped = (
            exec_df.groupby(["EQUITY", "TYPE"], as_index=False)["SIGNED_QTY"].sum()
            .sort_values(["EQUITY", "TYPE"])
            .reset_index(drop=True)
        )
        held_grouped = held_grouped[held_grouped["SIGNED_QTY"] > 0]

    # Paper-candidate symbols (legacy TBD and current PAPER).
    paper_df = df[df["ACTION"] == "PAPER"].copy()
    paper_df = paper_df[paper_df["QUANTITY"].notna() & (paper_df["QUANTITY"] > 0)]

    holdings: List[Dict[str, Any]] = []
    seen: set[str] = set()

    for _, row in held_grouped.iterrows():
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
        seen.add(ticker)

    for _, row in paper_df.drop_duplicates(subset=["EQUITY"], keep="last").iterrows():
        ticker = str(row["EQUITY"])
        if ticker in seen:
            continue
        holding_type = str(row["TYPE"])
        asset_class = "equity" if holding_type == "STOCK" else "fund"
        holdings.append(
            {
                "ticker": ticker,
                "asset_class": asset_class,
                "type": holding_type,
                "quantity": float(row["QUANTITY"]),
            }
        )
        seen.add(ticker)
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


def _sec_search(symbol: str, form: str, token: str, start: date, end: date) -> List[Dict]:
    start_s = start.isoformat()
    end_s = end.isoformat()
    payload = {
        "query": {
            "query_string": {
                "query": (
                    f'ticker:{symbol} AND formType:"{form}" '
                    f"AND filedAt:[{start_s} TO {end_s}]"
                )
            }
        },
        "from": "0",
        "size": SEC_SEARCH_SIZE,
        "sort": [{"filedAt": {"order": "desc"}}],
    }
    with httpx.Client() as client:
        for attempt in range(3):
            resp = client.post(
                SEC_ENDPOINT.format(token=token), json=payload, timeout=50.0
            )
            if resp.status_code == 429:
                wait_s = 2 ** (attempt + 1)
                retry_after = resp.headers.get("retry-after")
                x_rate_remaining = (
                    resp.headers.get("x-ratelimit-remaining")
                    or resp.headers.get("x-rate-limit-remaining")
                )
                x_rate_reset = (
                    resp.headers.get("x-ratelimit-reset")
                    or resp.headers.get("x-rate-limit-reset")
                )
                req_id = (
                    resp.headers.get("x-request-id")
                    or resp.headers.get("x-amzn-requestid")
                )
                body_snippet = (resp.text or "").strip().replace("\n", " ")[:300]
                typer.echo(
                    f"SEC search rate-limited (429) for {symbol} {form}; "
                    f"retrying in {wait_s}s..."
                )
                typer.echo(
                    f"SEC search debug: attempt={attempt+1}/3 "
                    f"retry-after={retry_after} "
                    f"remaining={x_rate_remaining} reset={x_rate_reset} "
                    f"request_id={req_id} url={resp.request.url}"
                )
                if body_snippet:
                    typer.echo(f"SEC search response body (trimmed): {body_snippet}")
                time.sleep(wait_s)
                continue
            try:
                resp.raise_for_status()
            except httpx.HTTPStatusError as exc:
                req_id = (
                    resp.headers.get("x-request-id")
                    or resp.headers.get("x-amzn-requestid")
                )
                body_snippet = (resp.text or "").strip().replace("\n", " ")[:500]
                typer.echo(
                    f"SEC search failed for {symbol} {form}: {exc}. Skipping filings."
                )
                typer.echo(
                    f"SEC search debug: status={resp.status_code} "
                    f"request_id={req_id} url={resp.request.url}"
                )
                if body_snippet:
                    typer.echo(f"SEC search response body (trimmed): {body_snippet}")
                return []
            return resp.json().get("filings", [])
    typer.echo(f"SEC search exhausted retries for {symbol} {form}. Skipping filings.")
    return []


def _sec_extract(url: str, token: str, items: List[str]) -> Optional[str]:
    with httpx.Client() as client:
        for item in items:
            for attempt in range(3):
                resp = client.get(
                    SEC_EXTRACT_ENDPOINT.format(url=url, token=token, item=item),
                    timeout=30.0,
                )
                if resp.status_code == 429:
                    wait_s = 2 ** (attempt + 1)
                    retry_after = resp.headers.get("retry-after")
                    x_rate_remaining = (
                        resp.headers.get("x-ratelimit-remaining")
                        or resp.headers.get("x-rate-limit-remaining")
                    )
                    x_rate_reset = (
                        resp.headers.get("x-ratelimit-reset")
                        or resp.headers.get("x-rate-limit-reset")
                    )
                    req_id = (
                        resp.headers.get("x-request-id")
                        or resp.headers.get("x-amzn-requestid")
                    )
                    body_snippet = (resp.text or "").strip().replace("\n", " ")[:300]
                    typer.echo(
                        f"SEC extract rate-limited (429) for item={item}; "
                        f"retrying in {wait_s}s..."
                    )
                    typer.echo(
                        f"SEC extract debug: attempt={attempt+1}/3 "
                        f"retry-after={retry_after} "
                        f"remaining={x_rate_remaining} reset={x_rate_reset} "
                        f"request_id={req_id} url={resp.request.url}"
                    )
                    if body_snippet:
                        typer.echo(f"SEC extract response body (trimmed): {body_snippet}")
                    time.sleep(wait_s)
                    continue
                if resp.status_code == 200 and resp.text:
                    return resp.text
                req_id = (
                    resp.headers.get("x-request-id")
                    or resp.headers.get("x-amzn-requestid")
                )
                body_snippet = (resp.text or "").strip().replace("\n", " ")[:300]
                typer.echo(
                    f"SEC extract non-success status={resp.status_code} for item={item}; "
                    f"request_id={req_id} url={resp.request.url}"
                )
                if body_snippet:
                    typer.echo(f"SEC extract response body (trimmed): {body_snippet}")
                # non-200 and non-429 for this item, try next item
                break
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
        for filing in _sec_search(symbol, form, token, start, end):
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
    market_context: Dict[str, Dict[date, Dict[str, float]]],
    yahoo_meta: Dict[str, Any],
    benchmark_symbol: str,
    vix_symbol: str,
) -> Dict[date, Dict]:
    # restrict to trading days available in prices and within date window
    trading_days = sorted([d for d in prices if (d >= start and d <= end)])
    env: Dict[date, Dict] = {}
    for d in trading_days:
        price_row = prices[d]
        benchmark_row = market_context.get("benchmark", {}).get(d, {})
        vix_row = market_context.get("vix", {}).get(d, {})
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
            "market_context": {
                "benchmark": (
                    {
                        "symbol": benchmark_symbol,
                        "open": benchmark_row["open"],
                        "high": benchmark_row["high"],
                        "low": benchmark_row["low"],
                        "close": benchmark_row["close"],
                        "volume": benchmark_row["volume"],
                    }
                    if benchmark_row
                    else {}
                ),
                "vix": (
                    {
                        "symbol": vix_symbol,
                        "open": vix_row["open"],
                        "high": vix_row["high"],
                        "low": vix_row["low"],
                        "close": vix_row["close"],
                        "volume": vix_row["volume"],
                    }
                    if vix_row
                    else {}
                ),
            },
            "yahoo_meta": yahoo_meta,
        }
    return env


@app.command()
def main(
    symbol: Optional[str] = typer.Option(
        None, "--symbol", "-s", help="Ticker symbol, e.g., TSLA"
    ),
    start_time: Optional[str] = typer.Option(
        None,
        "--start-time",
        "--start-date",
        "-st",
        help="YYYY-MM-DD start date. Required unless --update is used.",
    ),
    end_time: Optional[str] = typer.Option(
        None,
        "--end-time",
        "--end-date",
        "-et",
        help="YYYY-MM-DD end date. Defaults to latest expected market close date when --update is used.",
    ),
    prefix: str = typer.Option(
        "",
        "--prefix",
        help="Optional filename prefix for portfolio-trades.csv lookup only. Market-data pickle filenames are shared (not prefixed).",
    ),
    output_dir: str = typer.Option(
        os.path.join("data", "input_data"),
        "--output",
        "-o",
        help="Path to write equity-data-{ticker}.pkl",
    ),
    benchmark_symbol: str = typer.Option(
        DEFAULT_BENCHMARK_SYMBOL,
        "--benchmark-symbol",
        help="Broad-market benchmark ticker from Yahoo Finance, e.g. SPY or ^GSPC.",
    ),
    vix_symbol: str = typer.Option(
        DEFAULT_VIX_SYMBOL,
        "--vix-symbol",
        help="Volatility index ticker from Yahoo Finance, default ^VIX.",
    ),
    update: bool = typer.Option(
        False,
        "--update",
        "-u",
        help="If true, merge new data into an existing equity_data_<ticker>.pkl instead of overwriting.",
    ),
    portfolio_file: Optional[str] = typer.Option(
        os.path.join("data", "input_data","{prefix}portfolio-trades.csv"),
        "--portfolio-file",
        "--portfolio-path",
        "-p",
        help="Optional portfolio-trades.csv path (alias: --portfolio-path). Default uses portfolio-trades.csv with {prefix} placeholder for optional filename prefix. Used when --symbol is not provided.",
    ),
):
    def _process_one_symbol(cur_symbol: str) -> None:
        safe_symbol = _safe_symbol(cur_symbol)
        # Market data is a shared cache by ticker across portfolios.
        output_path = os.path.join(output_dir, f"equity-data-{safe_symbol}.pkl")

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
                    return
            elif start_dt == date.min:
                raise typer.BadParameter(
                    f"--start-time is required for {cur_symbol} because --update was set "
                    "but no existing equity-data pickle was found."
                )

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
            return
        news = {}
        filings = {"filing_k": {}, "filing_q": {}}
        yahoo_meta = fetch_yahoo_snapshot(cur_symbol)
        typer.echo(f"Fetching market context for {cur_symbol}")
        market_context = fetch_market_context(
            benchmark_symbol=benchmark_symbol,
            vix_symbol=vix_symbol,
            start=fetch_start,
            end=fetch_end,
        )
        typer.echo(f"Fetching Alpaca news for {cur_symbol}")
        news = fetch_alpaca_news(cur_symbol, fetch_start_dt, fetch_end_dt)
        typer.echo(f"Fetching SEC filings for {cur_symbol}")
        filings = fetch_sec_filings(cur_symbol, fetch_start_dt, fetch_end_dt)
        env = build_env_data(
            cur_symbol,
            fetch_start_dt,
            fetch_end_dt,
            prices,
            news,
            filings,
            market_context,
            yahoo_meta,
            benchmark_symbol=benchmark_symbol,
            vix_symbol=vix_symbol,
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

    prefix = _normalise_prefix(prefix)
    if update:
        end_dt = (
            datetime.strptime(end_time, "%Y-%m-%d").date()
            if end_time
            else _latest_expected_market_close_date()
        )
        start_dt = (
            datetime.strptime(start_time, "%Y-%m-%d").date()
            if start_time
            else date.min
        )
    else:
        if not start_time:
            raise typer.BadParameter(
                "--start-time is required unless --update is provided."
            )
        if not end_time:
            raise typer.BadParameter(
                "--end-time is required unless --update is provided."
            )
        start_dt = datetime.strptime(start_time, "%Y-%m-%d").date()
        end_dt = datetime.strptime(end_time, "%Y-%m-%d").date()

    # Explicit --symbol takes precedence over portfolio-file mode.
    if symbol:
        _process_one_symbol(str(symbol).strip().upper())
        return

    if portfolio_file and output_dir:
        if portfolio_file.find("input_data") == -1:
            portfolio_path = os.path.join(output_dir, portfolio_file.format(prefix=prefix))
        else:
            portfolio_path = portfolio_file.format(prefix=prefix)
        holdings = load_portfolio_symbols(portfolio_path)
        if not holdings:
            typer.echo(
                f"No eligible symbols found in {portfolio_path}. "
                "Expected BUY/SELL holdings or PAPER/TBD candidates."
            )
            return
        for holding in holdings:
            cur_symbol = holding.get("ticker")
            if not cur_symbol:
                continue
            _process_one_symbol(str(cur_symbol).strip().upper())
        return

    if not symbol:
        raise typer.BadParameter("Missing option '--symbol' / '-s'.")


if __name__ == "__main__":
    app()
