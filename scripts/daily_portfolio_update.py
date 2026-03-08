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
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from datetime import date, datetime, time, timedelta
import subprocess
from zoneinfo import ZoneInfo
import os
import math

import pandas as pd
import typer

ROOT = Path(__file__).resolve().parent.parent
import sys

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

app = typer.Typer()


def _normalise_action_series(s: pd.Series) -> pd.Series:
    return (
        s.fillna("")
        .astype(str)
        .str.strip()
        .str.upper()
        .replace({"BOUGHT": "BUY", "SOLD": "SELL", "TBD": "PAPER"})
    )


def _import_portfolio_functions():
    from finquant.portfolio import (
        build_performance_daily,
        build_portfolio_total_daily,
        compute_cash_balance_daily,
        reconstruct_portfolio_history,
        sync_cash_ledger_with_trades,
    )

    return (
        build_performance_daily,
        build_portfolio_total_daily,
        compute_cash_balance_daily,
        reconstruct_portfolio_history,
        sync_cash_ledger_with_trades,
    )


def _active_symbols_from_trades(trades_df: pd.DataFrame) -> List[str]:
    df = trades_df.copy(deep=True)
    df.columns = [str(col).strip().upper() for col in df.columns.tolist()]
    required = {"EQUITY", "ACTION", "QUANTITY"}
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError("Trades CSV missing required columns: " + ", ".join(missing))
    df["EQUITY"] = df["EQUITY"].astype(str).str.strip().str.upper()
    df["ACTION"] = _normalise_action_series(df["ACTION"])
    df["QUANTITY"] = pd.to_numeric(df["QUANTITY"], errors="coerce")
    df = df[df["ACTION"].isin(["BUY", "SELL"]) & df["QUANTITY"].notna()]
    if df.empty:
        return []
    df["SIGNED_QTY"] = df["QUANTITY"].where(df["ACTION"] == "BUY", -df["QUANTITY"])
    net = df.groupby("EQUITY")["SIGNED_QTY"].sum()
    return sorted(net[net > 0].index.tolist())


def _normalise_trade_columns(trades_df: pd.DataFrame) -> pd.DataFrame:
    df = trades_df.copy(deep=True)
    df.columns = [str(col).strip().upper() for col in df.columns.tolist()]
    required = {"DATE", "EQUITY", "ACTION", "QUANTITY"}
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError("Trades CSV missing required columns: " + ", ".join(missing))
    df["DATE"] = pd.to_datetime(df["DATE"])
    df["EQUITY"] = df["EQUITY"].astype(str).str.strip().str.upper()
    df["ACTION"] = _normalise_action_series(df["ACTION"])
    df["QUANTITY"] = pd.to_numeric(df["QUANTITY"], errors="coerce")
    if "TX_PRICE" in df.columns:
        df["TX_PRICE"] = pd.to_numeric(df["TX_PRICE"], errors="coerce")
    else:
        df["TX_PRICE"] = pd.Series([math.nan] * len(df), index=df.index)
    return df


def _executed_trades_only(trades_df: pd.DataFrame) -> pd.DataFrame:
    df = _normalise_trade_columns(trades_df)
    return df[df["ACTION"].isin(["BUY", "SELL"]) & df["QUANTITY"].notna()].copy()


def _validate_paper_candidate_uniqueness(trades_df: pd.DataFrame) -> None:
    df = _normalise_trade_columns(trades_df)
    paper = df[df["ACTION"] == "PAPER"]
    if paper.empty:
        return
    dup = paper.groupby("EQUITY").size()
    bad = dup[dup > 1]
    if not bad.empty:
        raise ValueError(
            "Duplicate PAPER/TBD entries found for tickers: "
            + ", ".join([f"{k}({int(v)})" for k, v in bad.to_dict().items()])
        )


def _positions_from_executed(trades_df: pd.DataFrame) -> Dict[str, float]:
    df = _executed_trades_only(trades_df)
    if df.empty:
        return {}
    df["SIGNED_QTY"] = df["QUANTITY"].where(df["ACTION"] == "BUY", -df["QUANTITY"])
    net = df.groupby("EQUITY")["SIGNED_QTY"].sum()
    return {k: float(v) for k, v in net.items()}


def _parse_unit_size_map(unit_size_map_json: str) -> Dict[str, float]:
    raw = str(unit_size_map_json or "").strip()
    if not raw:
        return {}
    payload = json.loads(raw)
    if not isinstance(payload, dict):
        raise ValueError("--unit-size-map must be a JSON object, e.g. '{\"GOOG\": 5}'")
    out: Dict[str, float] = {}
    for k, v in payload.items():
        ticker = str(k).strip().upper()
        qty = float(v)
        if qty <= 0:
            raise ValueError(f"Unit size for {ticker} must be > 0")
        out[ticker] = qty
    return out


def _unit_size_for_ticker(ticker: str, unit_size: float, unit_size_map: Dict[str, float]) -> float:
    t = str(ticker).strip().upper()
    if t in unit_size_map:
        return float(unit_size_map[t])
    return float(unit_size)


def _state_dict_path(prefix: str, ticker: str) -> Path:
    ticker_slug = str(ticker).strip().lower()
    run_slug = _with_prefix_name(prefix, ticker_slug)
    return ROOT / "data" / "model" / "test" / run_slug / "agent_1" / "state_dict.pkl"


def _ticker_pickle_path(ticker: str, input_dir: Path, prefix: str = "") -> Optional[Path]:
    ticker_u = str(ticker).strip().upper()
    prefix_norm = str(prefix).strip()
    candidate_names = [
        f"equity-data-{ticker_u.lower()}.pkl",
        f"{prefix_norm}-equity-data-{ticker_u.lower()}.pkl" if prefix_norm else "",
        f"equity_data_{ticker_u.lower()}.pkl",
        f"{prefix_norm}-equity_data_{ticker_u.lower()}.pkl" if prefix_norm else "",
    ]
    candidate_names = [n for n in candidate_names if n]
    for name in candidate_names:
        p = input_dir / name
        if p.exists():
            return p
    return None


def _pickle_date_bounds(pkl_path: Path) -> Optional[Tuple[date, date]]:
    try:
        with open(pkl_path, "rb") as f:
            env = pickle.load(f)
    except Exception:
        return None
    if not isinstance(env, dict) or not env:
        return None
    dates: List[date] = []
    for k in env.keys():
        if isinstance(k, pd.Timestamp):
            dates.append(k.date())
        elif isinstance(k, datetime):
            dates.append(k.date())
        elif isinstance(k, date):
            dates.append(k)
        else:
            try:
                dates.append(pd.Timestamp(k).date())
            except Exception:
                continue
    if not dates:
        return None
    return min(dates), max(dates)


def _latest_market_data_date(
    ticker: str, input_dir: Path, prefix: str = ""
) -> Optional[date]:
    pkl_path = _ticker_pickle_path(ticker=ticker, input_dir=input_dir, prefix=prefix)
    if pkl_path is None:
        return None
    bounds = _pickle_date_bounds(pkl_path)
    if bounds is None:
        return None
    return bounds[1]


def _latest_decision_date(prefix: str, ticker: str) -> Optional[date]:
    p = _state_dict_path(prefix, ticker)
    latest: Optional[date] = None
    if p.exists():
        try:
            with open(p, "rb") as f:
                state = pickle.load(f)
        except Exception:
            state = None
        if isinstance(state, dict):
            rr = state.get("reflection_result_series_dict", {})
            if isinstance(rr, dict) and rr:
                for k, v in rr.items():
                    if not isinstance(v, dict):
                        continue
                    decision = str(v.get("investment_decision", "")).strip().lower()
                    if decision not in {"buy", "sell", "hold"}:
                        continue
                    if isinstance(k, pd.Timestamp):
                        d = k.date()
                    elif isinstance(k, datetime):
                        d = k.date()
                    elif isinstance(k, date):
                        d = k
                    else:
                        try:
                            d = pd.Timestamp(k).date()
                        except Exception:
                            continue
                    if latest is None or d > latest:
                        latest = d

    # Fallback path: if checkpoint pickle is unreadable in this runtime (e.g. optional deps),
    # use the decision log date so freshness checks and incremental start dates still work.
    log_path = ROOT / "data" / "logs" / f"{str(ticker).strip().upper()}_decision.log"
    if log_path.exists():
        try:
            text = log_path.read_text(encoding="utf-8", errors="ignore")
        except Exception:
            text = ""
        for m in re.finditer(r"\b(\d{4}-\d{2}-\d{2})\b", text):
            try:
                d = pd.Timestamp(m.group(1)).date()
            except Exception:
                continue
            if latest is None or d > latest:
                latest = d
    return latest


def _train_state_dict_candidates(prefix: str, ticker: str) -> List[Path]:
    ticker_slug = str(ticker).strip().lower()
    prefix_norm = str(prefix).strip()
    candidates: List[Path] = []
    if prefix_norm:
        candidates.append(
            ROOT
            / "data"
            / "model"
            / "train"
            / f"{prefix_norm}-{ticker_slug}"
            / "agent_1"
            / "state_dict.pkl"
        )
    candidates.append(
        ROOT
        / "data"
        / "model"
        / "train"
        / ticker_slug
        / "agent_1"
        / "state_dict.pkl"
    )
    return candidates


def _has_train_checkpoint(prefix: str, ticker: str) -> bool:
    return any(path.exists() for path in _train_state_dict_candidates(prefix, ticker))


def _decision_tickers_from_trades(trades_df: pd.DataFrame) -> List[str]:
    df = _normalise_trade_columns(trades_df)
    net = _positions_from_executed(df)
    held_tickers = [k for k, v in net.items() if v > 0]
    paper_tickers = (
        df[df["ACTION"] == "PAPER"]["EQUITY"].dropna().astype(str).str.strip().str.upper().tolist()
    )
    return sorted(set(held_tickers) | set(paper_tickers))


def _get_latest_decision(
    prefix: str, ticker: str, decision_date: date
) -> Optional[Tuple[str, str, date]]:
    p = _state_dict_path(prefix, ticker)
    try:
        if p.exists():
            with open(p, "rb") as f:
                state = pickle.load(f)
            if isinstance(state, dict):
                rr = state.get("reflection_result_series_dict", {})
                if isinstance(rr, dict) and rr:
                    parsed: List[Tuple[date, Dict[str, Any]]] = []
                    for k, v in rr.items():
                        if isinstance(k, pd.Timestamp):
                            dk = k.date()
                        elif isinstance(k, datetime):
                            dk = k.date()
                        elif isinstance(k, date):
                            dk = k
                        else:
                            try:
                                dk = pd.Timestamp(k).date()
                            except Exception:
                                continue
                        if dk <= decision_date and isinstance(v, dict):
                            parsed.append((dk, v))
                    if parsed:
                        parsed.sort(key=lambda x: x[0])
                        d, payload = parsed[-1]
                        decision = str(payload.get("investment_decision", "")).strip().lower()
                        reason = str(payload.get("summary_reason", "")).strip()
                        if decision in {"buy", "sell", "hold"}:
                            return (decision, reason, d)
    except Exception:
        pass

    # Fallback to decision log parsing when state_dict.pkl cannot be unpickled.
    series = _decision_series_from_log(ticker=ticker, decision_date=decision_date)
    if not series:
        return None
    d, decision, reason = series[-1]
    return (decision, reason, d)


def _decision_series_from_log(ticker: str, decision_date: date) -> List[Tuple[date, str, str]]:
    log_path = ROOT / "data" / "logs" / f"{str(ticker).strip().upper()}_decision.log"
    if not log_path.exists():
        return []
    try:
        text = log_path.read_text(encoding="utf-8", errors="ignore")
    except Exception:
        return []
    chunks = text.split("-" * 100)
    out: List[Tuple[date, str, str]] = []
    for chunk in chunks:
        m_date = re.search(r"^\s*Date:\s*(\d{4}-\d{2}-\d{2})\s*$", chunk, flags=re.MULTILINE)
        m_dec = re.search(r"^\s*Decision:\s*(buy|sell|hold)\s*$", chunk, flags=re.IGNORECASE | re.MULTILINE)
        if not (m_date and m_dec):
            continue
        try:
            d = pd.Timestamp(m_date.group(1)).date()
        except Exception:
            continue
        if d > decision_date:
            continue
        decision = str(m_dec.group(1)).strip().lower()
        reason = ""
        m_sum = re.search(
            r"^\s*Summary:\s*(.*?)\s*$",
            chunk,
            flags=re.IGNORECASE | re.DOTALL | re.MULTILINE,
        )
        if m_sum:
            reason = re.sub(r"\s+", " ", m_sum.group(1)).strip()
        out.append((d, decision, reason))
    out.sort(key=lambda x: x[0])
    # Deduplicate by date, keeping last occurrence in log.
    dedup: Dict[date, Tuple[date, str, str]] = {}
    for item in out:
        dedup[item[0]] = item
    return [dedup[d] for d in sorted(dedup.keys())]


def _get_decision_series(
    prefix: str, ticker: str, decision_date: date
) -> List[Tuple[date, str, str]]:
    p = _state_dict_path(prefix, ticker)
    try:
        if p.exists():
            with open(p, "rb") as f:
                state = pickle.load(f)
            if isinstance(state, dict):
                rr = state.get("reflection_result_series_dict", {})
                if isinstance(rr, dict) and rr:
                    parsed: List[Tuple[date, str, str]] = []
                    for k, v in rr.items():
                        if isinstance(k, pd.Timestamp):
                            dk = k.date()
                        elif isinstance(k, datetime):
                            dk = k.date()
                        elif isinstance(k, date):
                            dk = k
                        else:
                            try:
                                dk = pd.Timestamp(k).date()
                            except Exception:
                                continue
                        if dk > decision_date or not isinstance(v, dict):
                            continue
                        dec = str(v.get("investment_decision", "")).strip().lower()
                        reason = str(v.get("summary_reason", "")).strip()
                        if dec in {"buy", "sell", "hold"}:
                            parsed.append((dk, dec, reason))
                    parsed.sort(key=lambda x: x[0])
                    if parsed:
                        return parsed
    except Exception:
        pass

    return _decision_series_from_log(ticker=ticker, decision_date=decision_date)


def _latest_close_on_or_before(
    ticker: str, input_dir: Path, target_date: date, prefix: str = ""
) -> Optional[float]:
    ticker_u = str(ticker).strip().upper()
    prefix_norm = str(prefix).strip()
    candidate_names = [
        f"equity-data-{ticker_u.lower()}.pkl",
        f"{prefix_norm}-equity-data-{ticker_u.lower()}.pkl" if prefix_norm else "",
        f"equity_data_{ticker_u.lower()}.pkl",
        f"{prefix_norm}-equity_data_{ticker_u.lower()}.pkl" if prefix_norm else "",
    ]
    candidate_names = [n for n in candidate_names if n]
    pkl_path = next((input_dir / name for name in candidate_names if (input_dir / name).exists()), None)
    if pkl_path is None:
        return None
    with open(pkl_path, "rb") as f:
        env = pickle.load(f)
    best: Optional[Tuple[date, float]] = None
    for dt, day in env.items():
        if isinstance(dt, pd.Timestamp):
            d = dt.date()
        elif isinstance(dt, datetime):
            d = dt.date()
        elif isinstance(dt, date):
            d = dt
        else:
            try:
                d = pd.Timestamp(dt).date()
            except Exception:
                continue
        if d > target_date:
            continue
        close_bucket = day.get("close") or day.get("price") or {}
        if ticker_u not in close_bucket:
            continue
        val = float(close_bucket[ticker_u])
        if best is None or d > best[0]:
            best = (d, val)
    return None if best is None else best[1]


def _auto_row_exists(
    trades_df: pd.DataFrame,
    action_date: date,
    ticker: str,
    action: str,
    quantity: float,
) -> bool:
    df = _normalise_trade_columns(trades_df)
    if "SOURCE" not in df.columns:
        return False
    src = df["SOURCE"].fillna("").astype(str).str.strip().str.upper()
    q = pd.to_numeric(df["QUANTITY"], errors="coerce")
    d = pd.to_datetime(df["DATE"]).dt.date
    mask = (
        (src == "AUTO_PAPER")
        & (df["EQUITY"] == str(ticker).strip().upper())
        & (df["ACTION"] == str(action).strip().upper())
        & (d == action_date)
        & (q.fillna(-1.0).astype(float) == float(quantity))
    )
    return bool(mask.any())


def _check_cash_consistency_warning(
    cash_before: pd.DataFrame, cash_after: pd.DataFrame
) -> Optional[str]:
    """Warn-only consistency check between existing and regenerated cash ledger."""
    before = cash_before.copy(deep=True)
    after = cash_after.copy(deep=True)
    for df in [before, after]:
        df.columns = [str(c).strip().upper() for c in df.columns.tolist()]
        if "DATE" in df.columns:
            df["DATE"] = pd.to_datetime(df["DATE"]).dt.date
        if "EVENT" in df.columns:
            df["EVENT"] = df["EVENT"].astype(str).str.strip().str.upper()
        if "AMOUNT" in df.columns:
            df["AMOUNT"] = pd.to_numeric(df["AMOUNT"], errors="coerce").fillna(0.0)
        if "SOURCE" in df.columns:
            df["SOURCE"] = df["SOURCE"].astype(str).str.strip().str.upper()
    cols = [c for c in ["DATE", "EVENT", "AMOUNT", "SOURCE"] if c in before.columns and c in after.columns]
    if not cols:
        return "Cash consistency check skipped: missing comparable columns."
    before_cmp = before[cols].copy().sort_values(cols).reset_index(drop=True)
    after_cmp = after[cols].copy().sort_values(cols).reset_index(drop=True)
    if before_cmp.equals(after_cmp):
        return None
    return (
        "Cash ledger/trades inconsistency detected: regenerated cash ledger differs "
        "from current cash-ledger.csv (continuing with regenerated values)."
    )


def _apply_decisions(
    trades_df: pd.DataFrame,
    prefix: str,
    input_dir: Path,
    decision_date: date,
    currency: str,
    paper_trading: bool,
    unit_size: float,
    unit_size_map: Dict[str, float],
) -> Tuple[pd.DataFrame, List[str]]:
    (
        _build_performance_daily,
        _build_portfolio_total_daily,
        _compute_cash_balance_daily,
        _reconstruct_portfolio_history,
        sync_cash_ledger_with_trades,
    ) = _import_portfolio_functions()
    notes: List[str] = []
    df = _normalise_trade_columns(trades_df)
    _validate_paper_candidate_uniqueness(df)

    executed = _executed_trades_only(df)
    net = _positions_from_executed(df)
    held_tickers = sorted([k for k, v in net.items() if v > 0])
    paper_rows = df[df["ACTION"] == "PAPER"]
    paper_by_ticker = {
        str(row.EQUITY).strip().upper(): row.index
        for row in paper_rows.reset_index().itertuples(index=False)
    }
    decision_tickers = sorted(set(held_tickers) | set(paper_by_ticker.keys()))
    if not decision_tickers:
        return df, notes

    # cash available before applying today's paper actions
    cash_ledger_path = input_dir / _with_prefix_name(prefix, "cash-ledger.csv")
    cash_df = pd.read_csv(cash_ledger_path)
    if executed.empty:
        cash_norm = cash_df.copy(deep=True)
        cash_norm.columns = [str(c).strip().upper() for c in cash_norm.columns.tolist()]
        if "BALANCE_AFTER" in cash_norm.columns and pd.to_numeric(
            cash_norm["BALANCE_AFTER"], errors="coerce"
        ).notna().any():
            cash_available = float(
                pd.to_numeric(cash_norm["BALANCE_AFTER"], errors="coerce")
                .dropna()
                .iloc[-1]
            )
        elif "AMOUNT" in cash_norm.columns:
            cash_available = float(
                pd.to_numeric(cash_norm["AMOUNT"], errors="coerce").fillna(0.0).cumsum().iloc[-1]
            )
        else:
            cash_available = 0.0
    else:
        cash_sim = sync_cash_ledger_with_trades(
            cash_ledger=cash_df,
            trades=executed,
            currency=currency,
            output_file=None,
        )
        cash_available = float(
            pd.to_numeric(cash_sim["BALANCE_AFTER"], errors="coerce").dropna().iloc[-1]
        )

    for ticker in decision_tickers:
        pos_qty = float(net.get(ticker, 0.0))
        unit_qty = _unit_size_for_ticker(ticker, unit_size=unit_size, unit_size_map=unit_size_map)

        if paper_trading:
            decision_series = _get_decision_series(
                prefix=prefix, ticker=ticker, decision_date=decision_date
            )
            if not decision_series:
                notes.append(f"[WARN] {ticker}: no decision series found up to {decision_date}.")
                continue
            for d_used, decision, reason in decision_series:
                pos_qty = float(net.get(ticker, 0.0))
                if decision == "sell":
                    if pos_qty <= 0.0:
                        continue
                    sell_qty = min(float(unit_qty), float(pos_qty))
                    if _auto_row_exists(df, d_used, ticker, "SELL", sell_qty):
                        continue
                    px = _latest_close_on_or_before(
                        ticker=ticker, input_dir=input_dir, target_date=d_used, prefix=prefix
                    )
                    if px is None:
                        continue
                    new_row: Dict[str, Any] = {c: math.nan for c in df.columns}
                    last_type = (
                        executed.loc[executed["EQUITY"] == ticker, "TYPE"].dropna().astype(str).str.upper()
                    )
                    new_row.update(
                        {
                            "DATE": pd.Timestamp(d_used),
                            "EQUITY": ticker,
                            "TYPE": (last_type.iloc[-1] if not last_type.empty else "STOCK"),
                            "ACTION": "SELL",
                            "QUANTITY": float(sell_qty),
                            "TX_PRICE": float(px),
                            "SOURCE": "AUTO_PAPER",
                            "NOTE": f"Auto SELL from LLM ({d_used}): {reason}",
                        }
                    )
                    df = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)
                    cash_available += float(sell_qty) * float(px)
                    net[ticker] = float(net.get(ticker, 0.0)) - float(sell_qty)
                elif decision == "buy":
                    px = _latest_close_on_or_before(
                        ticker=ticker, input_dir=input_dir, target_date=d_used, prefix=prefix
                    )
                    if px is None:
                        continue
                    buy_qty = float(unit_qty)
                    if _auto_row_exists(df, d_used, ticker, "BUY", buy_qty):
                        continue
                    new_row = {c: math.nan for c in df.columns}
                    if ticker in paper_by_ticker and "TYPE" in df.columns:
                        row_type = str(df.loc[paper_by_ticker[ticker], "TYPE"]).strip().upper()
                    else:
                        last_type = (
                            executed.loc[executed["EQUITY"] == ticker, "TYPE"]
                            .dropna()
                            .astype(str)
                            .str.upper()
                        )
                        row_type = last_type.iloc[-1] if not last_type.empty else "STOCK"
                    new_row.update(
                        {
                            "DATE": pd.Timestamp(d_used),
                            "EQUITY": ticker,
                            "TYPE": row_type,
                            "ACTION": "BUY",
                            "QUANTITY": float(buy_qty),
                            "TX_PRICE": float(px),
                            "SOURCE": "AUTO_PAPER",
                            "NOTE": f"Auto BUY from LLM ({d_used}): {reason}",
                        }
                    )
                    df = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)
                    cash_available -= buy_qty * float(px)
                    net[ticker] = float(net.get(ticker, 0.0)) + buy_qty
            notes.append(
                f"[AUTO] {ticker}: replayed decisions through {decision_date} "
                f"(records considered: {len(decision_series)})."
            )
        else:
            decision_info = _get_latest_decision(prefix=prefix, ticker=ticker, decision_date=decision_date)
            if decision_info is None:
                notes.append(f"[WARN] {ticker}: no decision found up to {decision_date}.")
                continue
            decision, reason, d_used = decision_info
            if decision == "sell":
                if pos_qty <= 0.0:
                    notes.append(
                        f"[WARN] {ticker}: LLM recommends SELL ({d_used}) but holding is 0. Reason: {reason}"
                    )
                else:
                    sell_qty = min(float(unit_qty), float(pos_qty))
                    px = _latest_close_on_or_before(
                        ticker=ticker, input_dir=input_dir, target_date=decision_date, prefix=prefix
                    )
                    px_info = "price unavailable" if px is None else f"@ {px:.2f}"
                    notes.append(
                        f"[WARN] {ticker}: LLM recommends SELL -{sell_qty:g} ({d_used}) {px_info}. "
                        f"Holding={pos_qty:g}. Reason: {reason}"
                    )
                    if px is not None:
                        cash_available += sell_qty * float(px)
                        net[ticker] = float(net.get(ticker, 0.0)) - sell_qty
            if decision == "buy":
                px = _latest_close_on_or_before(
                    ticker=ticker, input_dir=input_dir, target_date=decision_date, prefix=prefix
                )
                if px is None:
                    notes.append(
                        f"[WARN] {ticker}: LLM recommends BUY +{unit_qty:g} ({d_used}) but close price is unavailable. Reason: {reason}"
                    )
                else:
                    required_cash = float(unit_qty) * float(px)
                    if cash_available >= required_cash:
                        notes.append(
                            f"[WARN] {ticker}: LLM recommends BUY +{unit_qty:g} ({d_used}) @ {px:.2f}. "
                            f"Cash OK ({cash_available:.2f} >= {required_cash:.2f}). Reason: {reason}"
                        )
                        cash_available -= required_cash
                        net[ticker] = float(net.get(ticker, 0.0)) + float(unit_qty)
                    else:
                        notes.append(
                            f"[WARN] {ticker}: LLM recommends BUY +{unit_qty:g} ({d_used}) @ {px:.2f}, "
                            f"but insufficient cash ({cash_available:.2f} < {required_cash:.2f}). Reason: {reason}"
                        )

    return df, notes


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

    prices = pd.concat(series_map.values(), axis=1, sort=False).sort_index()
    prices.index.name = "Date"
    # Do not globally dropna across tickers, otherwise a shorter-history ticker
    # truncates portfolio history for all tickers.
    #
    # However, some ticker pickles can have interior missing days even when the
    # ticker is actively held. Forward-fill those internal gaps so daily
    # reconstruction can proceed deterministically; leading NaNs (before the
    # first known close) are preserved.
    prices = prices.ffill()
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
    paper_trading: bool = typer.Option(
        False,
        "--paper-trading/--no-paper-trading",
        help="Auto-apply LLM BUY/SELL decisions to trades (idempotent AUTO_PAPER entries).",
    ),
    unit_size: float = typer.Option(
        1.0,
        "--unit-size",
        help="Default trade unit size in shares for BUY/SELL execution semantics.",
    ),
    unit_size_map: str = typer.Option(
        "",
        "--unit-size-map",
        help="Optional JSON map of per-ticker unit sizes, e.g. '{\"GOOG\": 5, \"DIS\": 2}'.",
    ),
    auto_run_llm_test: bool = typer.Option(
        True,
        "--auto-run-llm-test/--no-auto-run-llm-test",
        help="Auto-run missing test-mode LLM simulations when latest decision date is stale.",
    ),
    llm_profile: str = typer.Option(
        "ds",
        "--llm",
        help="LLM profile used when auto-running test-mode simulations (gpt, ds, gemini, tgi, etc.).",
    ),
    llm_config_path: str = typer.Option(
        os.path.join("data", "config", "base.toml"),
        "--config-path",
        help="Config path passed to llm_trading.py when auto-running test-mode simulations.",
    ),
    log_prompt: bool = typer.Option(
        False,
        "--log-prompt",
        help="Pass through to llm_trading.py when auto-running tests.",
    ),
):
    (
        build_performance_daily,
        build_portfolio_total_daily,
        compute_cash_balance_daily,
        reconstruct_portfolio_history,
        sync_cash_ledger_with_trades,
    ) = _import_portfolio_functions()

    in_dir = (ROOT / input_dir).resolve() if not Path(input_dir).is_absolute() else Path(input_dir)
    out_dir = (ROOT / output_dir).resolve() if not Path(output_dir).is_absolute() else Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    trades_path = in_dir / _with_prefix_name(prefix, trades_file)
    cash_path = in_dir / _with_prefix_name(prefix, cash_ledger_file)

    trades_df = pd.read_csv(trades_path)
    refresh_end_date = _latest_expected_market_close_date()
    refresh_date_str = refresh_end_date.isoformat()
    decision_tickers = _decision_tickers_from_trades(trades_df)
    if float(unit_size) <= 0:
        raise typer.BadParameter("--unit-size must be > 0")
    try:
        unit_size_by_ticker = _parse_unit_size_map(unit_size_map)
    except Exception as exc:
        raise typer.BadParameter(str(exc)) from exc

    if not decision_tickers:
        raise typer.BadParameter("No holdings/PAPER tickers found in the trades file.")

    stale_market = [
        t
        for t in decision_tickers
        if (_latest_market_data_date(t, in_dir, prefix=prefix) or date.min) < refresh_end_date
    ]
    if stale_market:
        update_script = ROOT / "scripts" / "update_market_data.py"
        typer.echo(
            "Refreshing market data via update_market_data.py "
            f"up to latest expected close date {refresh_date_str} "
            f"for stale tickers: {', '.join(stale_market)}"
        )
        for ticker in stale_market:
            cmd = [
                sys.executable,
                str(update_script),
                "--symbol",
                str(ticker),
                "--start-date",
                refresh_date_str,
                "--end-date",
                refresh_date_str,
                "--output",
                str(in_dir),
                "--update",
            ]
            try:
                subprocess.run(cmd, check=True)
            except subprocess.CalledProcessError as exc:
                typer.echo(
                    f"[WARN] {ticker}: market data refresh failed "
                    f"(exit {exc.returncode}); continuing.",
                    err=True,
                )
    else:
        typer.echo(
            f"Market data already up-to-date for {refresh_date_str}; skipping refresh."
        )

    stale_decisions = [
        t
        for t in decision_tickers
        if (_latest_decision_date(prefix=str(prefix).strip(), ticker=t) or date.min)
        < refresh_end_date
    ]
    if stale_decisions:
        if auto_run_llm_test:
            llm_script = ROOT / "scripts" / "llm_trading.py"
            typer.echo(
                "Running missing LLM test simulations for: " + ", ".join(stale_decisions)
            )
            for ticker in stale_decisions:
                latest_decision_for_ticker = _latest_decision_date(
                    prefix=str(prefix).strip(), ticker=ticker
                )
                if not _has_train_checkpoint(prefix=str(prefix).strip(), ticker=ticker):
                    searched = ", ".join(
                        str(p) for p in _train_state_dict_candidates(str(prefix).strip(), ticker)
                    )
                    typer.echo(
                        f"[WARN] {ticker}: no train checkpoint found. "
                        "Run training first, then rerun daily update. "
                        f"Searched: {searched}",
                        err=True,
                    )
                    continue
                pkl_path = _ticker_pickle_path(ticker=ticker, input_dir=in_dir, prefix=prefix)
                if pkl_path is None:
                    typer.echo(
                        f"[WARN] {ticker}: market-data pickle not found; skipping auto LLM test.",
                        err=True,
                    )
                    continue
                bounds = _pickle_date_bounds(pkl_path)
                if bounds is None:
                    typer.echo(
                        f"[WARN] {ticker}: cannot read market-data date bounds; skipping auto LLM test.",
                        err=True,
                    )
                    continue
                market_start, market_end = bounds
                auto_start_date = market_start
                if latest_decision_for_ticker is not None:
                    auto_start_date = latest_decision_for_ticker + timedelta(days=1)
                    if auto_start_date < market_start:
                        auto_start_date = market_start
                if auto_start_date > refresh_end_date:
                    typer.echo(
                        f"[INFO] {ticker}: computed test window is empty "
                        f"({auto_start_date} > {refresh_end_date}); skipping.",
                    )
                    continue
                if market_start > refresh_end_date:
                    typer.echo(
                        f"[WARN] {ticker}: market data starts at {market_start}, "
                        f"which is after target date {refresh_end_date}; skipping auto LLM test.",
                        err=True,
                    )
                    continue
                if market_end < auto_start_date:
                    typer.echo(
                        f"[WARN] {ticker}: market data ends at {market_end}, "
                        f"before computed start {auto_start_date}; skipping auto LLM test.",
                        err=True,
                    )
                    continue
                auto_start = auto_start_date.isoformat()
                llm_cmd = [
                    sys.executable,
                    str(llm_script),
                    "sim",
                    "--prefix",
                    str(prefix).strip(),
                    "--config-path",
                    str(llm_config_path),
                    "--run-model",
                    "test",
                    "--ticker",
                    str(ticker),
                    "--start-time",
                    auto_start,
                    "--end-time",
                    refresh_date_str,
                    "--llm",
                    str(llm_profile),
                ]
                if log_prompt:
                    llm_cmd.append("--log-prompt")
                typer.echo(
                    f"[LLM-TEST] {ticker}: {auto_start} -> {refresh_date_str} ({llm_profile})"
                )
                try:
                    subprocess.run(llm_cmd, check=True)
                except subprocess.CalledProcessError as exc:
                    typer.echo(
                        f"[WARN] {ticker}: auto LLM test failed (exit {exc.returncode}); "
                        "continuing with existing decisions.",
                        err=True,
                    )
        else:
            typer.echo(
                "[WARN] LLM decisions are stale for: "
                + ", ".join(stale_decisions)
                + " (auto-run disabled)."
            )
    else:
        typer.echo(
            f"LLM decisions already up-to-date for {refresh_date_str}; skipping LLM test."
        )

    decision_date = refresh_end_date
    trades_df, decision_notes = _apply_decisions(
        trades_df=trades_df,
        prefix=str(prefix).strip(),
        input_dir=in_dir,
        decision_date=decision_date,
        currency=currency,
        paper_trading=paper_trading,
        unit_size=float(unit_size),
        unit_size_map=unit_size_by_ticker,
    )
    for msg in decision_notes:
        typer.echo(msg)

    # Persist mutated trades in paper mode.
    if paper_trading and decision_notes:
        to_write = trades_df.copy(deep=True)
        if "DATE" in to_write.columns:
            to_write["DATE"] = pd.to_datetime(to_write["DATE"]).dt.date
        to_write.to_csv(trades_path, index=False)
        typer.echo(f"Updated trades ledger -> {trades_path}")

    executed_trades = _executed_trades_only(trades_df)
    tickers = _active_symbols_from_trades(executed_trades)
    if not tickers:
        raise typer.BadParameter("No active holdings found in the trades file.")
    typer.echo(f"Active holdings: {', '.join(tickers)}")

    # Filter executed trades to active holdings (PAPER/TBD candidates excluded by design).
    trades_active = executed_trades[
        executed_trades["EQUITY"].astype(str).str.strip().str.upper().isin(tickers)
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

    cash_before = pd.read_csv(cash_path)
    cash_after_preview = sync_cash_ledger_with_trades(
        cash_ledger=cash_before,
        trades=trades_active,
        currency=currency,
        output_file=None,
    )
    cash_warn = _check_cash_consistency_warning(cash_before=cash_before, cash_after=cash_after_preview)
    if cash_warn:
        typer.echo(f"[WARN] {cash_warn}")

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
