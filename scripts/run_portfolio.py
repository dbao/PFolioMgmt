import os
import pickle
import re
import sys
from datetime import date, datetime
from pathlib import Path
from typing import List, Optional, Set, Tuple

import pandas as pd
import typer

from llm_trading import sim_func

app = typer.Typer(name="run_portfolio")

ROOT = Path(__file__).resolve().parent.parent


def _normalise_actions(s: pd.Series) -> pd.Series:
    return (
        s.fillna("")
        .astype(str)
        .str.strip()
        .str.upper()
        .replace({"BOUGHT": "BUY", "SOLD": "SELL", "TBD": "PAPER"})
    )


def _load_tickers_for_sim(portfolio_path: str) -> List[str]:
    df = pd.read_csv(portfolio_path)
    df.columns = [str(c).strip().upper() for c in df.columns.tolist()]
    required = {"EQUITY", "ACTION", "QUANTITY"}
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError("portfolio-trades.csv missing required columns: " + ", ".join(missing))

    d = df.copy(deep=True)
    d["EQUITY"] = d["EQUITY"].astype(str).str.strip().str.upper()
    d["ACTION"] = _normalise_actions(d["ACTION"])
    d["QUANTITY"] = pd.to_numeric(d["QUANTITY"], errors="coerce")

    # Active holdings from BUY/SELL net quantity.
    ex = d[d["ACTION"].isin(["BUY", "SELL"]) & d["QUANTITY"].notna()].copy()
    active: Set[str] = set()
    if not ex.empty:
        ex["SIGNED_QTY"] = ex["QUANTITY"].where(ex["ACTION"] == "BUY", -ex["QUANTITY"])
        net = ex.groupby("EQUITY")["SIGNED_QTY"].sum()
        active = set(net[net > 0].index.tolist())

    # Include all PAPER candidates so train/test can evaluate potential entries.
    paper = set(
        d[d["ACTION"] == "PAPER"]["EQUITY"]
        .dropna()
        .astype(str)
        .str.strip()
        .str.upper()
        .tolist()
    )

    tickers = sorted(active | paper)
    return tickers


def _state_dict_date_bounds(state_dict_path: Path) -> Optional[Tuple[date, date]]:
    if not state_dict_path.exists():
        return None
    root_s = str(ROOT)
    added_root = False
    try:
        if root_s not in sys.path:
            sys.path.insert(0, root_s)
            added_root = True
        with open(state_dict_path, "rb") as f:
            state = pickle.load(f)
    except Exception:
        return None
    finally:
        if added_root:
            try:
                sys.path.remove(root_s)
            except ValueError:
                pass
    if not isinstance(state, dict):
        return None
    rr = state.get("reflection_result_series_dict", {})
    if not isinstance(rr, dict) or not rr:
        return None
    ds: List[date] = []
    for k, v in rr.items():
        if not isinstance(v, dict):
            continue
        dec = str(v.get("investment_decision", "")).strip().lower()
        if dec not in {"buy", "sell", "hold"}:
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
        ds.append(d)
    if not ds:
        return None
    return (min(ds), max(ds))


def _decision_log_date_bounds(ticker: str) -> Optional[Tuple[date, date]]:
    log_path = ROOT / "data" / "logs" / f"{str(ticker).strip().upper()}_decision.log"
    if not log_path.exists():
        return None
    try:
        text = log_path.read_text(encoding="utf-8", errors="ignore")
    except Exception:
        return None
    ds: List[date] = []
    for m in re.finditer(r"\b(\d{4}-\d{2}-\d{2})\b", text):
        try:
            ds.append(pd.Timestamp(m.group(1)).date())
        except Exception:
            continue
    if not ds:
        return None
    return (min(ds), max(ds))


def _run_log_date_bounds(ticker: str) -> Optional[Tuple[date, date]]:
    log_path = ROOT / "data" / "logs" / f"{str(ticker).strip().upper()}_run.log"
    if not log_path.exists():
        return None
    try:
        text = log_path.read_text(encoding="utf-8", errors="ignore")
    except Exception:
        return None
    ds: List[date] = []
    for m in re.finditer(r"\bDate\s+(\d{4}-\d{2}-\d{2})\b", text):
        try:
            ds.append(pd.Timestamp(m.group(1)).date())
        except Exception:
            continue
    if not ds:
        return None
    lo, hi = min(ds), max(ds)

    # In current logs the final iteration is often logged as "Date None" after
    # the last valid market day. If present, infer one-step completion from env data.
    if re.search(r"\bDate\s+None\b", text):
        env_path = ROOT / "data" / "input_data" / f"equity-data-{str(ticker).strip().lower()}.pkl"
        try:
            with open(env_path, "rb") as f:
                env = pickle.load(f)
            if isinstance(env, dict):
                market_days = sorted(
                    pd.Timestamp(k).date()
                    for k in env.keys()
                    if pd.Timestamp(k).date() >= lo
                )
                for d in market_days:
                    if d > hi:
                        hi = d
                        break
        except Exception:
            pass

    return (lo, hi)


def _effective_request_bounds(ticker: str, start: date, end: date) -> Tuple[date, date]:
    """
    Convert requested calendar dates into actual market-data dates available
    for the ticker in the requested range.
    """
    env_path = ROOT / "data" / "input_data" / f"equity-data-{str(ticker).strip().lower()}.pkl"
    if not env_path.exists():
        return (start, end)
    try:
        with open(env_path, "rb") as f:
            env = pickle.load(f)
    except Exception:
        return (start, end)
    if not isinstance(env, dict):
        return (start, end)
    in_range: List[date] = []
    for k in env.keys():
        try:
            kd = pd.Timestamp(k).date()
        except Exception:
            continue
        if start <= kd <= end:
            in_range.append(kd)
    if not in_range:
        return (start, end)
    return (min(in_range), max(in_range))


def _merged_bounds(cands: List[Optional[Tuple[date, date]]]) -> Optional[Tuple[date, date]]:
    vals = [c for c in cands if c is not None]
    if not vals:
        return None
    return (min(v[0] for v in vals), max(v[1] for v in vals))


def _existing_result_bounds(prefix: str, ticker: str, run_mode: str) -> Optional[Tuple[date, date]]:
    slug = f"{prefix}-{ticker.lower()}" if prefix else ticker.lower()
    base = ROOT / "data" / "model" / run_mode
    result_sd = base / slug / "agent_1" / "state_dict.pkl"
    ckpt_sd = base / "checkpoint" / slug / "agent_1" / "state_dict.pkl"
    return _merged_bounds(
        [
            _state_dict_date_bounds(result_sd),
            _state_dict_date_bounds(ckpt_sd),
            _decision_log_date_bounds(ticker),
            _run_log_date_bounds(ticker),
        ]
    )


def _covers_range(bounds: Optional[Tuple[date, date]], start: date, end: date) -> bool:
    if bounds is None:
        return False
    return bounds[0] <= start and bounds[1] >= end

@app.command()
def main(
    prefix: str = typer.Option(
        "",
        "--prefix",
        help="Optional filename prefix for generated outputs (dash naming is used).",
    ),
    portfolio_path: str = typer.Option(
        os.path.join("data", "input_data", "{prefix}portfolio-trades.csv"),
        "--portfolio-path",
        help="Portfolio trades CSV path. If the path contains '{prefix}', it will be replaced with '<prefix>-' when --prefix is set.",
    ),
    start_time: str = typer.Option(
        "2025-08-16",
        "--start-time",
        help="Start time YYYY-MM-DD",
    ),
    end_time: str = typer.Option(
        "2025-10-04",
        "--end-time",
        help="End time YYYY-MM-DD",
    ),
    config_path: str = typer.Option(
        os.path.join("data","config", "base.toml"),
        "--config-path",
        help="Base config path, optional",
    ),
    run_mode: str = typer.Option(
        "test",
        "--run-model",
        help="Run mode: train or test",
    ),
    llm_profile: str = typer.Option(
        "ds",
        "--llm",
        help="LLM profile: gpt, ds, gemini, tgi, etc.",
    ),
    log_prompt: bool = typer.Option(
        False,
        "--log-prompt",
        help="Whether to log prompts to a file for later analysis (default: False)",
    ),
):

    prefix_value = (prefix or "").strip()
    file_prefix = f"{prefix_value}-" if prefix_value else ""
    portfolio_path = portfolio_path.format(prefix=file_prefix)

    tickers = _load_tickers_for_sim(portfolio_path)
    if not tickers:
        raise typer.BadParameter("No tickers found in portfolio file.")

    run_mode_norm = str(run_mode).strip().lower()
    if run_mode_norm not in {"train", "test"}:
        raise typer.BadParameter("--run-model must be 'train' or 'test'")
    start_d = pd.Timestamp(start_time).date()
    end_d = pd.Timestamp(end_time).date()
    if start_d > end_d:
        raise typer.BadParameter("start_time must be <= end_time")

    for ticker in tickers:
        eff_start_d, eff_end_d = _effective_request_bounds(ticker=ticker, start=start_d, end=end_d)
        bounds = _existing_result_bounds(prefix=prefix_value, ticker=ticker, run_mode=run_mode_norm)
        if _covers_range(bounds, eff_start_d, eff_end_d):
            typer.echo(
                f"[SKIP] {ticker}: existing {run_mode_norm} results already cover "
                f"{eff_start_d}..{eff_end_d} (found {bounds[0]}..{bounds[1]})."
            )
            continue
        sim_func(
            prefix=prefix_value,
            ticker=ticker,
            start_time=start_time,
            end_time=end_time,
            config_path=config_path,
            run_mode=run_mode_norm,
            llm_profile=llm_profile,
            log_prompt=log_prompt,
        )

if __name__ == "__main__":
    app()
