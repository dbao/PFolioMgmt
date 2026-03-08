import importlib.util
import pickle
import sys
from pathlib import Path
from types import ModuleType
from datetime import datetime
from zoneinfo import ZoneInfo

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = PROJECT_ROOT / "scripts"


def _load_script_module(name: str, rel_path: str):
    script_path = PROJECT_ROOT / rel_path
    spec = importlib.util.spec_from_file_location(name, script_path)
    module = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_prefix_helpers_are_consistent():
    update_market_data = _load_script_module(
        "test_update_market_data", "scripts/update_market_data.py"
    )
    llm_trading = _load_script_module("test_llm_trading", "scripts/llm_trading.py")
    daily_update = _load_script_module(
        "test_daily_portfolio_update", "scripts/daily_portfolio_update.py"
    )

    assert update_market_data._normalise_prefix("") == ""
    assert update_market_data._normalise_prefix("  ") == ""
    assert update_market_data._normalise_prefix("acct") == "acct-"

    assert llm_trading._normalise_prefix("") == ""
    assert llm_trading._normalise_prefix("acct") == "acct-"
    assert llm_trading._prefixed_symbol_slug("", "mcd") == "mcd"
    assert llm_trading._prefixed_symbol_slug("acct-", "mcd") == "acct-mcd"

    assert daily_update._with_prefix_name("", "portfolio-daily.csv") == "portfolio-daily.csv"
    assert (
        daily_update._with_prefix_name("acct", "portfolio-daily.csv")
        == "acct-portfolio-daily.csv"
    )


def test_daily_update_prefers_shared_dash_pickle_and_keeps_sparse_rows(tmp_path):
    daily_update = _load_script_module(
        "test_daily_portfolio_update_dash", "scripts/daily_portfolio_update.py"
    )

    env_mcd = {
        pd.Timestamp("2026-01-02").date(): {"close": {"MCD": 100.0}},
        pd.Timestamp("2026-01-03").date(): {"close": {"MCD": 101.0}},
    }
    env_dis = {
        pd.Timestamp("2026-01-02").date(): {"close": {"DIS": 50.0}},
        # Missing DIS close on 2026-01-03 to verify sparse row is preserved.
        pd.Timestamp("2026-01-03").date(): {"close": {}},
    }

    with open(tmp_path / "equity-data-mcd.pkl", "wb") as f:
        pickle.dump(env_mcd, f)
    with open(tmp_path / "equity-data-dis.pkl", "wb") as f:
        pickle.dump(env_dis, f)

    prices = daily_update._load_close_prices_from_pickles(
        tickers=["MCD", "DIS"], input_dir=tmp_path, prefix="acct"
    )

    assert list(prices.columns) == ["MCD", "DIS"]
    # Sparse 2026-01-03 row should be preserved and forward-filled.
    assert prices.index.tolist() == [pd.Timestamp("2026-01-02"), pd.Timestamp("2026-01-03")]
    assert abs(float(prices.loc[pd.Timestamp("2026-01-02"), "MCD"]) - 100.0) <= 1e-15
    assert abs(float(prices.loc[pd.Timestamp("2026-01-02"), "DIS"]) - 50.0) <= 1e-15
    assert abs(float(prices.loc[pd.Timestamp("2026-01-03"), "DIS"]) - 50.0) <= 1e-15


def test_daily_update_accepts_older_prefixed_dash_pickle_fallback(tmp_path):
    daily_update = _load_script_module(
        "test_daily_portfolio_update_dash_prefixed_fallback",
        "scripts/daily_portfolio_update.py",
    )

    env = {
        pd.Timestamp("2026-01-02").date(): {"close": {"MCD": 100.0}},
        pd.Timestamp("2026-01-03").date(): {"close": {"MCD": 101.0}},
    }
    with open(tmp_path / "acct-equity-data-mcd.pkl", "wb") as f:
        pickle.dump(env, f)

    prices = daily_update._load_close_prices_from_pickles(
        tickers=["MCD"], input_dir=tmp_path, prefix="acct"
    )

    assert list(prices.columns) == ["MCD"]
    assert prices.index.tolist() == [
        pd.Timestamp("2026-01-02"),
        pd.Timestamp("2026-01-03"),
    ]


def test_daily_update_loads_legacy_underscore_pickle_fallback(tmp_path):
    daily_update = _load_script_module(
        "test_daily_portfolio_update_legacy", "scripts/daily_portfolio_update.py"
    )

    env = {
        pd.Timestamp("2026-01-02").date(): {"price": {"MCD": 123.45}},
        pd.Timestamp("2026-01-03").date(): {"price": {"MCD": 124.56}},
    }
    with open(tmp_path / "equity_data_mcd.pkl", "wb") as f:
        pickle.dump(env, f)

    prices = daily_update._load_close_prices_from_pickles(
        tickers=["MCD"], input_dir=tmp_path, prefix="unused"
    )

    assert list(prices.columns) == ["MCD"]
    assert prices.index.tolist() == [
        pd.Timestamp("2026-01-02"),
        pd.Timestamp("2026-01-03"),
    ]
    assert abs(float(prices.iloc[0, 0]) - 123.45) <= 1e-15


def test_latest_expected_market_close_date_during_session_uses_previous_business_day():
    daily_update = _load_script_module(
        "test_daily_portfolio_update_close_date_session",
        "scripts/daily_portfolio_update.py",
    )
    now_et = datetime(2026, 2, 25, 11, 0, tzinfo=ZoneInfo("America/New_York"))  # Wed
    got = daily_update._latest_expected_market_close_date(now_et=now_et)
    assert got.isoformat() == "2026-02-24"


def test_latest_expected_market_close_date_after_close_uses_today():
    daily_update = _load_script_module(
        "test_daily_portfolio_update_close_date_after",
        "scripts/daily_portfolio_update.py",
    )
    now_et = datetime(2026, 2, 25, 17, 30, tzinfo=ZoneInfo("America/New_York"))  # Wed
    got = daily_update._latest_expected_market_close_date(now_et=now_et)
    assert got.isoformat() == "2026-02-25"


def test_run_portfolio_prefix_formats_portfolio_path_and_passes_prefix(monkeypatch, tmp_path):
    calls = []

    llm_stub = ModuleType("llm_trading")

    def _sim_func(**kwargs):
        calls.append(("sim", kwargs))

    llm_stub.sim_func = _sim_func

    monkeypatch.setitem(sys.modules, "llm_trading", llm_stub)
    monkeypatch.syspath_prepend(str(SCRIPTS_DIR))

    run_portfolio = _load_script_module("test_run_portfolio", "scripts/run_portfolio.py")
    # Disable pre-existing result coverage checks for deterministic assertions.
    run_portfolio._existing_result_bounds = lambda prefix, ticker, run_mode: None

    trades_dir = tmp_path / "input_data"
    trades_dir.mkdir(parents=True, exist_ok=True)
    trades_path = trades_dir / "acct-portfolio-trades.csv"
    pd.DataFrame(
        [
            {"EQUITY": "MCD", "ACTION": "BUY", "QUANTITY": 10},
            {"EQUITY": "DIS", "ACTION": "BUY", "QUANTITY": 5},
            {"EQUITY": "SNOW", "ACTION": "TBD", "QUANTITY": 1},
        ]
    ).to_csv(trades_path, index=False)

    run_portfolio.main(
        prefix="acct",
        portfolio_path=str(trades_dir / "{prefix}portfolio-trades.csv"),
        start_time="2026-01-01",
        end_time="2026-01-31",
        config_path="data/config/base.toml",
        run_mode="test",
        llm_profile="gpt",
        log_prompt=False,
    )

    sim_calls = [c for c in calls if c[0] == "sim"]
    assert [c[1]["ticker"] for c in sim_calls] == ["DIS", "MCD", "SNOW"]
    assert all(c[1]["prefix"] == "acct" for c in sim_calls)
