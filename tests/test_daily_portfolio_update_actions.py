import importlib.util
import pickle
from datetime import date
from pathlib import Path

import pandas as pd
import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _load_daily_update_module():
    script_path = PROJECT_ROOT / "scripts" / "daily_portfolio_update.py"
    spec = importlib.util.spec_from_file_location("test_daily_portfolio_update_actions", script_path)
    module = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _write_state_dict(path: Path, ticker: str, d: date, decision: str, reason: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "trading_symbol": ticker,
        "reflection_result_series_dict": {
            d: {
                "investment_decision": decision,
                "summary_reason": reason,
            }
        },
    }
    with open(path, "wb") as f:
        pickle.dump(payload, f)


def _write_price_pickle(path: Path, ticker: str, d: date, close_px: float) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        d: {
            "close": {ticker: close_px},
            "price": {ticker: close_px},
        }
    }
    with open(path, "wb") as f:
        pickle.dump(payload, f)


def test_apply_decisions_paper_trading_is_idempotent_buy_add_and_sell_one_unit(tmp_path):
    mod = _load_daily_update_module()
    mod.ROOT = tmp_path
    input_dir = tmp_path / "input_data"
    (input_dir / "").mkdir(parents=True, exist_ok=True)

    trades = pd.DataFrame(
        [
            {
                "DATE": "2026-02-24",
                "EQUITY": "AAA",
                "TYPE": "STOCK",
                "ACTION": "BUY",
                "QUANTITY": 10,
                "TX_PRICE": 10.0,
            },
            {
                "DATE": "2026-02-24",
                "EQUITY": "BBB",
                "TYPE": "STOCK",
                "ACTION": "PAPER",
                "QUANTITY": 5,
            },
        ]
    )
    cash = pd.DataFrame(
        [
            {
                "DATE": "2026-02-24",
                "CURRENCY": "USD",
                "EVENT": "DEPOSIT",
                "AMOUNT": 1000.0,
                "BALANCE_AFTER": 1000.0,
            }
        ]
    )
    cash.to_csv(input_dir / "pf1-cash-ledger.csv", index=False)

    _write_price_pickle(input_dir / "equity-data-aaa.pkl", "AAA", date(2026, 2, 25), 10.0)
    _write_price_pickle(input_dir / "equity-data-bbb.pkl", "BBB", date(2026, 2, 25), 400.0)
    _write_state_dict(
        mod.ROOT / "data" / "model" / "test" / "pf1-aaa" / "agent_1" / "state_dict.pkl",
        "AAA",
        date(2026, 2, 25),
        "sell",
        "take profit",
    )
    _write_state_dict(
        mod.ROOT / "data" / "model" / "test" / "pf1-bbb" / "agent_1" / "state_dict.pkl",
        "BBB",
        date(2026, 2, 25),
        "buy",
        "entry",
    )

    out1, notes1 = mod._apply_decisions(
        trades_df=trades,
        prefix="pf1",
        input_dir=input_dir,
        decision_date=date(2026, 2, 25),
        currency="USD",
        paper_trading=True,
        unit_size=1.0,
        unit_size_map={},
    )
    # AAA should auto-sell one unit (new semantics).
    sell_rows = out1[(out1["EQUITY"] == "AAA") & (out1["ACTION"] == "SELL")]
    assert len(sell_rows) == 1
    assert float(sell_rows.iloc[0]["QUANTITY"]) == 1.0
    # BBB should add one unit BUY, while keeping original PAPER row.
    bbb_rows = out1[out1["EQUITY"] == "BBB"]
    assert len(bbb_rows) == 2  # original PAPER row + new AUTO_PAPER BUY row
    bbb_buy_rows = bbb_rows[bbb_rows["ACTION"] == "BUY"]
    assert len(bbb_buy_rows) == 1
    assert float(bbb_buy_rows.iloc[0]["QUANTITY"]) == 1.0
    assert float(bbb_buy_rows.iloc[0]["TX_PRICE"]) == 400.0
    assert any("AUTO" in n for n in notes1)

    # Re-running on the already-mutated table should not duplicate auto rows.
    out2, _ = mod._apply_decisions(
        trades_df=out1,
        prefix="pf1",
        input_dir=input_dir,
        decision_date=date(2026, 2, 25),
        currency="USD",
        paper_trading=True,
        unit_size=1.0,
        unit_size_map={},
    )
    sell_rows2 = out2[(out2["EQUITY"] == "AAA") & (out2["ACTION"] == "SELL")]
    assert len(sell_rows2) == 1
    assert len(out2) == len(out1)


def test_duplicate_paper_per_ticker_is_rejected():
    mod = _load_daily_update_module()
    trades = pd.DataFrame(
        [
            {"DATE": "2026-02-24", "EQUITY": "BBB", "ACTION": "PAPER", "QUANTITY": 2},
            {"DATE": "2026-02-25", "EQUITY": "BBB", "ACTION": "PAPER", "QUANTITY": 1},
        ]
    )
    with pytest.raises(ValueError):
        mod._validate_paper_candidate_uniqueness(trades)


def test_apply_decisions_uses_unit_size_map(tmp_path):
    mod = _load_daily_update_module()
    mod.ROOT = tmp_path
    input_dir = tmp_path / "input_data"
    input_dir.mkdir(parents=True, exist_ok=True)

    trades = pd.DataFrame(
        [
            {"DATE": "2026-02-24", "EQUITY": "AAA", "TYPE": "STOCK", "ACTION": "BUY", "QUANTITY": 10, "TX_PRICE": 10.0},
        ]
    )
    cash = pd.DataFrame(
        [
            {"DATE": "2026-02-24", "CURRENCY": "USD", "EVENT": "DEPOSIT", "AMOUNT": 1000.0, "BALANCE_AFTER": 1000.0}
        ]
    )
    cash.to_csv(input_dir / "pf1-cash-ledger.csv", index=False)
    _write_price_pickle(input_dir / "equity-data-aaa.pkl", "AAA", date(2026, 2, 25), 10.0)
    _write_state_dict(
        mod.ROOT / "data" / "model" / "test" / "pf1-aaa" / "agent_1" / "state_dict.pkl",
        "AAA",
        date(2026, 2, 25),
        "sell",
        "trim",
    )

    out, _ = mod._apply_decisions(
        trades_df=trades,
        prefix="pf1",
        input_dir=input_dir,
        decision_date=date(2026, 2, 25),
        currency="USD",
        paper_trading=True,
        unit_size=1.0,
        unit_size_map={"AAA": 3.0},
    )
    sell_rows = out[(out["EQUITY"] == "AAA") & (out["ACTION"] == "SELL")]
    assert len(sell_rows) == 1
    assert float(sell_rows.iloc[0]["QUANTITY"]) == 3.0


def test_latest_decision_date_falls_back_to_decision_log(tmp_path):
    mod = _load_daily_update_module()
    mod.ROOT = tmp_path
    logs_dir = tmp_path / "data" / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    log_path = logs_dir / "DIS_decision.log"
    log_path.write_text(
        "2026-02-23,buy,s1\n"
        "Date: 2026-03-04\n"
        "Ticker: DIS\n"
        "Decision: hold\n",
        encoding="utf-8",
    )
    d = mod._latest_decision_date(prefix="pf1", ticker="DIS")
    assert d == date(2026, 3, 4)


def test_apply_decisions_paper_trading_replays_full_decision_window(tmp_path):
    mod = _load_daily_update_module()
    mod.ROOT = tmp_path
    input_dir = tmp_path / "input_data"
    input_dir.mkdir(parents=True, exist_ok=True)

    trades = pd.DataFrame(
        [
            {
                "DATE": "2026-02-24",
                "EQUITY": "PLTR",
                "TYPE": "STOCK",
                "ACTION": "PAPER",
                "QUANTITY": 50,
            },
        ]
    )
    cash = pd.DataFrame(
        [
            {
                "DATE": "2026-02-24",
                "CURRENCY": "USD",
                "EVENT": "DEPOSIT",
                "AMOUNT": 1000.0,
                "BALANCE_AFTER": 1000.0,
            }
        ]
    )
    cash.to_csv(input_dir / "pf2-cash-ledger.csv", index=False)

    # Two decision days -> should produce two AUTO_PAPER BUY rows in one run.
    payload = {
        "trading_symbol": "PLTR",
        "reflection_result_series_dict": {
            date(2026, 2, 25): {
                "investment_decision": "buy",
                "summary_reason": "d1",
            },
            date(2026, 2, 26): {
                "investment_decision": "buy",
                "summary_reason": "d2",
            },
        },
    }
    sd = (
        mod.ROOT
        / "data"
        / "model"
        / "test"
        / "pf2-pltr"
        / "agent_1"
        / "state_dict.pkl"
    )
    sd.parent.mkdir(parents=True, exist_ok=True)
    with open(sd, "wb") as f:
        pickle.dump(payload, f)

    env = {
        date(2026, 2, 25): {"close": {"PLTR": 10.0}, "price": {"PLTR": 10.0}},
        date(2026, 2, 26): {"close": {"PLTR": 11.0}, "price": {"PLTR": 11.0}},
    }
    with open(input_dir / "equity-data-pltr.pkl", "wb") as f:
        pickle.dump(env, f)

    out, notes = mod._apply_decisions(
        trades_df=trades,
        prefix="pf2",
        input_dir=input_dir,
        decision_date=date(2026, 2, 26),
        currency="USD",
        paper_trading=True,
        unit_size=1.0,
        unit_size_map={},
    )
    buys = out[(out["EQUITY"] == "PLTR") & (out["ACTION"] == "BUY")]
    assert len(buys) == 2
    assert sorted(pd.to_datetime(buys["DATE"]).dt.date.tolist()) == [
        date(2026, 2, 25),
        date(2026, 2, 26),
    ]
    assert any("replayed decisions" in n for n in notes)
