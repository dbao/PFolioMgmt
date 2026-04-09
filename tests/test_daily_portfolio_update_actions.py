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


def test_apply_paper_decisions_full_liquidation_and_weighted_buy(tmp_path):
    mod = _load_daily_update_module()
    mod.ROOT = tmp_path
    input_dir = tmp_path / "input_data"
    input_dir.mkdir(parents=True, exist_ok=True)

    trades = pd.DataFrame(
        [
            {
                "DATE": "2026-02-24",
                "EQUITY": "AAA",
                "TYPE": "STOCK",
                "ACTION": "BUY",
                "QUANTITY": 10.0,
                "TX_PRICE": 10.0,
            },
            {
                "DATE": "2026-02-24",
                "EQUITY": "BBB",
                "TYPE": "STOCK",
                "ACTION": "PAPER",
                "QUANTITY": 5.0,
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

    h1_payload = {
        "policy_result_series_dict": {
            date(2026, 2, 25): {"investment_decision": "sell"},
        },
        "reflection_result_series_dict": {
            date(2026, 2, 25): {"summary_reason": "defensive exit"},
        },
    }
    h5_payload = {
        "policy_result_series_dict": {
            date(2026, 2, 25): {"investment_decision": "buy"},
        },
        "reflection_result_series_dict": {
            date(2026, 2, 25): {"summary_reason": "new entry"},
        },
    }
    p1 = mod.ROOT / "data" / "model" / "test" / "pf1-aaa-h1" / "agent_1" / "state_dict.pkl"
    p1.parent.mkdir(parents=True, exist_ok=True)
    with open(p1, "wb") as f:
        pickle.dump(h1_payload, f)
    p2 = mod.ROOT / "data" / "model" / "test" / "pf1-bbb-h5" / "agent_1" / "state_dict.pkl"
    p2.parent.mkdir(parents=True, exist_ok=True)
    with open(p2, "wb") as f:
        pickle.dump(h5_payload, f)

    out, _ = mod._apply_paper_decisions(
        trades_df=trades,
        prefix="pf1",
        input_dir=input_dir,
        decision_date=date(2026, 2, 25),
        currency="USD",
        unit_size=1.0,
        unit_size_map={},
    )
    sell_rows = out[(out["EQUITY"] == "AAA") & (out["ACTION"] == "SELL")]
    assert len(sell_rows) == 1
    assert float(sell_rows.iloc[0]["QUANTITY"]) == 10.0
    buy_rows = out[(out["EQUITY"] == "BBB") & (out["ACTION"] == "BUY")]
    assert len(buy_rows) == 1
    # Base AAA buy consumes 100 cash first, so liquidation restores cash to 1000 total.
    # Whole-share sizing leaves residual cash instead of forcing a fractional share fill.
    assert abs(float(buy_rows.iloc[0]["QUANTITY"]) - 2.0) <= 1e-9


def test_apply_paper_decisions_splits_cash_across_same_day_new_buys(tmp_path):
    mod = _load_daily_update_module()
    mod.ROOT = tmp_path
    input_dir = tmp_path / "input_data"
    input_dir.mkdir(parents=True, exist_ok=True)

    trades = pd.DataFrame(
        [
            {"DATE": "2026-02-24", "EQUITY": "AAA", "TYPE": "STOCK", "ACTION": "BUY", "QUANTITY": 10.0, "TX_PRICE": 10.0},
            {"DATE": "2026-02-24", "EQUITY": "BBB", "TYPE": "STOCK", "ACTION": "PAPER", "QUANTITY": 1.0},
            {"DATE": "2026-02-24", "EQUITY": "CCC", "TYPE": "STOCK", "ACTION": "PAPER", "QUANTITY": 1.0},
        ]
    )
    cash = pd.DataFrame(
        [
            {"DATE": "2026-02-24", "CURRENCY": "USD", "EVENT": "DEPOSIT", "AMOUNT": 900.0, "BALANCE_AFTER": 900.0}
        ]
    )
    cash.to_csv(input_dir / "pf1-cash-ledger.csv", index=False)
    _write_price_pickle(input_dir / "equity-data-aaa.pkl", "AAA", date(2026, 2, 25), 10.0)
    _write_price_pickle(input_dir / "equity-data-bbb.pkl", "BBB", date(2026, 2, 25), 100.0)
    _write_price_pickle(input_dir / "equity-data-ccc.pkl", "CCC", date(2026, 2, 25), 100.0)

    for ticker in ["BBB", "CCC"]:
        payload = {
            "policy_result_series_dict": {
                date(2026, 2, 25): {"investment_decision": "buy"},
            },
            "reflection_result_series_dict": {
                date(2026, 2, 25): {"summary_reason": f"buy {ticker}"},
            },
        }
        p = mod.ROOT / "data" / "model" / "test" / f"pf1-{ticker.lower()}-h5" / "agent_1" / "state_dict.pkl"
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "wb") as f:
            pickle.dump(payload, f)

    out, _ = mod._apply_paper_decisions(
        trades_df=trades,
        prefix="pf1",
        input_dir=input_dir,
        decision_date=date(2026, 2, 25),
        currency="USD",
        unit_size=1.0,
        unit_size_map={},
    )
    bbb_buy = out[(out["EQUITY"] == "BBB") & (out["ACTION"] == "BUY")]
    ccc_buy = out[(out["EQUITY"] == "CCC") & (out["ACTION"] == "BUY")]
    assert len(bbb_buy) == 1
    assert len(ccc_buy) == 1
    # Base AAA buy consumes 100 cash, leaving total portfolio value 900.
    assert abs(float(bbb_buy.iloc[0]["QUANTITY"]) - (900.0 / 3.0 / 100.0)) <= 1e-9
    assert abs(float(ccc_buy.iloc[0]["QUANTITY"]) - (900.0 / 3.0 / 100.0)) <= 1e-9


def test_build_book_outputs_handles_cash_only_base_after_stripping_generated_rows(tmp_path):
    mod = _load_daily_update_module()
    mod.ROOT = tmp_path
    input_dir = tmp_path / "input_data"
    output_dir = tmp_path / "output_data"
    input_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    trades_raw = pd.DataFrame(
        [
            {
                "DATE": "2025-09-01",
                "EQUITY": "PLTR",
                "TYPE": "STOCK",
                "ACTION": "PAPER",
                "QUANTITY": 50.0,
            },
            {
                "DATE": "2025-09-02",
                "EQUITY": "PLTR",
                "TYPE": "STOCK",
                "ACTION": "BUY",
                "QUANTITY": 1.0,
                "TX_PRICE": 100.0,
                "SOURCE": "AUTO_PAPER",
            },
        ]
    )
    trades = mod._strip_auto_paper_rows(trades_raw)
    assert len(trades) == 1
    assert trades.iloc[0]["ACTION"] == "PAPER"

    cash_raw = pd.DataFrame(
        [
            {
                "DATE": "2025-08-30",
                "CURRENCY": "USD",
                "EVENT": "DEPOSIT",
                "AMOUNT": 1000000.0,
                "BALANCE_AFTER": 1000000.0,
                "SOURCE": "MANUAL",
            },
            {
                "DATE": "2025-09-02",
                "CURRENCY": "USD",
                "EVENT": "BUY_SETTLEMENT",
                "AMOUNT": -100.0,
                "BALANCE_AFTER": 999900.0,
                "SOURCE": "AUTO_TRADES",
            },
        ]
    )

    outputs = mod._build_book_outputs(
        prefix="pf2",
        trades_df=trades,
        cash_ledger_source=cash_raw,
        currency="USD",
        input_dir=input_dir,
        output_dir=output_dir,
        file_tag="",
        update_cash_ledger=False,
        cash_output_path=None,
    )

    portfolio_daily = pd.read_csv(outputs["portfolio_daily"])
    assert portfolio_daily.empty
    assert list(portfolio_daily.columns) == [
        "DATE",
        "EQUITY",
        "TYPE",
        "QUANTITY",
        "CLOSE",
        "MARKET_VALUE",
        "WEIGHT",
        "CREATED_TIME",
        "MODIFIED_TIME",
    ]

    cash_daily = pd.read_csv(outputs["cash_daily"])
    assert len(cash_daily) == 1
    assert abs(float(cash_daily.iloc[0]["CASH_BALANCE"]) - 1000000.0) <= 1e-9

    total_daily = pd.read_csv(outputs["portfolio_total_daily"])
    assert len(total_daily) == 1
    assert abs(float(total_daily.iloc[0]["POSITIONS_VALUE"]) - 0.0) <= 1e-9
    assert abs(float(total_daily.iloc[0]["TOTAL_VALUE"]) - 1000000.0) <= 1e-9


def test_get_horizon_decision_series_prefers_full_log_over_truncated_state(tmp_path):
    mod = _load_daily_update_module()
    mod.ROOT = tmp_path

    state_path = (
        tmp_path / "data" / "model" / "test" / "pf2-pltr-h5" / "agent_1" / "state_dict.pkl"
    )
    state_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "policy_result_series_dict": {
            date(2026, 3, 26): {"investment_decision": "buy"},
            date(2026, 3, 27): {"investment_decision": "buy"},
        },
        "reflection_result_series_dict": {
            date(2026, 3, 26): {"summary_reason": "recent state d1"},
            date(2026, 3, 27): {"summary_reason": "recent state d2"},
        },
    }
    with open(state_path, "wb") as f:
        pickle.dump(payload, f)

    log_path = tmp_path / "data" / "logs" / "PLTR_h5_decision.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text(
        "\n".join(
            [
                "Date: 2025-09-02",
                "Ticker: PLTR",
                "Decision: buy",
                "Summary:",
                "full history d1",
                "-" * 100,
                "Date: 2025-09-03",
                "Ticker: PLTR",
                "Decision: sell",
                "Summary:",
                "full history d2",
                "-" * 100,
                "Date: 2026-03-26",
                "Ticker: PLTR",
                "Decision: buy",
                "Summary:",
                "full history d3",
                "-" * 100,
            ]
        ),
        encoding="utf-8",
    )

    series = mod._get_horizon_decision_series(
        prefix="pf2",
        ticker="PLTR",
        horizon=5,
        decision_date=date(2026, 4, 8),
    )
    assert [d for d, _, _ in series] == [
        date(2025, 9, 2),
        date(2025, 9, 3),
        date(2026, 3, 26),
    ]
    assert [dec for _, dec, _ in series] == ["buy", "sell", "buy"]


def test_build_book_outputs_keeps_cash_only_days_and_formats_cash(tmp_path):
    mod = _load_daily_update_module()
    mod.ROOT = tmp_path
    input_dir = tmp_path / "input_data"
    output_dir = tmp_path / "output_data"
    input_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    trades = pd.DataFrame(
        [
            {
                "DATE": "2026-01-02",
                "EQUITY": "AAA",
                "TYPE": "STOCK",
                "ACTION": "BUY",
                "QUANTITY": 10.0,
                "TX_PRICE": 10.0,
            },
            {
                "DATE": "2026-01-03",
                "EQUITY": "AAA",
                "TYPE": "STOCK",
                "ACTION": "SELL",
                "QUANTITY": 10.0,
                "TX_PRICE": 11.0,
            },
            {
                "DATE": "2026-01-06",
                "EQUITY": "AAA",
                "TYPE": "STOCK",
                "ACTION": "BUY",
                "QUANTITY": 10.0,
                "TX_PRICE": 12.0,
            },
        ]
    )
    cash = pd.DataFrame(
        [
            {
                "DATE": "2026-01-01",
                "CURRENCY": "USD",
                "EVENT": "DEPOSIT",
                "AMOUNT": 1000.0,
                "BALANCE_AFTER": 1000.0,
                "SOURCE": "MANUAL",
            }
        ]
    )
    prices = {
        date(2026, 1, 2): {"close": {"AAA": 10.0}, "price": {"AAA": 10.0}},
        date(2026, 1, 3): {"close": {"AAA": 11.0}, "price": {"AAA": 11.0}},
        date(2026, 1, 6): {"close": {"AAA": 12.0}, "price": {"AAA": 12.0}},
        date(2026, 1, 7): {"close": {"AAA": 13.0}, "price": {"AAA": 13.0}},
    }
    with open(input_dir / "equity-data-aaa.pkl", "wb") as f:
        pickle.dump(prices, f)

    outputs = mod._build_book_outputs(
        prefix="pf1",
        trades_df=trades,
        cash_ledger_source=cash,
        currency="USD",
        input_dir=input_dir,
        output_dir=output_dir,
        file_tag="paper",
        update_cash_ledger=False,
    )

    cash_daily = pd.read_csv(outputs["cash_daily"])
    assert cash_daily["DATE"].tolist() == [
        "2026-01-02",
        "2026-01-03",
        "2026-01-06",
        "2026-01-07",
    ]
    assert cash_daily["CASH_BALANCE"].tolist() == [900.0, 1010.0, 890.0, 890.0]

    total_daily = pd.read_csv(outputs["portfolio_total_daily"])
    assert total_daily["DATE"].tolist() == [
        "2026-01-02",
        "2026-01-03",
        "2026-01-06",
        "2026-01-07",
    ]
    assert total_daily["CASH_BALANCE"].tolist() == [900.0, 1010.0, 890.0, 890.0]
    assert total_daily["POSITIONS_VALUE"].tolist() == [100.0, 0.0, 120.0, 130.0]

    cash_ledger_text = Path(outputs["cash_ledger"]).read_text()
    assert "1000.00" in cash_ledger_text
    assert "110.00" in cash_ledger_text
