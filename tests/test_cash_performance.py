import pandas as pd

from finquant.portfolio import (
    build_performance_daily,
    build_portfolio_total_daily,
    compute_cash_balance_daily,
    sync_cash_ledger_with_trades,
)


def _portfolio_daily_fixture():
    return pd.DataFrame(
        {
            "DATE": [
                "2026-01-02",
                "2026-01-02",
                "2026-01-03",
                "2026-01-03",
            ],
            "EQUITY": ["AAA", "BBB", "AAA", "BBB"],
            "TYPE": ["STOCK", "STOCK", "STOCK", "STOCK"],
            "QUANTITY": [1.0, 2.0, 1.0, 2.0],
            "CLOSE": [100.0, 50.0, 110.0, 45.0],
            "MARKET_VALUE": [100.0, 100.0, 110.0, 90.0],
            "WEIGHT": [0.5, 0.5, 0.55, 0.45],
        }
    )


def _cash_ledger_fixture():
    return pd.DataFrame(
        {
            "DATE": ["2026-01-01", "2026-01-02", "2026-01-03"],
            "CURRENCY": ["USD", "USD", "USD"],
            "EVENT": ["DEPOSIT", "BUY_SETTLEMENT", "DEPOSIT"],
            "AMOUNT": [1000.0, -200.0, 50.0],
            "BALANCE_AFTER": [1000.0, 800.0, 850.0],
        }
    )


def test_cash_total_and_performance_pipeline(tmp_path):
    pf_daily = _portfolio_daily_fixture()
    cash_ledger = _cash_ledger_fixture()

    cash_daily_path = tmp_path / "cash-daily.csv"
    total_daily_path = tmp_path / "portfolio-total-daily.csv"
    perf_daily_path = tmp_path / "performance-daily.csv"

    cash_daily = compute_cash_balance_daily(
        cash_ledger=cash_ledger,
        portfolio_daily=pf_daily,
        output_file=str(cash_daily_path),
    )
    assert list(cash_daily.columns) == [
        "DATE",
        "CASH_BALANCE",
        "CREATED_TIME",
        "MODIFIED_TIME",
    ]
    assert cash_daily["DATE"].tolist() == [
        pd.Timestamp("2026-01-02"),
        pd.Timestamp("2026-01-03"),
    ]
    assert abs(cash_daily.loc[0, "CASH_BALANCE"] - 800.0) <= 1e-15
    assert abs(cash_daily.loc[1, "CASH_BALANCE"] - 850.0) <= 1e-15

    total_daily = build_portfolio_total_daily(
        portfolio_daily=pf_daily,
        cash_daily=cash_daily,
        output_file=str(total_daily_path),
    )
    assert list(total_daily.columns) == [
        "DATE",
        "POSITIONS_VALUE",
        "CASH_BALANCE",
        "TOTAL_VALUE",
        "INVESTED_WEIGHT",
        "CASH_WEIGHT",
        "CREATED_TIME",
        "MODIFIED_TIME",
    ]
    # Day 1 positions=200, cash=800, total=1000
    assert abs(total_daily.loc[0, "POSITIONS_VALUE"] - 200.0) <= 1e-15
    assert abs(total_daily.loc[0, "TOTAL_VALUE"] - 1000.0) <= 1e-15
    assert abs(total_daily.loc[0, "INVESTED_WEIGHT"] - 0.2) <= 1e-15
    assert abs(total_daily.loc[0, "CASH_WEIGHT"] - 0.8) <= 1e-15
    # Day 2 positions=200, cash=850, total=1050
    assert abs(total_daily.loc[1, "TOTAL_VALUE"] - 1050.0) <= 1e-15

    perf_daily = build_performance_daily(
        portfolio_total_daily=total_daily,
        output_file=str(perf_daily_path),
    )
    assert list(perf_daily.columns) == [
        "DATE",
        "DAILY_PNL",
        "DAILY_RETURN",
        "TOTAL_PNL",
        "CUM_RETURN",
        "HIGH_WATERMARK",
        "DRAWDOWN",
        "CREATED_TIME",
        "MODIFIED_TIME",
    ]
    assert abs(perf_daily.loc[0, "DAILY_PNL"] - 0.0) <= 1e-15
    assert abs(perf_daily.loc[1, "DAILY_PNL"] - 50.0) <= 1e-15
    assert abs(perf_daily.loc[1, "DAILY_RETURN"] - 0.05) <= 1e-15
    assert abs(perf_daily.loc[1, "TOTAL_PNL"] - 50.0) <= 1e-15
    assert abs(perf_daily.loc[1, "CUM_RETURN"] - 0.05) <= 1e-15
    assert abs(perf_daily.loc[1, "DRAWDOWN"] - 0.0) <= 1e-15

    assert "800.00" in cash_daily_path.read_text()
    total_text = total_daily_path.read_text()
    assert "1000.00" in total_text
    assert "0.2000" in total_text
    perf_text = perf_daily_path.read_text()
    assert "50.00" in perf_text
    assert "0.0500" in perf_text


def test_sync_cash_ledger_with_trades(tmp_path):
    cash_ledger = pd.DataFrame(
        {
            "DATE": ["2026-01-01", "2026-01-05"],
            "CURRENCY": ["USD", "USD"],
            "EVENT": ["DEPOSIT", "WITHDRAWAL"],
            "AMOUNT": [1000.0, -100.0],
            "SOURCE": ["MANUAL", "MANUAL"],
            "NOTE": ["Initial funding", "Bank transfer out"],
        }
    )
    trades = pd.DataFrame(
        {
            "DATE": ["2026-01-02", "2026-01-03"],
            "EQUITY": ["AAA", "AAA"],
            "TYPE": ["STOCK", "STOCK"],
            "ACTION": ["BUY", "SELL"],
            "QUANTITY": [2, 1],
            "TX_PRICE": [100.0, 120.0],
        }
    )

    output_path = tmp_path / "cash-ledger.csv"
    merged = sync_cash_ledger_with_trades(
        cash_ledger=cash_ledger, trades=trades, output_file=str(output_path)
    )

    assert output_path.exists()
    # Expect 4 rows: deposit, buy settlement, sell settlement, withdrawal
    assert len(merged) == 4
    auto_rows = merged[merged["SOURCE"] == "AUTO_TRADES"].reset_index(drop=True)
    assert auto_rows["EVENT"].tolist() == ["BUY_SETTLEMENT", "SELL_SETTLEMENT"]
    assert abs(float(auto_rows.loc[0, "AMOUNT"]) - (-200.0)) <= 1e-15
    assert abs(float(auto_rows.loc[1, "AMOUNT"]) - 120.0) <= 1e-15

    # Running balance: 1000 -> 800 -> 920 -> 820
    expected_balances = [1000.0, 800.0, 920.0, 820.0]
    assert all(
        abs(float(got) - exp) <= 1e-15
        for got, exp in zip(merged["BALANCE_AFTER"].tolist(), expected_balances)
    )

    text = output_path.read_text()
    assert "BUY_SETTLEMENT" in text
    assert "-200.00" in text
    assert "820.00" in text


def test_sync_cash_ledger_with_trades_tx_price_column(tmp_path):
    cash_ledger = pd.DataFrame(
        {
            "DATE": ["2026-01-01"],
            "CURRENCY": ["USD"],
            "EVENT": ["DEPOSIT"],
            "AMOUNT": [1000.0],
            "SOURCE": ["MANUAL"],
            "NOTE": ["Initial funding"],
        }
    )
    trades = pd.DataFrame(
        {
            "DATE": ["2026-01-02", "2026-01-03"],
            "EQUITY": ["AAA", "AAA"],
            "TYPE": ["STOCK", "STOCK"],
            "ACTION": ["BUY", "SELL"],
            "QUANTITY": [2, 1],
            "TX_PRICE": [100.0, 120.0],
        }
    )

    output_path = tmp_path / "cash-ledger-tx-price.csv"
    merged = sync_cash_ledger_with_trades(
        cash_ledger=cash_ledger, trades=trades, output_file=str(output_path)
    )

    # Running balance: 1000 -> 800 -> 920
    expected_balances = [1000.0, 800.0, 920.0]
    assert all(
        abs(float(got) - exp) <= 1e-15
        for got, exp in zip(merged["BALANCE_AFTER"].tolist(), expected_balances)
    )
    assert output_path.exists()
