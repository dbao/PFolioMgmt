import pandas as pd

from finquant.portfolio import build_portfolio_from_trades, reconstruct_portfolio_history


def _sample_prices():
    return pd.DataFrame(
        {
            "Date": ["2025-01-01", "2025-01-02", "2025-01-03"],
            "GOOG": [100.0, 110.0, 120.0],
            "AMZN": [50.0, 55.0, 60.0],
        }
    )


def _sample_trades():
    return pd.DataFrame(
        {
            "DATE": ["2025-01-01", "2025-01-02", "2025-01-03"],
            "EQUITY": ["GOOG", "AMZN", "GOOG"],
            "TYPE": ["STOCK", "STOCK", "STOCK"],
            "ACTION": ["BUY", "BUY", "SELL"],
            "QUANTITY": [10, 20, 5],
            "TX_PRICE": [100.0, 55.0, 120.0],
        }
    )


def test_reconstruct_portfolio_history(tmp_path):
    output_file = tmp_path / "portfolio_daily.csv"
    daily = reconstruct_portfolio_history(
        trades=_sample_trades(), data=_sample_prices(), output_file=str(output_file)
    )

    assert output_file.exists()
    output_text = output_file.read_text()
    assert "100.00" in output_text
    assert "1.0000" in output_text
    assert list(daily.columns) == [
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
    # Day 1: only GOOG (10 * 100)
    d1 = daily[daily["DATE"] == pd.Timestamp("2025-01-01")]
    assert len(d1) == 1
    assert d1.iloc[0]["EQUITY"] == "GOOG"
    assert abs(d1.iloc[0]["WEIGHT"] - 1.0) <= 1e-15

    # Day 2: GOOG 10*110 = 1100, AMZN 20*55 = 1100
    d2 = daily[daily["DATE"] == pd.Timestamp("2025-01-02")].set_index("EQUITY")
    assert abs(d2.loc["GOOG", "QUANTITY"] - 10.0) <= 1e-15
    assert abs(d2.loc["AMZN", "QUANTITY"] - 20.0) <= 1e-15
    assert abs(d2.loc["GOOG", "WEIGHT"] - 0.5) <= 1e-15
    assert abs(d2.loc["AMZN", "WEIGHT"] - 0.5) <= 1e-15

    # Day 3 after selling 5 GOOG: GOOG 5*120 = 600, AMZN 20*60 = 1200
    d3 = daily[daily["DATE"] == pd.Timestamp("2025-01-03")].set_index("EQUITY")
    assert abs(d3.loc["GOOG", "QUANTITY"] - 5.0) <= 1e-15
    assert abs(d3.loc["AMZN", "QUANTITY"] - 20.0) <= 1e-15
    assert abs(d3.loc["GOOG", "WEIGHT"] - (600.0 / 1800.0)) <= 1e-15
    assert abs(d3.loc["AMZN", "WEIGHT"] - (1200.0 / 1800.0)) <= 1e-15


def test_build_portfolio_from_trades_attaches_daily_history():
    pf = build_portfolio_from_trades(trades=_sample_trades(), data=_sample_prices())

    assert hasattr(pf, "daily_portfolio")
    assert isinstance(pf.daily_portfolio, pd.DataFrame)
    assert sorted(pf.portfolio["Name"].tolist()) == ["AMZN", "GOOG"]
    # Latest snapshot weights from the reconstructed day 3.
    weights = pf.comp_weights()
    assert abs(sum(weights) - 1.0) <= 1e-12
