# -*- coding: utf-8 -*-
"""Example: build a FinQuant portfolio from a trade ledger and price history.

This example reconstructs daily positions/weights from a user-maintained trade CSV
and a historical price CSV, writes a generated ``portfolio_daily.csv`` file, and
then builds a normal ``Portfolio`` object for analytics/optimisation.
"""

import pathlib
import sys

import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from finquant.portfolio import build_portfolio_from_trades
from example.example_data_utils import load_trade_ledger_example_data

INPUT_DIR = DATA_DIR / "input_data"
output_path = INPUT_DIR / "portfolio-daily.csv"

# Load from the trade ledger and per-ticker market-data pickle files.
trades_df, _, prices_df = load_trade_ledger_example_data(root=ROOT)

pf = build_portfolio_from_trades(
    trades=trades_df,
    data=prices_df,
    output_file=str(output_path),
)

print("Generated:", output_path)
print()
print("Latest portfolio allocation snapshot:")
print(pf.portfolio)
print()
print("Portfolio properties:")
pf.properties()
print()
print("Reconstructed daily portfolio history (head):")
print(pf.daily_portfolio.head())
print()
print("Reconstructed daily portfolio history (tail):")
print(pf.daily_portfolio.tail())
