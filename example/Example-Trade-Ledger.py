# -*- coding: utf-8 -*-
"""Example: build a FinQuant portfolio from a trade ledger and price history.

This example reconstructs daily positions/weights from a user-maintained trade CSV
and a historical price CSV, writes a generated ``portfolio_daily.csv`` file, and
then builds a normal ``Portfolio`` object for analytics/optimisation.
"""

import pathlib
import argparse
import sys

import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from finquant.portfolio import build_portfolio_from_trades
from example.example_data_utils import load_trade_ledger_example_data

parser = argparse.ArgumentParser(
    description="Reconstruct portfolio history from trade-ledger and market-data files."
)
parser.add_argument(
    "--prefix",
    default="",
    help="Optional portfolio prefix, e.g. 'pf1' for pf1-portfolio-trades.csv",
)
args = parser.parse_args()
PREFIX = str(args.prefix).strip()

INPUT_DIR = DATA_DIR / "input_data"
output_name = "portfolio-daily.csv"
if PREFIX:
    output_name = f"{PREFIX}-portfolio-daily.csv"
output_path = INPUT_DIR / output_name

# Load from the trade ledger and per-ticker market-data pickle files.
trades_df, _, prices_df = load_trade_ledger_example_data(root=ROOT, prefix=PREFIX)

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
