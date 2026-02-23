###################
# tests for Stock #
###################

import datetime
import os
import pathlib

import numpy as np
import pandas as pd
import pytest
import yfinance

from example.example_data_utils import load_trade_ledger_example_data
from finquant.portfolio import build_portfolio
from finquant.stock import Stock

quandl = pytest.importorskip("quandl")

# comparisons
strong_abse = 1e-15
weak_abse = 1e-8

# setting quandl api key
quandl.ApiConfig.api_key = os.getenv("QUANDLAPIKEY")

# read data from the new trade-ledger + per-symbol pickle fixtures
_, df_pf, df_data = load_trade_ledger_example_data(
    root=pathlib.Path.cwd().parent
)
# create testing variables
names = df_pf.Name.values.tolist()
names_yf = [name.replace("WIKI/", "") for name in names]
weights_df_pf = df_pf["Allocation"].astype(float).values.tolist()
weights_no_df_pf = [1.0 / len(names) for i in range(len(names))]
df_pf2 = pd.DataFrame({"Allocation": weights_no_df_pf, "Name": names})
df_pf2_yf = pd.DataFrame({"Allocation": weights_no_df_pf, "Name": names_yf})
start_date = datetime.datetime(2015, 1, 1)
end_date = "2017-12-31"

# create kwargs to be passed to build_portfolio
d_pass = [
    {
        "names": names,
        "start_date": start_date,
        "end_date": end_date,
        "data_api": "quandl",
    }
]


def test_Stock():
    d = d_pass[0]
    pf = build_portfolio(**d)
    # loop over all stocks stored within pf and check that values
    # are equal to the ones in pf
    for i in range(len(pf.stocks)):
        assert isinstance(pf.get_stock(names[0]), Stock)
        stock = pf.get_stock(names[i])
        assert stock.name == pf.portfolio["Name"][i]
        assert all(stock.data - pf.data[stock.name].to_frame() <= strong_abse)
        assert all(
            stock.investmentinfo == pf.portfolio.loc[pf.portfolio["Name"] == stock.name]
        )
