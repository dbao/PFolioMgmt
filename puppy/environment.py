import os
import shutil
import pickle
import warnings
from datetime import date
from typing import List, Dict, Tuple, Union, Any
from pydantic import BaseModel, ValidationError

# type alias
market_info_type = Tuple[
    date,  # cur date
    float,  # cur price
    Union[str, None],  # cur filing_k
    Union[str, None],  # cur filing_q
    List[str],  # cur news
    Dict[str, Any],  # cur market context
    float,  # cur record
    bool,  # termination flag
]
terminated_market_info_type = Tuple[None, None, None, None, None, None, None, bool]


# env data structure validation
class OneDateRecord(BaseModel):
    price: Dict[str, float]
    filing_k: Dict[str, str]
    filing_q: Dict[str, str]
    news: Dict[str, List[str]]


class MarketEnvironment:
    def __init__(
        self,
        env_data_pkl: Dict[date, Dict[str, Any]],
        start_date: date,
        end_date: date,
        symbol: str,
        target_horizon_days: int = 1,
    ) -> None:
        # validate structure
        first_date = list(env_data_pkl.keys())[0]
        if not isinstance(first_date, date):
            raise TypeError("env_data_pkl keys must be date type")
        try:
            OneDateRecord.model_validate(env_data_pkl[first_date])
        except ValidationError as e:
            raise e
        self.date_series = sorted(env_data_pkl.keys())
        # align requested dates to available trading days
        if start_date not in self.date_series:
            next_dates = [d for d in self.date_series if d >= start_date]
            if not next_dates:
                raise ValueError("start_date is after available data range.")
            warnings.warn(
                f"start_date {start_date} not in data; using next available {next_dates[0]}",
                RuntimeWarning,
            )
            start_date = next_dates[0]
        if end_date not in self.date_series:
            prev_dates = [d for d in self.date_series if d <= end_date]
            if not prev_dates:
                raise ValueError("end_date is before available data range.")
            warnings.warn(
                f"end_date {end_date} not in data; using previous available {prev_dates[-1]}",
                RuntimeWarning,
            )
            end_date = prev_dates[-1]
        if start_date > end_date:
            raise ValueError("start_date must be on or before end_date after alignment.")

        self.date_series = [i for i in self.date_series if (i >= start_date) and (i <= end_date)]
        self.date_series_keep = self.date_series.copy()
        self.target_horizon_days = max(1, int(target_horizon_days))
        self.simulation_length = max(0, len(self.date_series) - self.target_horizon_days)
        self.start_date = start_date
        self.end_date = end_date
        self.cur_date = None
        self.env_data = env_data_pkl
        self.symbol = symbol

    def reset(self) -> None:
        self.date_series = [
            i
            for i in self.date_series_keep
            if (i >= self.start_date) and (i <= self.end_date)
        ]
        self.date_series = sorted(self.date_series)
        self.simulation_length = max(0, len(self.date_series) - self.target_horizon_days)
        self.cur_date = None

    def step(self) -> Union[market_info_type, terminated_market_info_type]:
        try:
            self.cur_date = self.date_series.pop(0)  # type: ignore
            future_date = self.date_series[self.target_horizon_days - 1]  # type: ignore
        except IndexError:
            return None, None, None, None, None, None, None, True

        cur_date = self.cur_date
        cur_price = self.env_data[self.cur_date]["price"]
        future_price = self.env_data[future_date]["price"]
        cur_filing_k = self.env_data[self.cur_date]["filing_k"]
        cur_filing_q = self.env_data[self.cur_date]["filing_q"]
        cur_market_context = self.env_data[self.cur_date].get("market_context", {})
        if self.env_data[self.cur_date]["news"] != {}:
            cur_news = self.env_data[self.cur_date]["news"]
        else:
            cur_news = {self.symbol: ''}
            
        # guard against missing future prices
        cur_record = {}
        for symbol in cur_price:  # type: ignore
            if symbol not in future_price or future_price[symbol] is None:
                raise ValueError(
                    f"Missing future price for {symbol} on {future_date}. "
                    "Ensure env_data contains consecutive dates with prices."
                )
            cur_record[symbol] = (
                (future_price[symbol] - cur_price[symbol]) / cur_price[symbol]
            )  # type: ignore

        # handle none filing case
        if len(cur_filing_k) == 0:
            cur_filing_k = None
        else:
            cur_filing_k = cur_filing_k[self.symbol]
        if len(cur_filing_q) == 0:
            cur_filing_q = None
        else:
            cur_filing_q = cur_filing_q[self.symbol]

        return (
            cur_date,
            cur_price[self.symbol],
            cur_filing_k,
            cur_filing_q,
            cur_news[self.symbol],
            cur_market_context,
            cur_record[self.symbol],
            False,
        )

    def save_checkpoint(self, path: str, force: bool = False) -> None:
        path = os.path.join(path, "env")
        if os.path.exists(path):
            if force:
                shutil.rmtree(path)
            else:
                raise FileExistsError(f"Path {path} already exists")
        os.mkdir(path)
        with open(os.path.join(path, "env.pkl"), "wb") as f:
            pickle.dump(self, f)

    @classmethod
    def load_checkpoint(cls, path: str) -> "MarketEnvironment":
        if not os.path.exists(path):
            raise FileNotFoundError(f"Path {path} does not exists")
        with open(os.path.join(path, "env.pkl"), "rb") as f:
            env = pickle.load(f)
        # update
        env.simulation_length = max(0, len(env.date_series) - env.target_horizon_days)
        return env
