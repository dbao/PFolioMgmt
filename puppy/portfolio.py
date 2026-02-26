import polars as pl
import numpy as np
from datetime import date
from annotated_types import Gt
from typing import Dict, Annotated, Union
from pydantic import BaseModel


class PriceStructure(BaseModel):
    price: Annotated[float, Gt(0)]


class Portfolio:
    def __init__(self, symbol: str, lookback_window_size: int = 7) -> None:
        self.cur_date = None
        self.symbol = symbol
        self.action_series = {}
        self.market_price = None
        self.day_count = 0
        self.date_series = []
        self.holding_shares = 0
        self.cost_basis = 0.0
        self.avg_price = 0.0
        self.market_price_series = np.array([])
        self.portfolio_share_series = np.array([])
        self.lookback_window_size = lookback_window_size

    def update_market_info(self, new_market_price_info: float, cur_date: date) -> None:
        PriceStructure.model_validate({"price": new_market_price_info})
        self.market_price = new_market_price_info
        self.cur_date = cur_date
        self.date_series.append(cur_date)
        self.day_count += 1
        self.market_price_series = np.append(
            self.market_price_series, new_market_price_info
        )

    def record_action(self, action: Dict[str, int], price: Union[float, None] = None) -> None:
        direction = action["direction"]
        self.holding_shares += direction
        if price is not None:
            if not hasattr(self, "cost_basis"):
                self.cost_basis = 0.0
            if not hasattr(self, "avg_price"):
                self.avg_price = 0.0
            self.cost_basis += direction * price
            if self.holding_shares != 0:
                self.avg_price = self.cost_basis / self.holding_shares
            else:
                self.cost_basis = 0.0
                self.avg_price = 0.0
        self.action_series[self.cur_date] = action["direction"]

    def get_action_df(self) -> pl.DataFrame:
        temp_dict = {"date": [], "symbol": [], "direction": []}
        for date in self.action_series:
            temp_dict["date"].append(date)
            temp_dict["symbol"].append(self.symbol)
            temp_dict["direction"].append(self.action_series[date])
        return pl.DataFrame(temp_dict)

    def update_portfolio_series(self) -> None:
        self.portfolio_share_series = np.append(
            self.portfolio_share_series, self.holding_shares
        )

    def get_feedback_response(self) -> Union[Dict[str, Union[int, date]], None]:
        if self.day_count <= self.lookback_window_size:
            return None
        if len(np.diff(self.market_price_series)) != len(
            self.portfolio_share_series[:-1]
        ):
            temp = np.cumsum(
                (
                    np.diff(self.market_price_series)[:-1]
                    * self.portfolio_share_series[:-1]
                )[-self.lookback_window_size :]
            )[-1]
        else:
            temp = np.cumsum(
                (np.diff(self.market_price_series) * self.portfolio_share_series[:-1])[
                    -self.lookback_window_size :
                ]
            )[-1]

        if temp > 0:
            return {
                "feedback": 1,
                "date": self.date_series[-self.lookback_window_size],
            }
        elif temp < 0:
            return {
                "feedback": -1,
                "date": self.date_series[-self.lookback_window_size],
            }
        else:
            return {
                "feedback": 0,
                "date": self.date_series[-self.lookback_window_size],
            }

    def get_moment(self, moment_window: int = 3) -> Union[Dict[str, int], None]:
        if self.day_count <= moment_window:
            return None

        temp = np.cumsum((np.diff(self.market_price_series))[-moment_window:])[-1]

        if temp > 0:
            return {
                "moment": 1,
                "date": self.date_series[-moment_window],
            }

        elif temp < 0:
            return {
                "moment": -1,
                "date": self.date_series[-moment_window],
            }

        else:
            return {
                "moment": 0,
                "date": self.date_series[-moment_window],
            }

    def get_technical_summary(self) -> Union[str, None]:
        prices = self.market_price_series
        if len(prices) < 15:
            return None

        current_price = float(prices[-1])
        returns = np.diff(prices) / prices[:-1]
        parts = [f"Technical indicators (price-only): last={current_price:.2f}"]

        if len(prices) >= 20:
            ma20 = float(np.mean(prices[-20:]))
            parts.append(f"MA20={ma20:.2f}")
        if len(prices) >= 50:
            ma50 = float(np.mean(prices[-50:]))
            parts.append(f"MA50={ma50:.2f}")

        deltas = np.diff(prices[-15:])
        gains = np.where(deltas > 0, deltas, 0.0)
        losses = np.where(deltas < 0, -deltas, 0.0)
        avg_gain = float(np.mean(gains))
        avg_loss = float(np.mean(losses))
        if avg_loss == 0:
            rsi = 100.0
        else:
            rs = avg_gain / avg_loss
            rsi = 100.0 - (100.0 / (1.0 + rs))
        parts.append(f"RSI14={rsi:.1f}")

        if len(returns) >= 20:
            vol20 = float(np.std(returns[-20:]))
            parts.append(f"Vol20D={vol20:.4f}")

        if len(prices) >= 20:
            above_ma20 = "above" if current_price >= ma20 else "below"
            parts.append(f"price_vs_MA20={above_ma20}")
        if len(prices) >= 50:
            above_ma50 = "above" if current_price >= ma50 else "below"
            parts.append(f"price_vs_MA50={above_ma50}")

        return "; ".join(parts) + "."
