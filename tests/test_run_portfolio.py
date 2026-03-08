import importlib.util
import sys
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _load_run_portfolio_module():
    scripts_dir = PROJECT_ROOT / "scripts"
    if str(scripts_dir) not in sys.path:
        sys.path.insert(0, str(scripts_dir))
    script_path = scripts_dir / "run_portfolio.py"
    spec = importlib.util.spec_from_file_location("test_run_portfolio", script_path)
    module = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_load_tickers_for_sim_includes_tbd(tmp_path):
    mod = _load_run_portfolio_module()
    trades = pd.DataFrame(
        [
            {"EQUITY": "MCD", "ACTION": "BUY", "QUANTITY": 10},
            {"EQUITY": "MCD", "ACTION": "SELL", "QUANTITY": 3},
            {"EQUITY": "SNOW", "ACTION": "TBD", "QUANTITY": 1},
            {"EQUITY": "DIS", "ACTION": "SELL", "QUANTITY": 5},
        ]
    )
    p = tmp_path / "trades.csv"
    trades.to_csv(p, index=False)
    tickers = mod._load_tickers_for_sim(str(p))
    assert tickers == ["MCD", "SNOW"]


def test_covers_range_true_and_false():
    mod = _load_run_portfolio_module()
    start = pd.Timestamp("2026-01-10").date()
    end = pd.Timestamp("2026-03-04").date()
    assert mod._covers_range(
        (pd.Timestamp("2026-01-01").date(), pd.Timestamp("2026-03-04").date()),
        start,
        end,
    )
    assert not mod._covers_range(
        (pd.Timestamp("2026-01-11").date(), pd.Timestamp("2026-03-04").date()),
        start,
        end,
    )
