# Codex Thread Map

## FinQuant Portfolio Management Migration

- UI title: `Fix missing finquant imports`
- Actual scope:
  - Fix test collection/import issues
  - Add trade-ledger portfolio workflow (`portfolio-trades.csv`)
  - Use per-ticker market-data pickle files (`equity_data_<ticker>.pkl`)
  - Add generated `portfolio-daily.csv`
  - Add cash ledger + total/performance daily reporting
  - Add one-command daily update pipeline
- Status: active / implemented locally

## Completed Milestones

- Test/runtime fixes
  - Added `tests/conftest.py` for reliable local imports and test cwd
  - Fixed pandas/numpy compatibility issues in tests and core code
  - Fixed `Portfolio.plot_stocks()` pandas indexing bug (`.iloc`)

- Trade-ledger workflow (v1)
  - Added `reconstruct_portfolio_history(...)`
  - Added `build_portfolio_from_trades(...)`
  - Added `tests/test_trade_history.py`
  - Added `example/Example-Trade-Ledger.py`

- Example/data migration
  - Examples now load from:
    - `data/input_data/portfolio-trades.csv`
    - `data/input_data/equity_data_<ticker>.pkl`
  - Added `example/example_data_utils.py`
  - Removed code dependency on legacy `ex1-*` csv fixtures

- Cash + performance reporting (v2)
  - Added `sync_cash_ledger_with_trades(...)`
  - Added `compute_cash_balance_daily(...)`
  - Added `build_portfolio_total_daily(...)`
  - Added `build_performance_daily(...)`
  - Added `tests/test_cash_performance.py`

- Daily pipeline
  - Added `scripts/daily-portfolio-update.py`
  - Refreshes today’s market data (via `pickle/update-market-data.py`)
  - Rebuilds:
    - `portfolio-daily.csv`
    - `cash-daily.csv`
    - `portfolio-total-daily.csv`
    - `performance-daily.csv`
  - Optional market-open guard included

- Market data updater improvements
  - `pickle/update-market-data.py`
    - loads active holdings from `portfolio-trades.csv`
    - stores OHLCV in env pickle
    - inclusive end-date handling for yfinance
    - incremental `--update` backfill from latest pickle date
    - skips symbols gracefully when one fetch fails

## Current File Conventions

- Inputs (`data/input_data/`)
  - `portfolio-trades.csv`
  - `cash-ledger.csv`
  - `equity_data_<ticker>.pkl`

- Outputs (`data/output_data/`)
  - `portfolio-daily.csv`
  - `cash-daily.csv`
  - `portfolio-total-daily.csv`
  - `performance-daily.csv`

## Commands (Quick Reference)

- Run daily pipeline
```bash
python scripts/daily-portfolio-update.py
```

- Skip market refresh
```bash
python scripts/daily-portfolio-update.py --no-refresh-market-data
```

- Allow refresh outside market hours
```bash
python scripts/daily-portfolio-update.py --no-require-market-open
```

- Run examples
```bash
python example/Example-Build-Portfolio-from-file.py
python example/Example-Trade-Ledger.py
python example/Example-Analysis.py
python example/Example-Optimisation.py
```

## GitHub Push Notes

- Personal repo remote intended:
  - `origin` -> your repo
  - `upstream` -> original FinQuant repo (optional)

- If push fails due to large history/objects:
  - consider an orphan branch snapshot push for your repo
  - ensure local caches are ignored (`.venv`, `.pkl`, generated CSVs)

## Next Candidate Tasks

- Add visualization/report script for:
  - total value
  - pnl
  - drawdown
  - allocation drift

- Add holiday-aware market-open/calendar logic

- Add cash-flow-adjusted performance metrics (TWR / contributions-aware returns)
