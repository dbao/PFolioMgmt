# FinQuant Application Playbook (Start to End)

This playbook is the end-to-end operational guide for this repository, from first setup to daily execution.

## 0) Prerequisites

- Python 3.12 (same as current project runtime)
- Internet access for market/news data providers
- `.env` with required API keys (as needed by your config)

Recommended repo root:

```bash
cd /Users/dbao/Projects/trading/FinQuant
```

## 1) Environment Setup (first time only)

```bash
# Create and activate virtualenv
python3 -m venv .venv
source .venv/bin/activate

# Install dependencies
pip install --upgrade pip
pip install -r requirements.txt
```

Optional sanity checks:

```bash
python -m py_compile scripts/*.py puppy/*.py
pytest -q tests/test_trade_history.py tests/test_cash_performance.py tests/test_prefix_paths.py
```

## 2) Prepare Input Files

Under `data/input_data/`, maintain portfolio-specific files (prefix example: `pf1`):

- `pf1-portfolio-trades.csv`
- `pf1-cash-ledger.csv`

Trade ledger requirement:
- `TX_PRICE` is the required transaction-price column for executed `BUY`/`SELL` rows.
- `PAPER` action rows are allowed for LLM evaluation targets (legacy `TBD` is still accepted and normalized to `PAPER`).

Market data files are shared by ticker (not prefixed), e.g.:

- `equity-data-goog.pkl`
- `equity-data-mcd.pkl`

To examine the content of market data files, you can run:

```bash
python scripts/pickle_viewer.py --input data/input_data/equity-data-goog.pkl
```
## 3) Update Shared Market Data Cache

You can still run market refresh directly:

```bash
python scripts/update_market_data.py \
  --prefix pf1 \
  --start-date 2025-01-01 \
  --end-date 2026-03-02 \
  --output data/input_data \
  --update
```

What this does:
- reads prefixed portfolio-trades file
- resolves active symbols (`BUY`/`SELL`) plus `PAPER` candidates
- updates shared ticker pickle cache files

Tip:
- In normal daily operation, `daily_portfolio_update.py` now performs a freshness check and will skip this step when data is already up to date.

## 4) Run LLM Simulation (Train/Test)

### 4.1 Train (if not already trained for the portfolio)

```bash
python scripts/run_portfolio.py \
  --prefix pf1 \
  --portfolio-path data/input_data/{prefix}portfolio-trades.csv \
  --start-time 2025-01-01 \
  --end-time 2025-12-31 \
  --config-path data/config/base.toml \
  --run-model train \
  --llm gpt \
  --log-prompt
```

Expected artifacts:
- `data/model/train/checkpoint/pf1-<ticker>/...`
- `data/model/train/pf1-<ticker>/...`

### 4.2 Test

```bash
python scripts/run_portfolio.py \
  --prefix pf1 \
  --portfolio-path data/input_data/{prefix}portfolio-trades.csv \
  --start-time 2026-01-01 \
  --end-time 2026-03-02 \
  --config-path data/config/base.toml \
  --run-model test \
  --llm gpt \
  --log-prompt
```

Expected artifacts:
- `data/model/test/checkpoint/pf1-<ticker>/...`
- `data/model/test/pf1-<ticker>/...`
- `data/logs/<TICKER>_decision.log`

### 4.3 Continue from checkpoint (per ticker)

```bash
python scripts/llm_trading.py sim-checkpoint \
  --prefix pf1 \
  --ticker goog \
  --config-path data/config/base.toml \
  --run-model test \
  --llm gpt \
  --log-prompt
```

## 5) Review LLM Output and Make Manual Edits

Review:
- `data/logs/<TICKER>_decision.log`
- `data/logs/<TICKER>_prompt.log`
- `data/logs/<TICKER>_run.log`

If needed, manually update:
- `pf1-portfolio-trades.csv`
- `pf1-cash-ledger.csv`

## 6) Build Daily Portfolio/Performance Outputs

Run the daily orchestrator:

```bash
python scripts/daily_portfolio_update.py \
  --prefix pf1 \
  --input-dir data/input_data \
  --output-dir data/output_data
```

Useful options:

```bash
python scripts/daily_portfolio_update.py --help
```

Key behavior of the daily orchestrator:
- Computes target date as latest expected market close date.
- Checks each decision ticker (active holdings + `PAPER` candidates) for market-data freshness.
- Skips market refresh if all ticker pickles already cover target date.
- Checks each decision ticker for LLM decision freshness in `data/model/test/{prefix}-{ticker}/agent_1/state_dict.pkl`.
- Auto-runs missing `test` simulations only for stale tickers (default enabled).
- Applies paper-trading actions when `--paper-trading` is set by replaying decisions from each ticker's first available test decision date through the target date (`BUY`/`SELL` unit steps; idempotent `AUTO_PAPER` rows).
- Rebuilds portfolio/cash/performance outputs idempotently.

Important flags:
- `--auto-run-llm-test/--no-auto-run-llm-test`
- `--llm`
- `--config-path`
- `--log-prompt`
- `--paper-trading`
- `--unit-size`
- `--unit-size-map`

Environment note:
- `daily_portfolio_update.py` launches `llm_trading.py` via `sys.executable`.
- Ensure your shell uses the intended interpreter (`.venv/bin/python`) before running.
- If your environment cannot load `state_dict.pkl` (for example due optional deps like `faiss`), daily update falls back to parsing `data/logs/<TICKER>_decision.log`.

Generated outputs:
- `data/output_data/pf1-portfolio-daily.csv`
- `data/output_data/pf1-cash-daily.csv`
- `data/output_data/pf1-portfolio-total-daily.csv`
- `data/output_data/pf1-performance-daily.csv`

## 7) Validate Results

Quick checks:

```bash
# Recent portfolio performance rows
tail -5 data/output_data/pf1-performance-daily.csv

# Scan for runtime errors
rg -n "ERROR|Traceback|Exception" data/logs/*_run.log
```

## 8) Show Results (Metrics + Charts)

Generate a readable summary, metrics CSV, latest allocation CSV, and charts:

```bash
python scripts/show_portfolio_results.py \
  --prefix pf1 \
  --output-dir data/output_data
```

Useful variants:

```bash
# summary + CSV only (skip charts)
python scripts/show_portfolio_results.py --prefix pf1 --output-dir data/output_data --no-plots

# see all options
python scripts/show_portfolio_results.py --help
```

Generated files:
- `data/output_data/pf1-strategy-vs-buyhold-metrics.csv`
- `data/output_data/pf1-allocation-latest.csv`
- `data/output_data/pf1-charts/pf1-portfolio-cum-returns.png`
- `data/output_data/pf1-charts/pf1-portfolio-drawdown.png`
- `data/output_data/pf1-charts/pf1-stocks-cum-returns-grid.png`

Metrics note:
- `Window PnL` and `Window Return` are the primary fields for strategy profit/loss interpretation.
- Portfolio-level metrics include cash balance; stock-level metrics are stock-sleeve focused.

## 9) Daily Operating Routine (short version)

```bash
# 1) update pf1-portfolio-trades.csv and pf1-cash-ledger.csv (TX_PRICE required for BUY/SELL rows)

# 2) run one command; it will skip market/LLM steps when already current
python scripts/daily_portfolio_update.py \
  --prefix pf1 \
  --input-dir data/input_data \
  --output-dir data/output_data \
  --llm ds \
  --config-path data/config/base.toml \
  --paper-trading

# optional: disable auto LLM test and only use existing decision state_dict files
python scripts/daily_portfolio_update.py \
  --prefix pf1 \
  --input-dir data/input_data \
  --output-dir data/output_data \
  --no-auto-run-llm-test
```

## 10) Notes

- Portfolio prefix is for portfolio-specific files and model outputs.
- Market data cache is shared by ticker and unprefixed.
- `daily_portfolio_update.py` is designed to be safely re-runnable (idempotent).
- For paper-trading portfolios, keep a synthetic initial cash deposit in `<prefix>-cash-ledger.csv` to avoid divide-by-zero portfolio baselines.
- For stricter operations, use your own date windows and run policy controls from config/prompt files.
