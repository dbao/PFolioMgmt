# FinQuant Playbook

This playbook is the current operational guide for the FinQuant research workflow.

It reflects the code as it works today:
- market data is cached per ticker under `data/input_data/`
- LLM output is signal-only:
  - `bullishness`
  - `confidence`
  - `risk`
  - `summary_reason`
  - memory indices
- downstream policy decisions are generated separately and stored in:
  - `policy_result_series_dict`
  - `decision_history.csv`
  - horizon-specific decision logs
- train/test runs are isolated by:
  - portfolio
  - ticker
  - horizon
  - run mode
- paper trading is rebuilt into separate output files and does not write back into the base input ledgers

## Repo Root

Run all commands from the repo root:

```bash
cd /Users/dbao/Projects/trading/FinQuant
```

## Environment

Recommended first-time setup:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

Environment variables may be required depending on data providers and model configuration:
- `ALPACA_KEY`
- `ALPACA_KEY_SECRET_KEY`
- `SEC_KEY`

Yahoo Finance data does not require credentials.

## Current Architecture

The runtime is split into these layers:

1. Market-data preparation
2. Horizon-aware LLM simulation
3. Raw signal history export
4. Downstream dataset building
5. Horizon-specific downstream model training
6. Signal-quality and decision-quality evaluation
7. Portfolio update and paper-trading replay
8. Metrics and dashboard reporting

Important separation:
- the LLM does not own the final decision contract
- raw signal generation and downstream action policy are separate

## Files And Artifacts

### Input files

Manual source-of-truth files live under `data/input_data/`:
- `{prefix}-portfolio-trades.csv`
- `{prefix}-cash-ledger.csv`

Shared ticker market-data cache files also live under `data/input_data/`:
- `equity-data-<ticker>.pkl`

Examples:
- `data/input_data/pf2-portfolio-trades.csv`
- `data/input_data/pf2-cash-ledger.csv`
- `data/input_data/equity-data-pltr.pkl`

### Train/test result directories

Per-run outputs are stored by `(portfolio, ticker, horizon, run_mode)`:

```text
data/model/train/<prefix>-<ticker>-h<horizon>/agent_1/
data/model/test/<prefix>-<ticker>-h<horizon>/agent_1/
```

Examples:
- `data/model/train/pf2-pltr-h1/agent_1/`
- `data/model/test/pf2-pltr-h5/agent_1/`

Key files inside agent directories:
- `state_dict.pkl`
- `signal_history.csv`
- `decision_history.csv`

### Logs

Horizon-aware logs are stored under `data/logs/`:
- `<TICKER>_h<HORIZON>_run.log`
- `<TICKER>_h<HORIZON>_decision.log`
- `<TICKER>_h<HORIZON>_llm_request.log`
- `<TICKER>_prompt.log`

Examples:
- `data/logs/PLTR_h1_decision.log`
- `data/logs/PLTR_h5_run.log`

The decision logs are currently the durable source for full horizon decision history during paper-trading replay and decision-quality evaluation.

## Market Data

### What `update_market_data.py` stores

Each ticker pickle includes:
- OHLCV price data from Yahoo Finance
- filing text or extracted filing content from `sec-api`
- Alpaca news summaries
- benchmark and VIX market context
- compact Yahoo metadata

### Update one ticker

```bash
python scripts/update_market_data.py \
  --symbol TSLA \
  --start-date 2025-01-01 \
  --end-date 2026-04-08 \
  --output data/input_data
```

### Incremental update

If a ticker pickle already exists, `--update` can infer the start date from the existing pickle.
When `--end-date` is omitted with `--update`, it defaults to the latest expected US market close date.

```bash
python scripts/update_market_data.py \
  --symbol TSLA \
  --output data/input_data \
  --update
```

### Update all symbols referenced by a portfolio

```bash
python scripts/update_market_data.py \
  --prefix pf2 \
  --portfolio-path 'data/input_data/{prefix}portfolio-trades.csv' \
  --output data/input_data \
  --update
```

### Use `^GSPC` and `^VIX`

```bash
python scripts/update_market_data.py \
  --symbol NVDA \
  --start-date 2025-01-01 \
  --end-date 2026-04-08 \
  --benchmark-symbol ^GSPC \
  --vix-symbol ^VIX \
  --output data/input_data \
  --update
```

## Inspect Pickles

### Inspect market-data pickle

```bash
python scripts/pickle_viewer.py \
  --pickle data/input_data/equity-data-pltr.pkl \
  --type 1 \
  --count 5 \
  --show-market-context \
  --show-yahoo-meta
```

### Inspect train/test state

```bash
python scripts/pickle_viewer.py \
  --pickle data/model/test/pf2-pltr-h5/agent_1/state_dict.pkl \
  --type 2 \
  --count 5
```

## Train And Test Simulation

### Supported horizons

Current supported trading-day horizons:
- `1`
- `5`
- `20`

### Train a portfolio

```bash
python scripts/run_portfolio.py \
  --prefix pf2 \
  --portfolio-path 'data/input_data/{prefix}portfolio-trades.csv' \
  --start-time 2025-01-01 \
  --end-time 2026-04-08 \
  --config-path data/config/base.toml \
  --run-model train \
  --llm ds \
  --horizons 1,5,20 \
  --log-prompt
```

### Test a portfolio

```bash
python scripts/run_portfolio.py \
  --prefix pf2 \
  --portfolio-path 'data/input_data/{prefix}portfolio-trades.csv' \
  --start-time 2025-01-01 \
  --end-time 2026-04-08 \
  --config-path data/config/base.toml \
  --run-model test \
  --llm ds \
  --horizons 1,5,20 \
  --log-prompt
```

### Test-state behavior

- the first test run for a given `(prefix, ticker, horizon)` bootstraps from train state
- later test runs can extend the test window without discarding prior test history
- `run_portfolio.py` reuses existing state when the requested date range is already covered
- use `--fresh-start` only when you intentionally want to discard prior stored state for that run target

### Run one ticker directly

```bash
python scripts/run_one_stock.py sim \
  --prefix pf2 \
  --ticker PLTR \
  --start-time 2025-01-01 \
  --end-time 2026-04-08 \
  --config-path data/config/base.toml \
  --run-model test \
  --llm ds \
  --target-horizon-days 5 \
  --log-prompt
```

### Resume one interrupted ticker/horizon

```bash
python scripts/run_one_stock.py sim-checkpoint \
  --prefix pf2 \
  --ticker PLTR \
  --config-path data/config/base.toml \
  --run-model test \
  --llm ds \
  --target-horizon-days 5 \
  --log-prompt
```

## Signal Dataset And Downstream Models

### Build the merged signal dataset

Train dataset:

```bash
python scripts/build_signal_dataset.py \
  --run-dir data/model/train \
  --input-dir data/input_data \
  --output-csv data/model/signal/signal_dataset.csv
```

Test dataset:

```bash
python scripts/build_signal_dataset.py \
  --run-dir data/model/test \
  --input-dir data/input_data \
  --output-csv data/model/signal/test_signal_dataset.csv
```

The dataset contains, at minimum:
- raw signal fields
- `signal_score`
- realized forward return
- benchmark forward return
- target excess return

### Train horizon-specific downstream models

```bash
python scripts/train_signal_model.py \
  --dataset-csv data/model/signal/signal_dataset.csv \
  --output-dir data/model/signal \
  --horizons 1,5,20 \
  --model-type ridge
```

Outputs:
- `data/model/signal/h1/model.pkl`
- `data/model/signal/h5/model.pkl`
- `data/model/signal/h20/model.pkl`

Current default downstream decision behavior:
- if a trained model exists for the horizon, use model-predicted excess return plus thresholds
- otherwise fall back to a baseline rule using raw `signal_score`

## Evaluation

### Evaluate signal quality

```bash
python scripts/evaluate_signal_quality.py \
  --dataset-csv data/model/signal/test_signal_dataset.csv \
  --output-csv data/model/signal/test_signal_quality_metrics.csv
```

### Evaluate decision quality

Use the test run directory, not the signal dataset CSV:

```bash
python scripts/evaluate_decision_quality.py \
  --dataset-csv data/model/test \
  --input-dir data/input_data \
  --horizons 1,5 \
  --output-csv data/model/signal/test_decision_quality_metrics.csv
```

Important:
- `evaluate_decision_quality.py` now reconstructs full decision history from the horizon decision logs
- supported horizons are currently `1` and `5`
- `20d` is intentionally excluded from this discrete decision-quality evaluator

## Daily Portfolio Update

### What `daily_portfolio_update.py` does

The daily orchestrator:
- checks market-data freshness for portfolio-relevant tickers
- optionally updates stale market data
- checks decision freshness
- auto-runs missing test-mode LLM simulations when enabled
- rebuilds base portfolio outputs
- optionally replays paper-trading decisions into separate paper ledgers

### Base update

```bash
python scripts/daily_portfolio_update.py \
  --prefix pf2 \
  --input-dir data/input_data \
  --output-dir data/output_data \
  --llm ds \
  --config-path data/config/base.toml \
  --no-paper-trading
```

### Paper-trading update

```bash
python scripts/daily_portfolio_update.py \
  --prefix pf2 \
  --input-dir data/input_data \
  --output-dir data/output_data \
  --llm ds \
  --config-path data/config/base.toml \
  --paper-trading
```

### Current paper-trading behavior

- base input ledgers remain the manual source of truth
- paper trading is written to separate files under `data/output_data/`
- legacy `AUTO_PAPER` input trade rows are ignored during replay
- legacy `AUTO_TRADES` input cash-ledger rows are ignored during rebuild
- replay uses full horizon decision logs, not just the latest truncated test state
- `1d sell` takes precedence over `5d`
- sells fully liquidate the position
- buys use available cash and equal-weight target logic for new entries
- paper buys are whole-share only
- leftover cash remains in the cash ledger

### Paper output files

Examples for `pf2`:
- `data/output_data/pf2-paper-portfolio-trades.csv`
- `data/output_data/pf2-paper-cash-ledger.csv`
- `data/output_data/pf2-paper-cash-daily.csv`
- `data/output_data/pf2-paper-portfolio-daily.csv`
- `data/output_data/pf2-paper-portfolio-total-daily.csv`
- `data/output_data/pf2-paper-performance-daily.csv`

## Show Results

### Generate metrics and charts

```bash
python scripts/show_portfolio_results.py \
  --prefix pf2 \
  --output-dir data/output_data \
  --input-dir data/input_data
```

This writes:
- `data/output_data/pf2-strategy-vs-buyhold-metrics.csv`
- `data/output_data/pf2-allocation-latest.csv`
- chart files under `data/output_data/pf2-charts/`

Current chart behavior:
- by default, chart files are generated
- a combined 4-panel dashboard image is created
- the dashboard is opened automatically after generation
- use `--no-plots` to skip chart generation

Dashboard file example:
- `data/output_data/pf2-charts/pf2-dashboard.png`

### Reporting semantics

Current metrics behavior:
- portfolio rows keep `Cumulative Return`
- stock strategy rows use:
  - `Trade PnL`
  - `Trade-Based Return`
- meaningless base-book rows are suppressed when the base book has no actual position history

## Recommended End-To-End Workflow

### Research / development flow

1. Update ticker market data.
2. Run train for the required horizons.
3. Build `signal_dataset.csv`.
4. Train downstream models.
5. Run test for the same horizons.
6. Build `test_signal_dataset.csv`.
7. Evaluate signal quality.
8. Evaluate decision quality for `1d` and `5d`.
9. Rebuild paper portfolio outputs.
10. Generate metrics and dashboard charts.

### Daily operational flow

```bash
# 1) refresh/rebuild using existing portfolio input ledgers
python scripts/daily_portfolio_update.py \
  --prefix pf2 \
  --input-dir data/input_data \
  --output-dir data/output_data \
  --llm ds \
  --config-path data/config/base.toml \
  --paper-trading

# 2) generate table + dashboard
python scripts/show_portfolio_results.py \
  --prefix pf2 \
  --output-dir data/output_data \
  --input-dir data/input_data
```

## Important Notes

- The LLM contract is now signal-only. Discrete `investment_decision` is a downstream policy artifact, not part of the intended LLM output contract.
- Horizon-specific decision logs are currently the durable full-history source used for:
  - paper-trading replay
  - decision-quality evaluation
- `evaluate_decision_quality.py` should be run against `data/model/test`, not against `signal_dataset.csv`.
- `20d` evaluation is not handled by the discrete decision evaluator. It needs ranking/backtest logic instead.
- For shell commands using `{prefix}` in zsh, quote the argument:
  - `'data/input_data/{prefix}portfolio-trades.csv'`
