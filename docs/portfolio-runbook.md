# Portfolio Workflow Runbook

This runbook documents the current operational flow for running the portfolio application end-to-end.

## Naming Model

- Portfolio-specific files use an optional prefix (for multi-portfolio support), e.g. `pf1-portfolio-trades.csv`
- Market data is a shared cache by ticker (no prefix), e.g. `equity-data-mcd.pkl`

Examples below use `pf1` as the portfolio prefix.

## 1. Manually maintain portfolio inputs

Edit these files under `data/input_data/`:

- `pf1-portfolio-trades.csv`
- `pf1-cash-ledger.csv`

Notes:
- `portfolio-trades.csv` is the source of truth for buys/sells
- `cash-ledger.csv` is the source of truth for manual cash entries (deposits/withdrawals, etc.)

## 2. Update shared market data cache

Use `scripts/update_market_data.py` to refresh ticker market data from the trades file.

```bash
# Refresh missing dates (incremental update) for all active holdings in pf1 portfolio
python scripts/update_market_data.py \
  --prefix pf1 \
  --start-date 2025-01-01 \
  --end-date 2026-02-26 \
  --output data/input_data \
  --update
```

What this does:
- Reads `data/input_data/pf1-portfolio-trades.csv`
- Finds active holdings (net quantity > 0)
- Updates shared ticker cache files like:
  - `data/input_data/equity-data-mcd.pkl`
  - `data/input_data/equity-data-dis.pkl`

## 3. Run LLM portfolio workflow (train / test / daily)

### 3a. Train run (do this first if no train checkpoint exists)

`run_portfolio.py` runs the LLM simulation for each active ticker in your portfolio.

```bash
# Train all active tickers in pf1 portfolio
python scripts/run_portfolio.py \
  --prefix pf1 \
  --portfolio-path data/input_data/{prefix}portfolio-trades.csv \
  --start-time 2025-01-01 \
  --end-time 2025-10-31 \
  --config-path data/config/base.toml \
  --run-model train \
  --llm gpt \
  --log-prompt
```

Output (per ticker, prefixed by portfolio):
- checkpoints under `data/model/train/checkpoint/pf1-<ticker>/`
- results under `data/model/train/pf1-<ticker>/`

### 3b. Test run (do this if no test result exists)

```bash
# Test all active tickers in pf1 portfolio
python scripts/run_portfolio.py \
  --prefix pf1 \
  --portfolio-path data/input_data/{prefix}portfolio-trades.csv \
  --start-time 2025-11-01 \
  --end-time 2026-02-26 \
  --config-path data/config/base.toml \
  --run-model test \
  --llm gpt \
  --log-prompt
```

Output (per ticker, prefixed by portfolio):
- checkpoints under `data/model/test/checkpoint/pf1-<ticker>/`
- results under `data/model/test/pf1-<ticker>/`

### 3c. Daily continuation run (incremental LLM run)

Current status:
- `run_portfolio.py` is a batch wrapper for `sim` (train/test), not `sim-checkpoint`
- For a daily continuation from checkpoint, run `llm_trading.py sim-checkpoint` per ticker

```bash
# Continue TRAIN simulation for one ticker from checkpoint (example: MCD)
python scripts/llm_trading.py sim-checkpoint \
  --prefix pf1 \
  --ticker mcd \
  --config-path data/config/base.toml \
  --run-model train \
  --llm gpt \
  --log-prompt
```

```bash
# Continue TEST simulation for one ticker from checkpoint (example: DIS)
python scripts/llm_trading.py sim-checkpoint \
  --prefix pf1 \
  --ticker dis \
  --config-path data/config/base.toml \
  --run-model test \
  --llm gpt \
  --log-prompt
```

If you want portfolio-wide checkpoint continuation, add that as a future enhancement to `run_portfolio.py`.

## 4. Make manual changes based on LLM output (if needed)

Typical manual actions:
- update `pf1-portfolio-trades.csv` for new buys/sells
- update `pf1-cash-ledger.csv` for deposits/withdrawals or manual cash adjustments

After manual edits:
- rerun market-data refresh (Step 2) if new tickers were added or dates are missing

## 5. Rebuild portfolio daily/performance outputs

Run the daily portfolio pipeline after trades/cash updates.

```bash
# Rebuild portfolio/cash/performance CSVs for pf1
# By default, this also refreshes market data first up to the latest expected close date
# (during session: previous business day; after close: today; weekend: previous business day).
python scripts/daily_portfolio_update.py \
  --prefix pf1 \
  --input-dir data/input_data \
  --output-dir data/output_data
```

Generated portfolio-specific outputs:
- `data/output_data/pf1-portfolio-daily.csv`
- `data/output_data/pf1-cash-daily.csv`
- `data/output_data/pf1-portfolio-total-daily.csv`
- `data/output_data/pf1-performance-daily.csv`

## Quick Daily Sequence (recommended)

```bash
# 1) edit pf1-portfolio-trades.csv / pf1-cash-ledger.csv manually

# 2) refresh shared ticker market data
python scripts/update_market_data.py --prefix pf1 --start-date 2025-01-01 --end-date 2026-02-26 --output data/input_data --update

# 3) run/continue LLM simulations as needed (train/test/checkpoint)
#    (run_portfolio.py for batch train/test, llm_trading.py sim-checkpoint per ticker)

# 4) review LLM outputs and make manual portfolio/cash changes if needed

# 5) rebuild portfolio performance outputs
python scripts/daily_portfolio_update.py --prefix pf1
```
