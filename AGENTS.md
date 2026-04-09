# AGENTS.md

## Project Overview
This project extends an LLM-based stock-evaluation system into a research-oriented signal and portfolio-decision framework.

The current system uses an LLM to analyze:
- short-term information
- middle-term information
- long-term information
- reflection-term information
- stock price momentum
- news
- filing-derived information such as 10-K / 10-Q summaries

The original system focused on discrete `buy` / `hold` / `sell` output. The redesigned system replaces that with a cleaner continuous stock-level signal design built from structured LLM outputs.

## Primary Goal
Upgrade the current LLM pipeline so that it produces:
- bullishness
- confidence
- risk
- summary_reason
- memory indices

The project should preserve memory-ranking behavior while improving signal design, historical validation, and downstream portfolio logic.

## Current Implementation Status
The redesign is no longer just planned. The current codebase already implements the main contract:
- the LLM runtime emits signal-oriented fields rather than treating `buy` / `hold` / `sell` as the primary contract
- downstream policy results are stored separately from raw signal results
- train/test artifacts are horizon-aware
- signal datasets, downstream model training, signal evaluation, decision evaluation, daily portfolio update, paper-trading replay, and reporting all exist as separate scripts

What is implemented today:
- raw signal export via `signal_history.csv`
- downstream policy export via `decision_history.csv`
- horizon-specific decision logs under `data/logs/<TICKER>_h<HORIZON>_decision.log`
- downstream model training under `data/model/signal/h<horizon>/model.pkl`
- separate paper-trading outputs under `data/output_data/{prefix}-paper-*.csv`

What remains incomplete:
- `20d` still lacks its intended Top-N portfolio-policy implementation
- `evaluate_decision_quality.py` only supports `1d` and `5d`
- the monthly candidate-pool / retained-name logic is still a design target, not a full runtime module

## Core Design Principles

### 1. Keep memory ranking behavior unchanged
The system already uses memory ids to identify which pieces of information matter most for:
- short-term memory
- middle-term memory
- long-term memory
- reflection-term memory

This behavior should remain consistent.

The redesign should preserve:
- the concept of ranking or citing the most relevant memory items
- the output structure for memory indices
- the usefulness of memory ranking for deciding what information persists longer

### 2. Move from discrete-only output to continuous signal output
The preferred LLM output is:
- `bullishness`: float in `[-1, 1]`
- `confidence`: float in `[0, 1]`
- `risk`: float in `[0, 1]`

Definitions:
- bullishness:
  - `-1` = very bearish for the target horizon
  - `0` = neutral / mixed
  - `+1` = very bullish for the target horizon
- confidence:
  - how confident the model is in its directional assessment
- risk:
  - higher means greater uncertainty, instability, or downside risk

### 3. Keep the LLM focused on signal generation only
The LLM is a signal generator, not the final decision engine.

Final stock actions should be computed downstream from the signal. The LLM response should not include a discrete `investment_decision`.

Current runtime note:
- legacy `investment_decision` fields may still appear in some historical reflection records or old logs
- they are not the intended source-of-truth contract anymore
- the active decision path is downstream policy output

### 4. Horizon must be configurable
The target investment horizon must not be hardcoded.

Use:
- `target_horizon_days`

Supported roles:
- `1d`: daily defensive monitoring
- `5d`: weekly tactical decision layer
- `20d`: monthly strategic ranking layer

The implementation must support:
- multiple portfolios
- multiple horizons per portfolio

The system should be designed around the combined run identity:
- `(portfolio_id, target_horizon_days)`

Artifacts, logs, outputs, evaluation results, and cached datasets should be attributable to both portfolio and horizon.

### 5. Different horizons serve different portfolio roles
The horizons are not symmetric.

- `1d`:
  - sell-only defensive monitor
  - applies to held names only
  - if `1d` says `sell`, exit regardless
  - `1d` does not open new positions

- `5d`:
  - weekly tactical layer
  - can both buy and sell
  - removes held names that deteriorate
  - can replace removed names from the existing evaluated pool

- `20d`:
  - primary monthly strategic ranking horizon
  - used to construct the portfolio with Top-N selection
  - strongest match to the monthly stock-selection workflow

### 6. Monthly selection is the primary use case
The main target use case is monthly or medium-horizon stock selection, not day trading.

Therefore:
- medium-term direction matters more than intraday timing
- durable catalysts matter more than momentary noise
- fundamentals should matter meaningfully for `20d` reasoning
- shorter horizons should support risk control and tactical adjustments, not replace the monthly objective

## Existing Prompting Context
The current project has:
- a training template
- a testing template
- `investment_info` containing the structured stock information
- a JSON-schema-based output format
- a system prompt that requires valid JSON only

The redesign should preserve this overall pattern.

## Input Philosophy For `investment_info`
`investment_info` should contain compact, high-signal information only.

Do not flood the LLM with raw filings, long headline lists, or redundant indicators. The goal is to give the model a concise but information-dense snapshot that is appropriate for the target horizon.

### Approved data sources
The input data is constrained as follows:
- 10-K / 10-Q filing content comes from `sec-api`
- daily news comes from Alpaca
- financial and market data comes from Yahoo Finance

### Market and price summary
Yahoo Finance should be the source for compact market-data features such as:
- latest close
- `1d`, `5d`, `20d`, `60d` returns
- `MA20`, `MA50`
- price vs `MA20`
- price vs `MA50`
- `RSI14`
- `20d` realized volatility
- drawdown from recent high
- distance to `52w` high
- relative volume

These are preferred over sending raw OHLCV sequences.

### Filing-derived fundamentals
`sec-api` should be used to derive compact filing summaries rather than passing raw filing text.

Preferred filing inputs include:
- revenue trend
- earnings / profitability trend
- margin trend
- leverage / liquidity summary
- top filing positives
- top filing risks
- management or business outlook summary when material

### News and catalysts
Alpaca news should be summarized, not dumped raw.

Preferred news inputs include:
- most relevant recent positive catalysts
- most relevant recent negative catalysts
- catalyst type
- recency
- simple durability judgment such as short-lived vs durable

### Market regime context
The input should include compact market context to avoid confusing stock-specific strength with broad market beta.

Preferred additions:
- broad index trend over the same horizon, such as `SPY` or `^GSPC`
- stock excess return versus the broad market over the same horizon
- VIX level and short-term VIX change

VIX and index trend should be treated as compact regime context, not dominant prompt content.

### Horizon-aware emphasis
The same raw data should be summarized differently by horizon:
- `1d`:
  - emphasize latest price action, freshest news, immediate catalyst risk, and market/VIX regime
- `5d`:
  - emphasize short-term momentum, recent catalysts, tactical risk, and relative performance versus the market
- `20d`:
  - emphasize `20d` / `60d` trend, filing fundamentals, catalyst durability, and market-relative strength

## Required Output Design

### Train output
Training output should include:
- summary_reason
- bullishness
- confidence
- risk
- short_memory_index
- middle_memory_index
- long_memory_index
- reflection_memory_index

### Test output
Inference / test LLM output should include:
- summary_reason
- bullishness
- confidence
- risk
- short_memory_index
- middle_memory_index
- long_memory_index
- reflection_memory_index

## Signal-to-Decision Framework

### Core principle
The LLM outputs raw stock-level fields:
- bullishness
- confidence
- risk

These are combined into a downstream signal score.

Default formula:

```python
signal_score = bullishness * confidence * (1 - risk)
```

This signal is the primary output used for downstream decision-making.

### Experiment-friendly modeling is required
The downstream decision layer should be designed for easy experimentation rather than a single hardcoded mapper.

Keep these layers separate:
- LLM signal generation
- historical dataset building
- decision-model training
- portfolio policy
- evaluation and comparison

This should make it easy to try different:
- feature sets
- targets
- model families
- threshold policies
- ranking policies

Recommended initial defaults:
- train separate downstream models for `1d`, `5d`, and `20d`
- pool training data across portfolios for a given horizon
- use horizon-specific forward excess return versus a broad market benchmark as the primary target
- use the trained model output, not the raw handcrafted score, for live ranking and retention once the model is available
- use time-ordered training / validation / test splits, never random splits

Alternatives to keep available for later reevaluation:
- one shared horizon-aware model instead of separate per-horizon models
- portfolio-specific models instead of pooled-by-horizon models
- direct action classification or ordinal classification instead of return-style regression
- raw `signal_score` fallback for ranking when no trained model is available
- more advanced calibration layers after the initial modeling baseline is proven

### Thresholds are downstream policy
Thresholds should be configurable and should not be embedded in the LLM prompt contract.

Use tunable config such as:
- `buy_score_threshold`
- `sell_score_threshold`
- `risk_veto_threshold`

Thresholds and other action rules should be swappable without changing the LLM-output pipeline.

Current runtime behavior:
- if a trained horizon-specific model exists, the runtime uses predicted excess return plus thresholds
- otherwise the runtime falls back to baseline policy logic derived from `signal_score`

### Role of evaluation metrics
Metrics such as:
- Information Coefficient (`IC`)
- Sharpe Ratio (`Sharpe`)
- Hit Rate (`HR`)

are used to validate and calibrate the signal historically.

They are not direct trading decisions.

They answer:
- whether the signal predicts future returns
- whether the signal has directional value
- whether a strategy built on the signal is attractive

## Decision Approaches

### Threshold strategy
Threshold-based decisions are supported as a baseline downstream policy.

Example:

```python
if signal_score > buy_threshold:
    decision = "buy"
elif signal_score < sell_threshold:
    decision = "sell"
else:
    decision = "hold"
```

Thresholds should be chosen by backtesting and may evolve over time.

### Top-N ranking strategy
Top-N ranking is the preferred strategic decision framework for this project.

Reason:
- the signal is continuous and naturally suited for ranking
- the project is oriented toward stock selection from a candidate pool
- Top-N is more robust than fixed thresholds across changing regimes
- it fits the monthly portfolio workflow

## Horizon-Specific Portfolio Logic

### 1d policy
- run daily
- evaluate held names only
- if `1d = sell`, trigger immediate exit
- `1d buy` does not open a new position
- `1d hold` means no action

Current paper-trading replay uses `1d sell` as the highest-priority exit rule.

### 5d policy
- run weekly
- evaluate all 10 names in the current evaluated pool
- invested names with `5d = sell` are removed from the invested portfolio
- removed names remain in watchlist/history only
- non-invested names are eligible as replacements only if `5d = buy`
- replacement candidates are ranked by `5d signal_score`
- if no eligible replacement exists, the portfolio may remain underinvested

Current paper-trading replay supports `5d buy` / `5d sell`, but not the full intended 10-name tactical pool logic.

### 20d policy
- run every 20 trading days / monthly cycle
- use Top-N selection as the primary portfolio-construction rule
- external app remains the primary source of new candidates
- overlap between new names and current holdings is allowed
- the final 10-name evaluation pool is rebuilt as a mixed set
- the invested portfolio size target is 6 names out of that 10-name pool

Current status:
- `20d` simulation and model training paths exist
- the full Top-N monthly portfolio-policy module is not yet implemented

## Monthly Candidate Pool Logic
The external app uses a multi-factor algorithm over a much broader universe, so its candidate set should carry more weight than FinQuant's retained names.

Default monthly pool rule:
- external app provides the primary incoming candidate set
- allow up to 3 retained strong names from the existing holdings
- those retained names can replace weaker incoming names before the final 10-name evaluation pool is set
- final invested portfolio is selected from the mixed 10-name pool

## Retention Rule For Existing Holdings
Existing holdings are eligible for retention into the next monthly mixed pool only if:
- they are currently held
- they are not `1d sell`
- they are not `5d sell`

Among eligible holdings:
- rank by `20d signal_score`
- keep up to top 3 into the next monthly mixed pool

This is the initial rule and may be tuned later.

## Validation Workflow
Historical validation should use:
- `IC` to test predictive power
- `Sharpe` to test the portfolio usefulness of a strategy using the signal
- `HR` as a secondary directional metric

These metrics should be used to:
- validate the signal
- compare prompt versions
- compare signal formulas
- tune threshold strategy if thresholds are used
- tune `N` if Top-N strategy is used

Do not confuse:
- signal evaluation metrics
with
- live trading decisions

Correct structure:

```text
LLM -> bullishness/confidence/risk
    -> signal_score
    -> decision rule
    -> buy / hold / sell

historical validation:
signal_score + future returns
    -> IC / HR / Sharpe
    -> validate and tune decision rule
```

### Preferred downstream architecture
The implementation should keep these responsibilities separate:
- signal generation module
- dataset builder module
- model interface / model adapters
- portfolio-policy module
- experiment runner / evaluation module

The downstream model interface should be easy to swap so different model choices can be compared without rewriting the pipeline.

### Preferred initial runtime flow
Historical path:
- build `investment_info`
- run LLM
- store raw LLM outputs
- compute future horizon outcome from market data
- train downstream model
- backtest decision policy

Test / live path:
- build `investment_info`
- run LLM
- get raw LLM outputs
- run the trained downstream model
- apply horizon-specific portfolio policy
- produce final action

The trained model should feed the policy layer; it should not replace the policy layer.

## Multi-Portfolio And Multi-Horizon Requirement
The original app supports multiple portfolios. The redesign must preserve that and add support for multiple horizons within each portfolio.

Treat:
- each portfolio as an independent experiment group
- each horizon as an independent sub-run within that portfolio

The system should evolve from:

```text
portfolio -> train/test
```

to:

```text
(portfolio_id, target_horizon_days) -> train/test/evaluate
```

This affects:
- prompt generation
- environment and label construction
- signal histories
- prompt logs
- decision logs
- evaluation datasets
- backtest metrics
- experiment comparisons

## Current Documentation Status
The durable design should be reflected consistently in:
- `AGENTS.md`
- `PLANS.md`
- `docs/signal_decision_context.md`
- `playbook.md`
