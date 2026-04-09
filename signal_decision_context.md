# Signal To Decision Context

## Overview
The system produces structured LLM outputs:
- bullishness
- confidence
- risk

These should be combined into a continuous stock-level signal, not directly interpreted as the final decision engine.

Default downstream formula:

```python
signal_score = bullishness * confidence * (1 - risk)
```

This signal is the primary predictive object used for ranking, thresholding, validation, and portfolio construction.

## Current Runtime Status

The current codebase already implements most of this design:
- raw LLM signal history is exported to `signal_history.csv`
- downstream policy decisions are exported to `decision_history.csv`
- full horizon decision history is persisted in horizon-specific decision logs
- downstream models are trained separately by horizon
- daily paper-trading replay consumes downstream decisions rather than relying on the old direct LLM decision path

Important current limitation:
- `20d` does not yet have its intended Top-N monthly portfolio-policy implementation
- `evaluate_decision_quality.py` supports only `1d` and `5d`

## Separation Of Responsibilities

### LLM layer
The LLM is responsible for producing:
- bullishness
- confidence
- risk
- summary_reason
- memory indices

It is not the final portfolio decision engine.

### Decision layer
The downstream decision layer converts the signal into portfolio actions.

This layer may use:
- threshold-based rules
- Top-N ranking
- horizon-specific action rules

Current runtime behavior:
- trained horizon-specific models are used when available
- otherwise a baseline signal-score policy is used
- policy outputs are stored separately from reflection outputs

### Validation layer
Historical validation metrics are used to test and tune the signal and decision policy.

Use:
- Information Coefficient (`IC`)
- Hit Rate (`HR`)
- Sharpe Ratio (`Sharpe`)

These metrics are not direct live trading decisions.

## Multi-Portfolio And Multi-Horizon Scope
The system must support:
- multiple portfolios
- multiple horizons per portfolio

The correct run identity is:

```text
(portfolio_id, target_horizon_days)
```

This means the redesign should not treat horizon as one global setting shared across all portfolios.

Instead:
- each portfolio remains an independent run group
- each horizon is an independent sub-run inside that portfolio

This applies to:
- prompt generation
- training targets
- test runs
- signal histories
- decision histories
- historical evaluation datasets
- backtest metrics
- experiment comparisons

## Threshold Policy
Thresholds should be configurable and treated as downstream operating policy.

Expected configurable parameters:
- `buy_score_threshold`
- `sell_score_threshold`
- `risk_veto_threshold`

Threshold-based decisions remain useful for:
- sanity checks
- simple deployment cases
- comparison against ranking strategies

## Top-N Strategy
Top-N ranking is the preferred strategic portfolio-construction method for this project.

Reason:
- the signal is continuous and naturally rankable
- the project operates on a limited candidate pool selected by another app
- Top-N is more robust than fixed thresholds across market regimes
- it fits the monthly rebalance workflow

Monthly Top-N logic:
1. Build the final 10-name evaluation pool.
2. Compute signals for all names in that pool.
3. Rank names by the relevant strategic signal.
4. Select 6 names for the invested portfolio.

## Horizon Roles

### 1d horizon
`1d` is a daily defensive monitor, not a symmetric stock-selection horizon.

Policy:
- run every trading day
- evaluate held names only
- if `1d = sell`, exit regardless
- `1d buy` does not open a new position
- `1d hold` means no change

### 5d horizon
`5d` is a weekly tactical layer.

Policy:
- run weekly
- evaluate all 10 names in the current pool
- held names with `5d = sell` are removed from the invested portfolio
- removed names remain in watchlist/history only
- non-invested names are eligible replacements only if `5d = buy`
- rank eligible replacement names by `5d signal_score`
- if no eligible replacement exists, keep fewer invested names rather than forcing a weak entry

Current runtime note:
- paper-trading replay supports `5d buy` / `5d sell`
- the intended full 10-name tactical replacement module is still not fully implemented

### 20d horizon
`20d` is the primary monthly strategic ranking layer.

Policy:
- run every 20 trading days / monthly cycle
- use Top-N as the main portfolio-construction rule
- use `20d signal_score` as the primary strategic ranking input

Current runtime note:
- simulation and downstream model paths exist for `20d`
- the full monthly Top-N portfolio constructor remains future work

## Monthly Candidate Pool Construction
The external app uses a broader multi-factor model over a much larger universe, so its new candidate set should carry more weight than retained existing names.

Default monthly pool process:
1. Start from the external app candidate set.
2. Allow overlap with current holdings.
3. Allow up to 3 retained strong existing holdings to replace weaker incoming names.
4. Build the final 10-name mixed evaluation pool.
5. Select 6 invested names from that final pool.

The pool does not need to be exactly the 10 new names from the external app. Strong retained names may remain in the mixed pool.

## Retention Rule For Existing Holdings
Retention is based on strategic strength and tactical safety.

Eligible retained names must:
- be currently held
- not be `1d sell`
- not be `5d sell`

Among eligible names:
- rank by `20d signal_score`
- keep up to top 3 into the next monthly mixed pool

This is the initial retention rule and can be tuned later.

## LLM Output vs Derived Actions
The LLM response should contain raw signal fields only:
- `bullishness`
- `confidence`
- `risk`
- `summary_reason`
- memory indices

The LLM should not emit `investment_decision`.

Current implementation note:
- some old reflection records may still contain historical `investment_decision` values from prior runs
- these should be treated as legacy artifacts, not the intended contract

Discrete actions such as:
- `buy`
- `hold`
- `sell`

should be derived downstream from:
- `signal_score`
- threshold policy
- Top-N ranking rules
- horizon-specific portfolio logic

## Experiment-Friendly Downstream Modeling
The downstream decision layer should be built as a reusable modeling framework, not a single hardcoded formula.

The system should make it easy to try different:
- feature sets
- targets
- model families
- threshold rules
- ranking rules

### Preferred separation
Keep these layers independent:
1. LLM signal generation
2. historical dataset building
3. downstream model training / inference
4. portfolio policy
5. evaluation and experiment comparison

### Model flexibility
The implementation should support interchangeable downstream model choices such as:
- handcrafted score baseline
- linear regression
- logistic regression
- ordinal model
- tree-based model
- other future calibrated mappers

This allows the team to improve the decision layer without changing the LLM-response contract.

### Recommended initial defaults
Use these defaults first:
- train separate downstream models for `1d`, `5d`, and `20d`
- pool training data across portfolios for a given horizon
- use horizon-specific forward excess return versus a broad market benchmark as the primary target
- use the trained model output for live ranking and action support once the model is available
- keep raw `signal_score` as the baseline fallback
- use only time-ordered train / validation / test splits

These choices balance clarity, debuggability, and research value.

### Alternatives to reevaluate later
Keep these alternatives visible for future experimentation:
- one shared horizon-aware model instead of separate models per horizon
- one model per `(portfolio_id, target_horizon_days)` instead of pooled-by-horizon training
- direct action classification
- ordinal buy/hold/sell prediction
- using raw `signal_score` as the long-term primary ranking signal
- additional calibration or nonlinear model layers after the baseline is established

## Input Philosophy For `investment_info`
`investment_info` should contain compact, high-signal information only.

The prompt should not be overloaded with raw source material. The LLM should receive structured summaries that help it reason about direction, confidence, and risk for the chosen horizon.

### Data source constraints
Use only:
- `sec-api` for 10-K / 10-Q filing content
- Alpaca for daily news
- Yahoo Finance for financial and market data

### Recommended sections

#### 1. Price and trend summary
Use Yahoo Finance-derived features such as:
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

These should be summarized compactly rather than sending raw time series.

#### 2. Filing-derived fundamentals
Use `sec-api` to produce compact summaries, not raw filing dumps.

Recommended content:
- revenue trend
- earnings / profitability trend
- margin trend
- leverage / liquidity summary
- top filing positives
- top filing risks
- management or business outlook when material

#### 3. News and catalyst summary
Use Alpaca to produce compact recent-catalyst summaries.

Recommended content:
- recent positive catalysts
- recent negative catalysts
- catalyst type
- recency
- durability assessment

#### 4. Market regime context
Include compact market context so the model can separate stock-specific strength from broad market movement.

Recommended content:
- broad index trend such as `SPY` or `^GSPC`
- stock excess return versus the broad market over the same horizon
- VIX level
- short-term VIX change

Index trend and VIX should be treated as context, not dominant prompt content.

### Horizon-aware emphasis
The same data should be weighted differently by horizon:
- `1d`:
  - emphasize latest price action, freshest news, immediate catalyst risk, and VIX/index regime
- `5d`:
  - emphasize short-term momentum, recent catalysts, tactical risk, and market-relative strength
- `20d`:
  - emphasize `20d` / `60d` trend, filing fundamentals, catalyst durability, and strategic market-relative strength

### What to avoid
Avoid:
- raw filing text
- long unfiltered headline lists
- large tables of low-signal ratios
- redundant indicators that say the same thing in multiple ways

## Historical Evaluation
Use historical backtests and validation to answer:
- does the signal predict future returns?
- does the signal rank candidates well?
- does a strategy built from the signal improve portfolio outcomes?

Typical workflow:
1. Build a historical dataset with:
   - date
   - ticker
   - bullishness
   - confidence
   - risk
   - signal_score
   - future return for the chosen horizon
2. Train a horizon-specific downstream model.
3. Compute:
   - `IC`
   - `HR`
   - `Sharpe`
4. Compare:
   - prompt variants
   - signal formulas
   - model choices
   - threshold settings
   - Top-N sizes
   - horizon roles

Current tool mapping:
- `scripts/build_signal_dataset.py`
- `scripts/train_signal_model.py`
- `scripts/evaluate_signal_quality.py`
- `scripts/evaluate_decision_quality.py`

Current decision-quality evaluator behavior:
- expects a test run directory or decision-history source
- reconstructs full history from horizon decision logs when applicable
- currently supports only `1d` and `5d`

### Runtime flow
Historical / training path:
1. Build `investment_info`.
2. Run the LLM.
3. Store raw LLM outputs.
4. Compute future horizon outcome from market data.
5. Train the downstream model.
6. Backtest the policy.

Test / live path:
1. Build `investment_info`.
2. Run the LLM.
3. Get raw LLM outputs.
4. Run the trained downstream model.
5. Apply the horizon-specific portfolio policy.
6. Produce the final action.

## Documentation Alignment
This file is the durable design summary for post-LLM signal-to-decision behavior and should be kept aligned with:
- `AGENTS.md`
- `PLANS.md`
- `docs/context.md`
- `playbook.md`
