# Research and Design Context

## Why this redesign exists
The existing system asks the LLM for:
- buy
- hold
- sell

That is useful for application behavior but too coarse for:
- ranking
- backtesting
- calibration
- blending with a quantitative model

A richer output is needed.

The redesign introduces:
- bullishness
- confidence
- risk

This allows the LLM output to be treated more like a measurable signal than a one-step discrete action.

---

## Intended use case
The primary use case is monthly or medium-horizon stock selection.

This is not primarily a day-trading system.

That means:
- durable information matters more than microstructure noise
- fundamentals matter meaningfully
- momentum should be medium-term, not just very short-term
- catalysts should be evaluated for persistence, not just attention value

---

## Role of the LLM
The LLM is not the sole alpha engine.

It should act as:
- a reasoning layer
- a signal generation layer
- a narrative and catalyst interpreter
- a re-ranking or filtering layer on top of an existing monthly quantitative stock-selection model

The quant model remains the statistical backbone.

---

## Why not let the LLM make the final decision
Although the old app used discrete `buy` / `hold` / `sell`, the cleaner new design is to keep the LLM focused on reasoning and signal generation only.

The LLM should output:
- bullishness
- confidence
- risk

Portfolio actions should be derived downstream by code.

This keeps the design cleaner for:
- backtesting
- calibration
- ranking
- filtering
- future portfolio-policy changes without rerunning the LLM

Current implementation status:
- the runtime now follows this separation
- raw signal results and downstream policy results are stored separately
- paper trading replays downstream decisions into separate output ledgers

---

## Why keep memory ranking unchanged
The existing system saves and reuses information based on:
- short-term memory
- middle-term memory
- long-term memory
- reflection-term memory

This is an important part of the architecture.

The redesign should not change the meaning of memory ranking.
Instead, it should preserve the same behavior while improving the signal produced from the information.

---

## Horizon-specific reasoning matters
A 5-day prediction and a 20-day prediction should not be generated with the same mental weighting.

### Short horizon
Prioritize:
- recent momentum
- recent news
- short-term continuation
- reversal risk

### Medium horizon
Prioritize:
- medium-term momentum
- fundamentals
- catalyst durability
- stability and downside risk

This is why the system uses:
- `SHORT_HORIZON_GUIDANCE`
- `MEDIUM_HORIZON_GUIDANCE`

Current supported horizons:
- `1d`
- `5d`
- `20d`

---

## Feature philosophy
The model should not be flooded with raw features.
Use compact, high-signal summaries.

The `investment_info` block should contain compact, high-signal information only.

Data source constraints:
- 10-K / 10-Q content comes from `sec-api`
- daily news comes from Alpaca
- financial and market data comes from Yahoo Finance

For monthly reasoning, the preferred information categories are:

### Momentum
- 20d return
- 60d return
- distance to 52-week high

### Flow proxy
- relative volume
- OBV trend or similar accumulation proxy

### Fundamentals
- revenue growth
- EPS growth
- operating margin
- debt-to-equity
- valuation context

### Catalysts
- filing positives
- filing risks
- recent news catalysts

### Risk
- volatility
- drawdown
- broad market trend context
- VIX regime

### Optional context
- RSI
- ATR %

RSI and ATR are helpful as context, not primary drivers.

### Market context
To avoid confusing stock-specific strength with market beta, include compact market-regime context such as:
- broad index trend over the same horizon
- stock excess return versus the broad market
- VIX level and short-term VIX change

Market context should remain compact and supportive rather than dominating the prompt.

---

## Why bullishness / confidence / risk
These outputs make it possible to:
- backtest signal quality
- calibrate outputs to future returns
- rank stocks more finely than buy/hold/sell
- blend the LLM output with the existing monthly quant model

Example future composite usage:
- LLM as reranker
- LLM as filter
- LLM score as one feature in a broader alpha model

---

## Current downstream mapping reality
The current system does not rely on one permanent hardcoded threshold formula.

Instead:
- `signal_score = bullishness * confidence * (1 - risk)` is the baseline handcrafted score
- trained horizon-specific downstream models are used when available
- threshold policy remains configurable downstream
- paper-trading replay currently applies:
  - `1d sell` as defensive exit precedence
  - `5d buy` / `5d sell` as tactical actions
  - whole-share sizing with residual cash retained

The next architectural step is a clearer portfolio-policy module, especially for `20d` Top-N monthly construction.
