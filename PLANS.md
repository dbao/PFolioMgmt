# PLANS.md

## Current Status

The original migration plan has largely been executed. The codebase is now in a mid-stream stabilization phase rather than an initial redesign phase.

Implemented:
- signal-first LLM output contract
- horizon-aware train/test runs
- downstream model training and inference
- `signal_history.csv` and `decision_history.csv`
- signal-quality evaluation
- decision-quality evaluation for `1d` and `5d`
- daily portfolio rebuild
- separate paper-trading replay and reporting outputs
- merged portfolio metrics plus dashboard chart generation

Still open:
- proper `20d` Top-N portfolio-policy implementation
- monthly mixed-pool reconstruction and retained-name logic
- clearer portfolio-policy module boundaries
- better stock-level reporting consistency in dashboard metrics

## Immediate Priorities

### 1. Formalize portfolio-policy modules

Objective:
- separate paper-trading replay logic from the broader policy design
- make `1d`, `5d`, and `20d` policy modules explicit instead of partly embedded in orchestration scripts

Needed:
- `1d` defensive exit policy module
- `5d` tactical buy/sell policy module
- `20d` Top-N ranking policy module

### 2. Implement the real `20d` strategy layer

Objective:
- replace the placeholder symmetric treatment of `20d`
- support monthly selection using Top-N ranking from the mixed candidate pool

Needed:
- mixed monthly candidate-pool builder
- retained holding filter
- retained-name cap
- Top-N portfolio constructor
- monthly rebalance / refresh cadence logic

### 3. Tighten reporting semantics

Objective:
- keep portfolio-level metrics rigorous
- avoid mixing held-day time series with trade-based strategy summaries without labeling the difference

Needed:
- optional full-calendar stock strategy curves
- clearer trade summary metrics
- explicit stock-level exposure metrics

### 4. Keep documentation synchronized

Source-of-truth docs that should stay aligned:
- `AGENTS.md`
- `PLANS.md`
- `docs/signal_decision_context.md`
- `docs/context.md`
- `playbook.md`

## Operational Reality

The current runtime should be understood as:

```text
market data
  -> horizon-aware LLM simulation
  -> raw signal export
  -> downstream policy output
  -> dataset build / model training / evaluation
  -> portfolio update
  -> separate paper-trading replay
  -> metrics + dashboard reporting
```

The remaining work is mostly around:
- stronger portfolio-policy structure
- full monthly strategy implementation
- doc and reporting rigor
