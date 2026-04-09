# prompt files
import os

# memory ids
short_memory_id_desc = "The id of the short-term information."
mid_memory_id_desc = "The id of the mid-term information."
long_memory_id_desc = "The id of the long-term information."
reflection_memory_id_desc = "The id of the reflection-term information."
train_memory_id_extract_prompt = "Provide the piece of information  related the most to the investment decisions from mainstream sources such as the investment suggestions major fund firms such as ARK, Two Sigma, Bridgewater Associates, etc. in the {memory_layer} memory?"
test_memory_id_extract_prompt = "Provide the piece of information related most to your investment decisions in the {memory_layer} memory?"

# trade summary
train_trade_reason_summary = "Explain the main evidence behind the stock's realized forward move over the target horizon."
test_trade_reason_summary = "Explain the main evidence behind your bullishness, confidence, and risk assessment over the target horizon."

# investment info
train_investment_info_prefix = "The current date is {cur_date}. The stock under analysis is {symbol}. The realized forward return over the next {target_horizon_days} trading day(s) is {future_record}.\n\n"
test_investment_info_prefix = "The ticker of the stock to be analyzed is {symbol} and the current date is {cur_date}. The target horizon is {target_horizon_days} trading day(s).\n\n"
test_sentiment_explanation = """For example, positive news about a company can lift investor sentiment, encouraging more buying activity which in turn can push stock prices higher. 
        Conversely, negative news can dampen investor sentiment, leading to selling pressure and a decrease in stock prices.
        News about competitors can also have a ripple effect on a company's stock price. 
        For instance, if a competitor announces a groundbreaking new product, other companies in the industry might see their stock prices fall as investors anticipate a loss of market share. The positive score, neutral score and negative score are sentiment score. 
        Sentiment score involves evaluating and interpreting subjective information in text data to understand the sentiments, opinions, or emotions expressed.
        The positive score, neutral score, and negative scores are ratios for proportions of text that fall in each category (so these should all add up to be 1).
        These are the most useful metrics if you want to analyze the context & presentation of how sentiment is conveyed or embedded in rhetoric for a given sentence.
"""
test_momentum_explanation = """The information below provides a summary of stock price fluctuations over the previous few days, which is the "Momentum" of a stock.
        It reflects the trend of a stock.
        Momentum is based on the idea that securities that have performed well in the past will continue to perform well, and conversely, securities that have performed poorly will continue to perform poorly.
        """
CONFLICT_RULES = {
    1: """When information conflicts, prioritize the most recent price action and the newest catalyst over older or longer-term information.
Do not average conflicting signals equally. You must resolve the conflict using this priority.""",

    5: """When information conflicts, prioritize near-term catalysts and recent momentum over long-term business quality.
Do not average conflicting signals equally. You must resolve the conflict using this priority.""",

    20: """When information conflicts, prioritize durable fundamentals and catalyst persistence over short-lived price movements.
Do not average conflicting signals equally. You must resolve the conflict using this priority."""
}

VERY_SHORT_HORIZON_GUIDANCE = """Horizon-specific reasoning guidance for very short-term horizon (1 trading day):

- Give the highest weight to the most recent price movement, the most recent news, and the latest sentiment change.
- Focus on the most immediate driver of next-day direction.
- Treat fresh catalysts such as earnings, analyst changes, macro surprises, or company-specific headlines as primary drivers.

- Use momentum mainly over the last 1 day and recent short-term trend as evidence of immediate continuation or reversal.
- Pay close attention to whether the latest move appears reactive, fragile, or likely to continue into the next session.

- Use fundamentals only as background context or a constraint, not as the primary driver of the next-day outlook.
- Long-term business quality matters less unless it directly explains the current move.

- Penalize unstable setups:
  - If signals conflict strongly, reduce confidence.
  - If volatility is elevated or the move appears overextended, increase risk.

- For this horizon, prioritize the newest catalyst and the most recent price reaction over longer-term narratives.

- Confidence should reflect the clarity of the immediate setup.
- Risk should reflect the probability that the next-day move is noisy, unstable, or reverses quickly.
"""

SHORT_HORIZON_GUIDANCE = """Horizon-specific reasoning guidance for short-term horizon (5 trading days):

- Give highest weight to recent price momentum (last 1–5 days), recent news, and sentiment changes.
- Focus on whether the current move is likely to continue over the next few trading days.
- Treat recent catalysts (earnings, product launches, analyst changes, macro events) as primary drivers.

- Use fundamentals mainly as a constraint or sanity check, not as the main driver of the decision.
- If fundamentals are weak but recent momentum and news are strong, short-term continuation is still possible.

- Pay close attention to overextension:
  - Overbought conditions or sharp recent gains may increase pullback risk.
  - Oversold conditions may indicate short-term rebound potential.

- Penalize unstable setups:
  - High volatility, large drawdowns, or conflicting signals should increase risk.
  - If signals conflict strongly, reduce confidence.

- Prefer continuation logic over long-term valuation.

- When information conflicts, prioritize near-term catalysts and recent momentum over long-term business quality.
- Do not average conflicting signals equally. You must resolve conflicts using the priority rules above.

- Confidence should reflect how clear and aligned the short-term signals are.
- Risk should reflect the probability that the current move reverses quickly within the next week.
"""

MEDIUM_HORIZON_GUIDANCE = """Horizon-specific reasoning guidance for medium-term horizon (20 trading days):

- Balance momentum, fundamentals, and catalyst durability.
- Use medium-term momentum (for example, multi-week trend) as confirmation, not the sole driver.

- Give meaningful weight to fundamentals:
  - Revenue growth, earnings growth, margins, and leverage should influence the direction.
  - Strong fundamentals support sustained upward movement; weak fundamentals limit upside or increase downside risk.

- Evaluate the durability of catalysts:
  - Distinguish between short-lived news and catalysts that can influence performance over multiple weeks.
  - Prefer catalysts that affect earnings outlook, business quality, growth expectations, or strategic positioning.

- Avoid over-reliance on short-term noise:
  - Do not overweight single-day moves, temporary sentiment spikes, or purely reactive price action.

- Incorporate valuation and risk:
  - Very stretched valuation or weakening balance-sheet quality can reduce bullishness or increase risk.
  - Stable companies with consistent operating performance should generally carry lower risk.

- Prefer sustained trends over sharp spikes:
  - Gradual and consistent upward trends are more reliable than sudden jumps.

- When information conflicts, prioritize durable fundamentals and catalyst persistence over short-lived price movement.

- Confidence should reflect the consistency between momentum, fundamentals, and catalysts.
- Risk should reflect uncertainty, instability, or potential downside over the next several weeks.
"""

HORIZON_CONFIG = {
    1: {
        "horizon_task_phrase": "the most immediate next-day direction",
        "horizon_guidance_block": VERY_SHORT_HORIZON_GUIDANCE,
    },
    5: {
        "horizon_task_phrase": "short-term continuation over the next week of trading",
        "horizon_guidance_block": SHORT_HORIZON_GUIDANCE,
    },
    20: {
        "horizon_task_phrase": "the expected behavior over the next several weeks rather than day-trading moves",
        "horizon_guidance_block": MEDIUM_HORIZON_GUIDANCE,
    },
}


# prompt = base_prompt.replace(
#     "${horizon_guidance_block}",
#     SHORT_HORIZON_GUIDANCE if horizon <= 5 else MEDIUM_HORIZON_GUIDANCE
# )


def get_horizon_config(target_horizon_days: int) -> dict:
    if target_horizon_days not in HORIZON_CONFIG:
        supported = ", ".join(str(v) for v in sorted(HORIZON_CONFIG))
        raise ValueError(
            f"Unsupported target_horizon_days={target_horizon_days}. "
            f"Supported values: {supported}"
        )
    config = dict(HORIZON_CONFIG[target_horizon_days])
    config["conflict_resolution_rule"] = CONFLICT_RULES[target_horizon_days]
    return config


def _load_prompt_file(filename: str, fallback: str) -> str:
    path = os.path.join("data", "config", filename)
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            return f.read()
    return fallback


# prompts
_train_prompt_fallback = """Given the following information, can you explain to me why the financial market fluctuation from current day to the next day behaves like this? Just summarize the reason of the decision.
    Your should provide a summary information and the id of the information to support your summary.

    ${investment_info}

    ${gr.complete_json_suffix_v2}
    Your output should strictly conforms the following json format without any additional contents: {"summary_reason": string, "short_memory_index": number, "middle_memory_index": number, "long_memory_index": number, "reflection_memory_index": number}
"""
# When cumulative return is positive or zero, you are a risk-seeking investor, positive information have a greater influence on your investment decisions, while negative information have a lesser impact.
# But when cumulative return is negative, you are a risk-averse investor, negative information have a greater influence on your investment decisions, while positive information have a lesser impact.
_test_prompt_fallback = """ Given the information, can you make an investment decision? Just summarize the reason of the decision.
    please consider only the available short-term information, the mid-term information, the long-term information, the reflection-term information.
    please consider the momentum of the historical stock price.
    When cumulative return is positive or zero, you are a risk-seeking investor.
    please consider how much share of the stock the investor holds now.   
    You should provide exactly one of the following investment decisions: buy or sell.
    When it is really hard to make a 'buy'-or-'sell' decision, you could go with 'hold' option.
    You also need to provide the id of the information to support your decision.

    ${investment_info}

    ${gr.complete_json_suffix_v2} }
"""

train_prompt = _load_prompt_file("train_prompt.txt", _train_prompt_fallback)
test_prompt = _load_prompt_file("test_prompt.txt", _test_prompt_fallback)
