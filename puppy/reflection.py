# sourcery skip: dont-import-test-modules
from rich import print
import os
import json
import logging
import guardrails as gd
from datetime import date
from .run_type import RunMode
from pydantic import BaseModel, Field
from httpx import HTTPStatusError
from typing import List, Callable, Dict, Union, Any, Tuple
from .chat import LongerThanContextError
from .signal_model import compute_signal_score
from .prompts import (
    short_memory_id_desc,
    mid_memory_id_desc,
    long_memory_id_desc,
    reflection_memory_id_desc,
    train_prompt,
    train_memory_id_extract_prompt,
    train_trade_reason_summary,
    train_investment_info_prefix,
    test_prompt,
    test_trade_reason_summary,
    test_memory_id_extract_prompt,
    test_investment_info_prefix,
    test_sentiment_explanation,
    test_momentum_explanation,
    get_horizon_config,
)

try:
    from guardrails.validators import ValidChoices  # type: ignore
except ImportError:
    ValidChoices = None  # type: ignore[assignment]
    logging.getLogger(__name__).warning(
        "guardrails.validators.ValidChoices is unavailable; proceeding without "
        "choice validators (guardrails-ai API changed)."
    )


def _maybe_validators(*args, **kwargs) -> List[Any]:
    """Return Guardrails validators if available, else an empty list.

    This keeps older code working across guardrails-ai versions where
    ``ValidChoices`` is no longer exported from ``guardrails.validators``.
    """
    if ValidChoices is None:
        return []
    return [ValidChoices(*args, **kwargs)]  # type: ignore[misc]


def _train_memory_factory(memory_layer: str, id_list: List[int]):
    class Memory(BaseModel):
        memory_index: int = Field(
            ...,
            description=train_memory_id_extract_prompt.format(
                memory_layer=memory_layer
            ),
            validators=_maybe_validators(id_list, on_fail="reask"),
        )

    return Memory


def _test_memory_factory(memory_layer: str, id_list: List[int]):
    class Memory(BaseModel):
        memory_index: int = Field(
            ...,
            description=test_memory_id_extract_prompt.format(memory_layer=memory_layer),
            validators=_maybe_validators(id_list),
        )

    return Memory


# train + test reflection model
def _train_reflection_factory(
    short_id_list: List[int],
    mid_id_list: List[int],
    long_id_list: List[int],
    reflection_id_list: List[int],
):
    LongMem = _train_memory_factory("long-level", long_id_list)
    MidMem = _train_memory_factory("mid-level", mid_id_list)
    ShortMem = _train_memory_factory("short-level", short_id_list)
    ReflectionMem = _train_memory_factory("reflection-level", reflection_id_list)

    class InvestInfo(BaseModel):
        if reflection_id_list:
            reflection_memory_index: List[ReflectionMem] = Field(
                ...,
                description=reflection_memory_id_desc,
            )
        if long_id_list:
            long_memory_index: List[LongMem] = Field(
                ...,
                description=long_memory_id_desc,
            )
        if mid_id_list:
            middle_memory_index: List[MidMem] = Field(
                ...,
                description=mid_memory_id_desc,
            )
        if short_id_list:
            short_memory_index: List[ShortMem] = Field(
                ...,
                description=short_memory_id_desc,
            )
        summary_reason: str = Field(
            ...,
            description=train_trade_reason_summary,
        )
        bullishness: float = Field(..., ge=-1.0, le=1.0)
        confidence: float = Field(..., ge=0.0, le=1.0)
        risk: float = Field(..., ge=0.0, le=1.0)

    return InvestInfo


def _test_reflection_factory(
    short_id_list: List[int],
    mid_id_list: List[int],
    long_id_list: List[int],
    reflection_id_list: List[int],
):
    LongMem = _test_memory_factory("long-level", long_id_list)
    MidMem = _test_memory_factory("mid-level", mid_id_list)
    ShortMem = _test_memory_factory("short-level", short_id_list)
    ReflectionMem = _test_memory_factory("reflection-level", reflection_id_list)

    class InvestInfo(BaseModel):
        summary_reason: str = Field(
            ...,
            description=test_trade_reason_summary,
        )
        bullishness: float = Field(..., ge=-1.0, le=1.0)
        confidence: float = Field(..., ge=0.0, le=1.0)
        risk: float = Field(..., ge=0.0, le=1.0)
        if short_id_list:
            short_memory_index: List[ShortMem] = Field(
                ...,
                description=short_memory_id_desc,
            )
        if mid_id_list:
            middle_memory_index: List[MidMem] = Field(
                ...,
                description=mid_memory_id_desc,
            )
        if long_id_list:
            long_memory_index: List[LongMem] = Field(
                ...,
                description=long_memory_id_desc,
            )
        if reflection_id_list:
            reflection_memory_index: List[ReflectionMem] = Field(
                ...,
                description=reflection_memory_id_desc,
            )

    return InvestInfo


def _format_memories(
    short_memory: Union[List[str], None] = None,
    short_memory_id: Union[List[int], None] = None,
    mid_memory: Union[List[str], None] = None,
    mid_memory_id: Union[List[int], None] = None,
    long_memory: Union[List[str], None] = None,
    long_memory_id: Union[List[int], None] = None,
    reflection_memory: Union[List[str], None] = None,
    reflection_memory_id: Union[List[int], None] = None,
) -> Tuple[
    List[str],
    List[int],
    List[str],
    List[int],
    List[str],
    List[int],
    List[str],
    List[int],
]:
    # add placeholder information if not memory is available
    # each memory has a duplicate because guardrails::ValidChoices does not support single choice
    if (short_memory is None) or len(short_memory) == 0:
        short_memory = ["No short-term information.", "No short-term information."]
        short_memory_id = [-1, -1]
    elif len(short_memory) == 1:
        short_memory = [short_memory[0], short_memory[0]]
        short_memory_id = [short_memory_id[0], short_memory_id[0]]  # type: ignore
    if (mid_memory is None) or len(mid_memory) == 0:
        mid_memory = ["No mid-term information.", "No mid-term information."]
        mid_memory_id = [-1, -1]
    elif len(mid_memory) == 1:
        mid_memory = [mid_memory[0], mid_memory[0]]
        mid_memory_id = [mid_memory_id[0], mid_memory_id[0]]  # type: ignore
    if (long_memory is None) or len(long_memory) == 0:
        long_memory = ["No long-term information.", "No long-term information."]
        long_memory_id = [-1, -1]
    elif len(long_memory) == 1:
        long_memory = [long_memory[0], long_memory[0]]
        long_memory_id = [long_memory_id[0], long_memory_id[0]]  # type: ignore
    if (reflection_memory is None) or len(reflection_memory) == 0:
        reflection_memory = [
            "No reflection-term information.",
            "No reflection-term information.",
        ]
        reflection_memory_id = [-1, -1]
    elif len(reflection_memory) == 1:
        reflection_memory = [reflection_memory[0], reflection_memory[0]]
        reflection_memory_id = [reflection_memory_id[0], reflection_memory_id[0]]  # type: ignore

    return (
        short_memory,
        short_memory_id,
        mid_memory,
        mid_memory_id,
        long_memory,
        long_memory_id,
        reflection_memory,
        reflection_memory_id,
    )


def _delete_placeholder_info(validated_output: Dict[str, Any]) -> Dict[str, Any]:
    if "reflection_memory_index" in validated_output and (
        (validated_output["reflection_memory_index"])
        and (validated_output["reflection_memory_index"][0]["memory_index"] == -1)
    ):
        del validated_output["reflection_memory_index"]
    if "long_memory_index" in validated_output and (
        (validated_output["long_memory_index"])
        and (validated_output["long_memory_index"][0]["memory_index"] == -1)
    ):
        del validated_output["long_memory_index"]
    if "middle_memory_index" in validated_output and (
        (validated_output["middle_memory_index"])
        and (validated_output["middle_memory_index"][0]["memory_index"] == -1)
    ):
        del validated_output["middle_memory_index"]
    if "short_memory_index" in validated_output and (
        (validated_output["short_memory_index"])
        and (validated_output["short_memory_index"][0]["memory_index"] == -1)
    ):
        del validated_output["short_memory_index"]

    return validated_output


def _render_prompt_for_log(
    prompt_template: str,
    investment_info: str,
    response_model: Any,
    prompt_params: Dict[str, Any],
) -> str:
    """Render prompt placeholders for logging/debugging.

    Guardrails fills placeholders internally at execution time. For log readability,
    we substitute:
    - ${investment_info}
    - ${gr.complete_json_suffix_v2}
    """
    rendered = prompt_template.replace("${investment_info}", investment_info)
    for key, value in prompt_params.items():
        rendered = rendered.replace(f"${{{key}}}", str(value))

    if hasattr(response_model, "model_json_schema"):
        schema = response_model.model_json_schema()
    else:
        schema = response_model.schema()

    suffix = (
        "Return ONLY valid JSON. Do not include markdown, comments, or extra text.\n"
        "Ensure the JSON matches this schema exactly:\n"
        f"{json.dumps(schema, ensure_ascii=True)}"
    )
    rendered = rendered.replace("${gr.complete_json_suffix_v2}", suffix)
    return rendered


def _add_momentum_info(momentum: int, investment_info: str) -> str:
    if momentum == -1:
        investment_info += (
            "The cumulative return of past 3 days for this stock is negative."
        )

    elif momentum == 0:
        investment_info += (
            "The cumulative return of past 3 days for this stock is zero."
        )

    elif momentum == 1:
        investment_info += (
            "The cumulative return of past 3 days for this stock is positive."
        )

    return investment_info


def _format_market_context_info(market_context: Union[Dict[str, Any], None]) -> str:
    if not market_context:
        return ""

    def _fmt_row(label: str, row: Dict[str, Any]) -> str:
        if not row:
            return ""
        open_price = row.get("open")
        close_price = row.get("close")
        high_price = row.get("high")
        low_price = row.get("low")
        volume = row.get("volume")
        parts = [f"{label}({row.get('symbol', label)})"]
        if open_price is not None and close_price is not None and open_price != 0:
            intraday_ret = (close_price - open_price) / open_price
            parts.append(f"open={open_price:.2f}")
            parts.append(f"close={close_price:.2f}")
            parts.append(f"intraday_ret={intraday_ret:.4f}")
        if high_price is not None:
            parts.append(f"high={high_price:.2f}")
        if low_price is not None:
            parts.append(f"low={low_price:.2f}")
        if volume is not None:
            parts.append(f"volume={float(volume):.0f}")
        return "; ".join(parts)

    benchmark_line = _fmt_row("Market index", market_context.get("benchmark", {}))
    vix_line = _fmt_row("Volatility index", market_context.get("vix", {}))
    lines = [line for line in [benchmark_line, vix_line] if line]
    if not lines:
        return ""
    return "Market context:\n" + "\n".join(lines) + "\n\n"


def _train_response_model_invest_info(
    cur_date: date,
    symbol: str,
    future_record: float,
    target_horizon_days: int,
    short_memory: List[str],
    short_memory_id: List[int],
    mid_memory: List[str],
    mid_memory_id: List[int],
    long_memory: List[str],
    long_memory_id: List[int],
    reflection_memory: List[str],
    reflection_memory_id: List[int],
    market_context_summary: Union[str, None] = None,
):
    # pydantic reflection model
    response_model = _train_reflection_factory(
        short_id_list=short_memory_id,
        mid_id_list=mid_memory_id,
        long_id_list=long_memory_id,
        reflection_id_list=reflection_memory_id,
    )
    # investment info + memories
    investment_info = train_investment_info_prefix.format(
        cur_date=cur_date,
        symbol=symbol,
        target_horizon_days=target_horizon_days,
        future_record=f"{future_record:.4f}",
    )
    if market_context_summary:
        investment_info += market_context_summary
    if short_memory:
        investment_info += "The short-term information:\n"
        investment_info += "\n".join(
            [f"{i[0]}. {i[1].strip()}" for i in zip(short_memory_id, short_memory)]
        )
        investment_info += "\n\n"
    if mid_memory:
        investment_info += "The mid-term information:\n"
        investment_info += "\n".join(
            [f"{i[0]}. {i[1].strip()}" for i in zip(mid_memory_id, mid_memory)]
        )
        investment_info += "\n\n"
    if long_memory:
        investment_info += "The long-term information:\n"
        investment_info += "\n".join(
            [f"{i[0]}. {i[1].strip()}" for i in zip(long_memory_id, long_memory)]
        )
        investment_info += "\n\n"
    if reflection_memory:
        investment_info += "The reflection-term information:\n"
        investment_info += "\n".join(
            [f"{i[0]}. {i[1].strip()}" for i in zip(reflection_memory_id, reflection_memory)]
        )
        investment_info += "\n\n"

    return response_model, investment_info


def _test_response_model_invest_info(
    cur_date: date,
    symbol: str,
    target_horizon_days: int,
    short_memory: List[str],
    short_memory_id: List[int],
    mid_memory: List[str],
    mid_memory_id: List[int],
    long_memory: List[str],
    long_memory_id: List[int],
    reflection_memory: List[str],
    reflection_memory_id: List[int],
    market_context_summary: Union[str, None] = None,
    momentum: Union[int, None] = None,
    technical_indicators: Union[str, None] = None,
):
    # pydantic reflection model
    response_model = _test_reflection_factory(
        short_id_list=short_memory_id,
        mid_id_list=mid_memory_id,
        long_id_list=long_memory_id,
        reflection_id_list=reflection_memory_id,
    )
    # investment info + memories
    investment_info = test_investment_info_prefix.format(
        symbol=symbol, cur_date=cur_date, target_horizon_days=target_horizon_days
    )
    if market_context_summary:
        investment_info += market_context_summary
    if short_memory:
        investment_info += "The short-term information:\n"
        investment_info += "\n".join(
            [f"{i[0]}. {i[1].strip()}" for i in zip(short_memory_id, short_memory)]
        )
        investment_info += test_sentiment_explanation
        investment_info += "\n\n"
    if mid_memory:
        investment_info += "The mid-term information:\n"
        investment_info += "\n".join(
            [f"{i[0]}. {i[1].strip()}" for i in zip(mid_memory_id, mid_memory)]
        )
        investment_info += "\n\n"
    if long_memory:
        investment_info += "The long-term information:\n"
        investment_info += "\n".join(
            [f"{i[0]}. {i[1].strip()}" for i in zip(long_memory_id, long_memory)]
        )
        investment_info += "\n\n"
    if reflection_memory:
        investment_info += "The reflection-term information:\n"
        investment_info += "\n".join(
            [f"{i[0]}. {i[1].strip()}" for i in zip(reflection_memory_id, reflection_memory)]
        )
        investment_info += "\n\n"
    if momentum is not None:
        investment_info += test_momentum_explanation
        investment_info = _add_momentum_info(momentum, investment_info)
        investment_info += "\n\n"
    if technical_indicators:
        investment_info += f"{technical_indicators}\n\n"

    return response_model, investment_info


def trading_reflection(
    cur_date: date,
    endpoint_func: Callable[[str], str],
    symbol: str,
    run_mode: RunMode,
    logger: logging.Logger,
    target_horizon_days: int = 20,
    momentum: Union[int, None] = None,
    log_prompt: bool = False,
    technical_indicators: Union[str, None] = None,
    future_record: Union[float, None] = None,
    short_memory: Union[List[str], None] = None,
    short_memory_id: Union[List[int], None] = None,
    mid_memory: Union[List[str], None] = None,
    mid_memory_id: Union[List[int], None] = None,
    long_memory: Union[List[str], None] = None,
    long_memory_id: Union[List[int], None] = None,
    reflection_memory: Union[List[str], None] = None,
    reflection_memory_id: Union[List[int], None] = None,
    market_context: Union[Dict[str, Any], None] = None,
) -> Dict[str, Any]:
    horizon_config = get_horizon_config(target_horizon_days)
    prompt_params = {
        "target_horizon_days": target_horizon_days,
        "horizon_task_phrase": horizon_config["horizon_task_phrase"],
        "horizon_guidance_block": horizon_config["horizon_guidance_block"],
        "conflict_resolution_rule": horizon_config["conflict_resolution_rule"],
    }
    market_context_summary = _format_market_context_info(market_context)
    # format memories
    (
        short_memory,
        short_memory_id,
        mid_memory,
        mid_memory_id,
        long_memory,
        long_memory_id,
        reflection_memory,
        reflection_memory_id,
    ) = _format_memories(
        short_memory=short_memory,
        short_memory_id=short_memory_id,
        mid_memory=mid_memory,
        mid_memory_id=mid_memory_id,
        long_memory=long_memory,
        long_memory_id=long_memory_id,
        reflection_memory=reflection_memory,
        reflection_memory_id=reflection_memory_id,
    )

    if run_mode == RunMode.Train:
        response_model, investment_info = _train_response_model_invest_info(
            cur_date=cur_date,
            symbol=symbol,
            future_record=future_record,  # type: ignore
            target_horizon_days=target_horizon_days,
            short_memory=short_memory,
            short_memory_id=short_memory_id,
            mid_memory=mid_memory,
            mid_memory_id=mid_memory_id,
            long_memory=long_memory,
            long_memory_id=long_memory_id,
            reflection_memory=reflection_memory,
            reflection_memory_id=reflection_memory_id,
            market_context_summary=market_context_summary,
        )
        cur_prompt = train_prompt
    else:
        response_model, investment_info = _test_response_model_invest_info(
            cur_date=cur_date,
            symbol=symbol,
            target_horizon_days=target_horizon_days,
            short_memory=short_memory,
            short_memory_id=short_memory_id,
            mid_memory=mid_memory,
            mid_memory_id=mid_memory_id,
            long_memory=long_memory,
            long_memory_id=long_memory_id,
            reflection_memory=reflection_memory,
            reflection_memory_id=reflection_memory_id,
            market_context_summary=market_context_summary,
            momentum=momentum,
            technical_indicators=technical_indicators,
        )
        cur_prompt = test_prompt

    # prompt + validated output
    if log_prompt:
        prompt_log_path = os.path.join(
            "data", "logs", f"{symbol}_prompt.log"
        )
        os.makedirs(os.path.dirname(prompt_log_path), exist_ok=True)
        rendered_prompt = _render_prompt_for_log(
            prompt_template=cur_prompt,
            investment_info=investment_info,
            response_model=response_model,
            prompt_params=prompt_params,
        )
        with open(prompt_log_path, "a", encoding="utf-8") as pf:
            pf.write(f"=== {run_mode.name} {cur_date} ===\n")
            pf.write(rendered_prompt)
            pf.write("\n=== END PROMPT ===\n\n")
    guard_ctor = getattr(gd.Guard, "from_pydantic", None)
    using_new_guardrails = guard_ctor is None
    if using_new_guardrails:
        guard_ctor = getattr(gd.Guard, "for_pydantic")
        guard = guard_ctor(
            output_class=response_model,
            messages=[{"role": "user", "content": cur_prompt}],
        )
    else:
        guard = guard_ctor(output_class=response_model, prompt=cur_prompt, num_reasks=1)

    try:
        # , validated_output
        validated_outcomes = guard(
            endpoint_func,
            prompt_params={"investment_info": investment_info, **prompt_params},
            num_reasks=1,
        )
        logger.info("Guardrails Raw LLM Outputs")
        for i, o in enumerate(guard.history[0].raw_outputs):
            logger.info(f"Reask {i}")
            logger.info(o)
            logger.info("\n\n")
        # print(guard.history.last.tree)
        if (validated_outcomes.validated_output is None) or (
            not isinstance(validated_outcomes.validated_output, dict)
        ):
            logger.info(f"reflection failed for {symbol}")
            error_message = (
                validated_outcomes.__dict__["reask"]
                .__dict__["fail_results"][0]
                .__dict__["error_message"]
            )
            return {
                "summary_reason": error_message,
                "bullishness": 0.0,
                "confidence": 0.0,
                "risk": 1.0,
                "signal_score": 0.0,
                "short_memory_index": None,
                "middle_memory_index": None,
                "long_memory_index": None,
                "reflection_memory_index": None,
            }
        validated_output = _delete_placeholder_info(validated_outcomes.validated_output)
        validated_output["signal_score"] = compute_signal_score(validated_output)
        return validated_output

    except Exception as e:
        if isinstance(e.__context__, LongerThanContextError):
            raise LongerThanContextError from e
        logger.info("Wrong again!!!!!")
        logger.error(e)
        return {
            "summary_reason": "",
            "bullishness": 0.0,
            "confidence": 0.0,
            "risk": 1.0,
            "signal_score": 0.0,
        }
