import os
import sys
import toml
import typer
import logging
import pickle
import warnings
import traceback
from pathlib import Path
from tqdm import tqdm
from dotenv import load_dotenv
from datetime import datetime
from typing import Dict, List, Optional, Any
import yfinance as yf

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# set up
load_dotenv()
app = typer.Typer(
    name="run_one_stock",
    no_args_is_help=True,
    help="run onestock trading simulation CLI (train/test and checkpoint resume).",
)
warnings.filterwarnings("ignore")


def _import_puppy_runtime():
    try:
        from puppy import MarketEnvironment, LLMAgent, RunMode
    except ModuleNotFoundError as exc:
        if exc.name == "faiss":
            raise typer.BadParameter(
                "Missing optional dependency 'faiss'. Install faiss to run llm_trading commands."
            ) from exc
        raise
    return MarketEnvironment, LLMAgent, RunMode


def _safe_symbol(symbol: str) -> str:
    return "".join([c.lower() if c.isalnum() else "_" for c in symbol]).strip("_")


def _normalise_prefix(prefix: str) -> str:
    prefix = (prefix or "").strip()
    return f"{prefix}-" if prefix else ""


def _normalise_ticker_symbol(ticker: Optional[str]) -> str:
    return (ticker or "").strip().upper()


def _prefixed_symbol_slug(prefix: str, ticker_fs: str) -> str:
    """Return a prefixed filesystem-safe symbol slug for output directories."""
    return f"{prefix}{ticker_fs.lower()}"


def _with_horizon_slug(symbol_slug: str, target_horizon_days: int) -> str:
    return f"{symbol_slug}-h{int(target_horizon_days)}"


def _agent_state_exists(root_path: str) -> bool:
    return os.path.exists(os.path.join(root_path, "agent_1", "state_dict.pkl"))

def _merge_dicts(base: dict, override: dict) -> dict:
    for key, value in override.items():
        if (
            key in base
            and isinstance(base[key], dict)
            and isinstance(value, dict)
        ):
            base[key] = _merge_dicts(base[key], value)
        else:
            base[key] = value
    return base


def _apply_llm_profile(config: dict, llm: str) -> dict:
    profiles = config.get("chat_profiles", {})
    llm_key = llm.lower()
    if llm_key not in profiles:
        available = ", ".join(sorted(profiles.keys()))
        raise ValueError(f"Unknown llm profile '{llm}'. Available: {available}")
    config["chat"] = profiles[llm_key]
    return config

def _build_character_string(ticker: str, info: Dict[str, Any]) -> Optional[str]:
    name = info.get("shortName") or info.get("longName")
    sector = info.get("sector")
    industry = info.get("industry")
    summary = info.get("longBusinessSummary")
    if not (name or sector or industry or summary):
        return None
    parts = [f"{ticker} {name}".strip() if name else ticker]
    if sector:
        parts.append(sector)
    if industry:
        parts.append(industry)
    if summary:
        clean_summary = " ".join(summary.split())
        parts.append(clean_summary[:300])
    return " | ".join(parts)

def _get_portfolio_character_strings(ticker: str) -> str:
    yf_ticker = ticker
    try:
        info = yf.Ticker(yf_ticker).info
    except Exception:
        info = {}
    return _build_character_string(yf_ticker, info)

@app.command("sim", help="Start Simulation", rich_help_panel="Simulation")
def sim_func(
    prefix: str = typer.Option(
        "",
        "--prefix",
        help="Optional filename prefix for generated simulation outputs (checkpoint/result dirs). Market-data pickle filenames are shared by ticker.",
    ),
    ticker: Optional[str] = typer.Option(
        None, "--ticker", "-t", help="Ticker symbol, e.g., TSLA"
    ),
    start_time: str = typer.Option(
        "2025-08-16",
        "--start-time",
        help="Start time YYYY-MM-DD",
    ),
    end_time: str = typer.Option(
        "2025-10-04",
        "--end-time",
        help="End time YYYY-MM-DD",
    ),
    config_path: str = typer.Option(
        os.path.join("data","config", "base.toml"),
        "--config-path",
        help="Base config path",
    ),
     run_mode: str = typer.Option(
        "test",
        "--run-model",
        help="Run mode: train or test",
    ),
    llm_profile: str = typer.Option(
        "gpt",
        "--llm",
        help="LLM profile: gpt, ds, gemini, tgi, etc.",
    ),
    log_prompt: bool = typer.Option(
        False,
        "--log-prompt",
        help="Whether to log prompts to a file for later analysis (default: False)",
    ),
    target_horizon_days: int = typer.Option(
        20,
        "--target-horizon-days",
        help="Target horizon in trading days. Supported values: 1, 5, 20.",
    ),
    fresh_start: bool = typer.Option(
        False,
        "--fresh-start",
        help="Force a fresh run for this ticker/horizon instead of reusing existing state.",
    ),
) -> None:
    MarketEnvironment, LLMAgent, RunMode = _import_puppy_runtime()
    if target_horizon_days not in {1, 5, 20}:
        raise typer.BadParameter("--target-horizon-days must be one of: 1, 5, 20")
    ticker_fs = (ticker or "").strip()
    ticker_symbol = _normalise_ticker_symbol(ticker)
    if not ticker_symbol:
        raise typer.BadParameter("Missing option '--ticker' / '-t'.")
    log_base = os.path.join("data", "logs")
    checkpoint_base = (
        os.path.join("data", "model", "train", "checkpoint") if run_mode == "train" else os.path.join("data", "model", "test", "checkpoint")
    )
    result_base = (
        os.path.join("data", "model", "train") if run_mode == "train" else os.path.join("data", "model", "test")
    )
    symbol_config_path = os.path.join(
        "data", "config", f"{ticker_fs.lower()}_{llm_profile}_config.toml"
    )
    if not os.path.exists(symbol_config_path):
        legacy_symbol_config_path = os.path.join(
            "data", "config", f"{ticker_fs.lower()}-{llm_profile}-config.toml"
        )
        symbol_config_path = legacy_symbol_config_path
    prefix = _normalise_prefix(prefix)
    symbol_slug = _with_horizon_slug(_prefixed_symbol_slug(prefix, ticker_fs), target_horizon_days)
    portfolio_id = prefix.rstrip("-") or "default"

    if not os.path.exists(symbol_config_path):
        symbol_config_path = None

    market_data_name = f"equity-data-{_safe_symbol(ticker_fs)}.pkl"
    market_data_path = os.path.join("data", "input_data", market_data_name)
    if not os.path.exists(market_data_path):
        # Backward-compatible fallback for older prefixed market-data cache files.
        legacy_prefixed_market_data_path = os.path.join(
            "data", "input_data", f"{prefix}{market_data_name}"
        )
        market_data_path = legacy_prefixed_market_data_path
    checkpoint_path = os.path.join(checkpoint_base, symbol_slug)
    result_path = os.path.join(result_base, symbol_slug)
    character_string = _get_portfolio_character_strings(ticker_symbol)
    typer.echo(f"=== Running {ticker_symbol} ({run_mode}) ===")
    typer.echo(f"horizon: {target_horizon_days}d")
    typer.echo(f"env_data: {market_data_path}")
    typer.echo(f"checkpoint: {checkpoint_path}")
    typer.echo(f"result: {result_path}")
    if symbol_config_path:
        typer.echo(f"symbol config: {symbol_config_path}")
    typer.echo(f"llm: {llm_profile}")
    typer.echo("")

    # load config
    config = toml.load(config_path)
    if symbol_config_path:
        config = _merge_dicts(config, toml.load(symbol_config_path))
    config = _apply_llm_profile(config, llm_profile)
    if character_string:
        config.setdefault("general", {})
        config["general"]["character_string"] = character_string
    if ticker_symbol:
        config.setdefault("general", {})
        config["general"]["trading_symbol"] = ticker_symbol
    config.setdefault("general", {})
    config["general"]["portfolio_id"] = portfolio_id
    config["general"]["target_horizon_days"] = target_horizon_days
    # set up logging
    logger = logging.getLogger(__name__)
    logger.setLevel(logging.INFO)
    logger.propagate = False
    logging_formatter = logging.Formatter(
        "%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    file_handler = logging.FileHandler(
        os.path.join(
            log_base,
            f'{config["general"]["trading_symbol"]}_h{target_horizon_days}_run.log',
        ),
        mode="a",
    )
    file_handler.setFormatter(logging_formatter)
    logger.addHandler(file_handler)
    # verify run mode
    if run_mode in {"train", "test"}:
        run_mode_var = RunMode.Train if run_mode == "train" else RunMode.Test
    else:
        raise ValueError("Run mode must be train or test")
    
    # create environment
    with open(market_data_path, "rb") as f:
        env_data_pkl = pickle.load(f)

    environment = MarketEnvironment(
        symbol=config["general"]["trading_symbol"],
        env_data_pkl=env_data_pkl,
        start_date=datetime.strptime(start_time, "%Y-%m-%d").date(),
        end_date=datetime.strptime(end_time, "%Y-%m-%d").date(),
        target_horizon_days=target_horizon_days,
    )

    shared_train_symbol_slug = _with_horizon_slug(_safe_symbol(ticker_fs), target_horizon_days)
    shared_trained_agent_path = os.path.join(
        "data", "model", "train", shared_train_symbol_slug
    )
    prefixed_trained_agent_path = os.path.join("data", "model", "train", symbol_slug)
    if run_mode_var == RunMode.Train:
        the_agent = LLMAgent.from_config(config)
    else:
        # Test runs are additive by default: prefer existing test state first.
        test_resume_root = None
        if not fresh_start:
            if _agent_state_exists(checkpoint_path):
                test_resume_root = checkpoint_path
            elif _agent_state_exists(result_path):
                test_resume_root = result_path

        if test_resume_root is not None:
            typer.echo(f"test state source: {test_resume_root}")
            the_agent = LLMAgent.load_checkpoint(  # type: ignore
                path=os.path.join(test_resume_root, "agent_1")
            )
        else:
            # First test run for this prefix/ticker/horizon: bootstrap from train.
            train_agent_root = prefixed_trained_agent_path
            if not _agent_state_exists(train_agent_root):
                train_agent_root = shared_trained_agent_path
            if fresh_start:
                typer.echo("test state source: fresh start requested")
            typer.echo(f"test bootstrap source: {train_agent_root}")
            the_agent = LLMAgent.load_checkpoint(  # type: ignore
                path=os.path.join(train_agent_root, "agent_1")
            )
            the_agent.reset_runtime_state()

    the_agent.log_prompt = log_prompt
    # start simulation
    pbar = tqdm(total=environment.simulation_length)
    try:
        while True:
            logger.info(f"Step {the_agent.counter}")
            the_agent.counter += 1
            market_info = environment.step()
            logger.info(f"Date {market_info[0]}")
            logger.info(f"Record {market_info[-2]}")
            if market_info[-1]:  # if done break
                break
            the_agent.step(market_info=market_info, run_mode=run_mode_var)  # type: ignore
            pbar.update(1)
            # save checkpoint every time, openai api is not stable
            the_agent.save_checkpoint(path=checkpoint_path, force=True)
            environment.save_checkpoint(path=checkpoint_path, force=True)
        # save result after finish
        the_agent.save_checkpoint(path=result_path, force=True)
        environment.save_checkpoint(path=result_path, force=True)
    except Exception:
        logger.exception("Simulation failed")
        logger.error(traceback.format_exc())
        raise
    finally:
        pbar.close()


@app.command(
    "sim-checkpoint",
    help="Start Simulation from checkpoint",
    rich_help_panel="Simulation",
)
def sim_checkpoint(
    prefix: str = typer.Option(
        "",
        "--prefix",
        help="Optional filename prefix for generated simulation outputs (checkpoint/result dirs). Market-data pickle filenames are shared by ticker.",
    ),
    ticker: Optional[str] = typer.Option(
        None, "--ticker", "-t", help="Ticker symbol, e.g., TSLA"
    ),
    config_path: str = typer.Option(
        os.path.join("data","config", "base.toml"),
        "--config-path",
        help="Base config path",
    ),
    run_mode: str = typer.Option(
        "test",
        "--run-model",
        help="Run mode: train or test",
    ),
    llm_profile: str = typer.Option(
        "gpt",
        "--llm",
        help="LLM profile: gpt, ds, gemini, tgi, etc.",
    ),
    log_prompt: bool = typer.Option(
        False,
        "--log-prompt",
        help="Whether to log prompts to a file for later analysis (default: False)",
    ),
    target_horizon_days: int = typer.Option(
        20,
        "--target-horizon-days",
        help="Target horizon in trading days. Supported values: 1, 5, 20.",
    ),
) -> None:
    MarketEnvironment, LLMAgent, RunMode = _import_puppy_runtime()
    if target_horizon_days not in {1, 5, 20}:
        raise typer.BadParameter("--target-horizon-days must be one of: 1, 5, 20")
    ticker_fs = (ticker or "").strip()
    ticker_symbol = _normalise_ticker_symbol(ticker)
    if not ticker_symbol:
        raise typer.BadParameter("Missing option '--ticker' / '-t'.")
    log_base = os.path.join("data", "logs")
    checkpoint_base = (
        os.path.join("data", "model", "train", "checkpoint") if run_mode == "train" else os.path.join("data", "model", "test", "checkpoint")
    )
    result_base = (
        os.path.join("data", "model", "train") if run_mode == "train" else os.path.join("data", "model", "test")
    )
    symbol_config_path = os.path.join(
        "data", "config", f"{ticker_fs.lower()}_{llm_profile}_config.toml"
    )
    if not os.path.exists(symbol_config_path):
        legacy_symbol_config_path = os.path.join(
            "data", "config", f"{ticker_fs.lower()}-{llm_profile}-config.toml"
        )
        symbol_config_path = legacy_symbol_config_path
    prefix = _normalise_prefix(prefix)
    symbol_slug = _with_horizon_slug(_prefixed_symbol_slug(prefix, ticker_fs), target_horizon_days)
    portfolio_id = prefix.rstrip("-") or "default"

    if not os.path.exists(symbol_config_path):
        symbol_config_path = None

    market_data_name = f"equity-data-{_safe_symbol(ticker_fs)}.pkl"
    market_data_path = os.path.join("data", "input_data", market_data_name)
    if not os.path.exists(market_data_path):
        # Backward-compatible fallback for older prefixed market-data cache files.
        legacy_prefixed_market_data_path = os.path.join(
            "data", "input_data", f"{prefix}{market_data_name}"
        )
        market_data_path = legacy_prefixed_market_data_path
    checkpoint_path = os.path.join(checkpoint_base, symbol_slug)
    result_path = os.path.join(result_base, symbol_slug)
    character_string = _get_portfolio_character_strings(ticker_symbol)
    typer.echo(f"=== Recover Running {ticker_symbol} ({run_mode}) ===")
    typer.echo(f"horizon: {target_horizon_days}d")
    typer.echo(f"env_data: {market_data_path}")
    typer.echo(f"checkpoint: {checkpoint_path}")
    typer.echo(f"result: {result_path}")
    if symbol_config_path:
        typer.echo(f"symbol config: {symbol_config_path}")
    typer.echo(f"llm: {llm_profile}")
    typer.echo("")


    # load config
    config = toml.load(config_path)
    if symbol_config_path:
        config = _merge_dicts(config, toml.load(symbol_config_path))
    config = _apply_llm_profile(config, llm_profile)
    if character_string:
        config.setdefault("general", {})
        config["general"]["character_string"] = character_string
    if ticker_symbol:
        config.setdefault("general", {})
        config["general"]["trading_symbol"] = ticker_symbol
    config.setdefault("general", {})
    config["general"]["portfolio_id"] = portfolio_id
    config["general"]["target_horizon_days"] = target_horizon_days

    # set up logging
    logger = logging.getLogger(__name__)
    logger.setLevel(logging.INFO)
    logger.propagate = False
    logging_formatter = logging.Formatter(
        "%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    file_handler = logging.FileHandler(
        os.path.join(
            log_base,
            f'{config["general"]["trading_symbol"]}_h{target_horizon_days}_run.log',
        ),
        mode="a",
    )
    file_handler.setFormatter(logging_formatter)
    logger.addHandler(file_handler)
    # verify run mode
    if run_mode in {"train", "test"}:
        run_mode_var = RunMode.Train if run_mode == "train" else RunMode.Test
    else:
        raise ValueError("Run mode must be train or test")
    # load env & agent from checkpoint
    environment = MarketEnvironment.load_checkpoint(
        path=os.path.join(checkpoint_path, "env")
    )
    the_agent = LLMAgent.load_checkpoint(path=os.path.join(checkpoint_path, "agent_1"))
    the_agent.log_prompt = log_prompt
    pbar = tqdm(total=environment.simulation_length)
    try:
        # run simulation
        while True:
            logger.info(f"Step {the_agent.counter}")
            the_agent.counter += 1
            market_info = environment.step()
            if market_info[-1]:
                break
            the_agent.step(market_info=market_info, run_mode=run_mode_var)  # type: ignore
            pbar.update(1)
            # save checkpoint every time, openai api is not stable
            the_agent.save_checkpoint(path=checkpoint_path, force=True)
            environment.save_checkpoint(path=checkpoint_path, force=True)
        # save result after finish
        the_agent.save_checkpoint(path=result_path, force=True)
        environment.save_checkpoint(path=result_path, force=True)
    except Exception:
        logger.exception("Simulation from checkpoint failed")
        logger.error(traceback.format_exc())
        raise
    finally:
        pbar.close()


if __name__ == "__main__":
    app()
