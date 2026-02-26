import os
import typer
from typing import List
from llm_trading import sim_func
from update_market_data import load_portfolio_symbols

app = typer.Typer(name="run_portfolio")

@app.command()
def main(
    prefix: str = typer.Option(
        "",
        "--prefix",
        help="Optional filename prefix for generated outputs (dash naming is used).",
    ),
    portfolio_path: str = typer.Option(
        os.path.join("data", "input_data", "{prefix}portfolio-trades.csv"),
        "--portfolio-path",
        help="Portfolio trades CSV path. If the path contains '{prefix}', it will be replaced with '<prefix>-' when --prefix is set.",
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
        help="Base config path, optional",
    ),
    run_mode: str = typer.Option(
        "test",
        "--run-model",
        help="Run mode: train or test",
    ),
    llm_profile: str = typer.Option(
        "ds",
        "--llm",
        help="LLM profile: gpt, ds, gemini, tgi, etc.",
    ),
    log_prompt: bool = typer.Option(
        False,
        "--log-prompt",
        help="Whether to log prompts to a file for later analysis (default: False)",
    ),
):

    prefix_value = (prefix or "").strip()
    file_prefix = f"{prefix_value}-" if prefix_value else ""
    portfolio_path = portfolio_path.format(prefix=file_prefix)

    holdings = load_portfolio_symbols(portfolio_path)
    if not holdings:
        raise typer.BadParameter("No tickers found in portfolio file.")

    for holding in holdings:
        ticker = holding.get("ticker")
        if not ticker:
            continue
        sim_func(
            prefix=prefix_value,
            ticker=ticker,
            start_time=start_time,
            end_time=end_time,
            config_path=config_path,
            run_mode=run_mode,
            llm_profile=llm_profile,
            log_prompt=log_prompt,
        )

if __name__ == "__main__":
    app()
