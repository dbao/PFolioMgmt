import pickle
from pprint import pprint
import typer
import pathlib
import sys
from typing import Optional, Annotated, Any, Dict

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

app = typer.Typer()


def _extract_market_data_dict(obj):
    """Return market-data dict from either raw dict pickle or env object."""
    if isinstance(obj, dict):
        return obj
    # MarketEnvironment checkpoint object
    if hasattr(obj, "env_data") and isinstance(obj.env_data, dict):
        return obj.env_data
    raise TypeError(
        "Unsupported pickle payload for type=1. Expected dict or object with 'env_data'."
    )


def _format_day_summary(day: Dict[str, Any]) -> Dict[str, Any]:
    """Return a compact, human-friendly market-data summary for one date."""
    out: Dict[str, Any] = {}
    for field in ["open", "high", "low", "close", "volume", "price"]:
        bucket = day.get(field, {})
        if bucket:
            out[field] = bucket

    filing_k = day.get("filing_k", {})
    filing_q = day.get("filing_q", {})
    news = day.get("news", {})
    if filing_k:
        out["filing_k"] = {k: f"<{len(str(v))} chars>" for k, v in filing_k.items()}
    if filing_q:
        out["filing_q"] = {k: f"<{len(str(v))} chars>" for k, v in filing_q.items()}
    if news:
        out["news"] = {
            k: [str(item)[:100] for item in v[:3]] if isinstance(v, list) else v
            for k, v in news.items()
        }

    market_context = day.get("market_context", {})
    if market_context:
        out["market_context"] = market_context

    yahoo_meta = day.get("yahoo_meta", {})
    if yahoo_meta:
        out["yahoo_meta"] = yahoo_meta

    return out


def _print_market_context(days: Dict[Any, Dict[str, Any]]) -> None:
    print("===== Market Context =====")
    for k, day in days.items():
        ctx = day.get("market_context", {})
        if not ctx:
            continue
        print(f"{k}")
        pprint(ctx, indent=1)


def _print_yahoo_meta(days: Dict[Any, Dict[str, Any]]) -> None:
    print("===== Yahoo Metadata =====")
    seen = False
    for k, day in days.items():
        meta = day.get("yahoo_meta", {})
        if not meta:
            continue
        seen = True
        print(f"{k}")
        pprint(meta, indent=1)
    if not seen:
        print("No yahoo_meta found.")

@app.command()
def main(
    pickle_file: Annotated[
        Optional[str],
        typer.Option(..., "--pickle", "-p", help="pickle file name with path: equity_data_tsla.pkl")
    ] = None,
    list_filings: Annotated[
        bool,
        typer.Option(
            "--list-filings",
            "-l",
            help="List dates that contain filing_q or filing_k entries",
            is_flag=True,
        ),
    ] = False,
    filing_preview_chars: Annotated[
        int,
        typer.Option(
            "--filing-preview-chars",
            help="Preview this many characters from each filing",
        ),
    ] = 100,
    show_market_context: Annotated[
        bool,
        typer.Option(
            "--show-market-context",
            help="Show benchmark/VIX market context for the selected entries.",
            is_flag=True,
        ),
    ] = False,
    show_yahoo_meta: Annotated[
        bool,
        typer.Option(
            "--show-yahoo-meta",
            help="Show Yahoo metadata snapshots for the selected entries.",
            is_flag=True,
        ),
    ] = False,
    type: Annotated[
        int,
        typer.Option(..., "--type", "-t", help="Pickle file type: 1 for market data, 2 for agent output"),
    ] = 1,
    count: Annotated[
        Optional[int],
        typer.Option(..., "--count", "-c", help="number of entries to display")
    ] = 10
):
    if not pickle_file:
        print("Please provide a pickle file using --pickle option.")
        return

    if type == 1: # input data
        with open(pickle_file, "rb") as f:
            raw = pickle.load(f)
            data = _extract_market_data_dict(raw)
        print("===== Pickle Market Data Review=====")
        print(f"Loaded data from {pickle_file}")
        keys = sorted(data.keys())
        print(f"Date range: {keys[0]} to {keys[-1]}")
        print(f"Data Entries: {len(keys)}")

        items = dict(list(data.items())[-count:])
        items_fmt = {}
        for k, v in items.items():
            k_fmt = k.isoformat() if hasattr(k, "isoformat") else k
            items_fmt[k_fmt] = _format_day_summary(v)
        pprint(items_fmt, indent=1)

        if show_market_context:
            _print_market_context(items_fmt)

        if show_yahoo_meta:
            _print_yahoo_meta(items_fmt)

        if list_filings:
            filing_dates = []
            for k in keys[-count:]:
                day = data[k]
                filing_q = day.get("filing_q", {})
                filing_k = day.get("filing_k", {})
                if filing_q or filing_k:
                    filing_dates.append((k, filing_q, filing_k))
            print("===== Filing Dates =====")
            for k, filing_q, filing_k in filing_dates:
                print(
                    f"{k} filing_q={bool(filing_q)} filing_k={bool(filing_k)}"
                )
                if filing_q:
                    for sym, text in filing_q.items():
                        preview = text[:filing_preview_chars].strip()
                        print(f"  10-Q {sym}: {preview}")
                if filing_k:
                    for sym, text in filing_k.items():
                        preview = text[:filing_preview_chars].strip()
                        print(f"  10-K {sym}: {preview}")
            print(f"Total filing dates: {len(filing_dates)}")

        print("===== End of Input Data =====")

    if type == 2: # agent output
        with open(pickle_file, "rb") as f:
            agent = pickle.load(f)
        print("===== Agent Output=====")
        print(f"Loaded agent from {pickle_file}")
        if not isinstance(agent, dict):
            # items = dict(list(agent.items())[-count:])
            # items_fmt = {
            #     (k.isoformat() if hasattr(k, "isoformat") else k): v
            #     for k, v in items.items()
            # }
            pprint(agent, indent=1)
        else:
            print(agent.keys())
            print("agent_name:", agent["agent_name"])
            print("character_string:", agent["character_string"])
            print("counter:", agent["counter"])
            print("trading_symbol:", agent["trading_symbol"])

            reflections = agent.get("reflection_result_series_dict", {})

            print(f"Found {len(reflections)} reflection entries")
            for dt, entry in sorted(reflections.items())[-count:]:
                print(f"\nDate: {dt}")
                pprint(entry)
        print("===== End of Agent Output=====")

if __name__ == "__main__":
    app()
