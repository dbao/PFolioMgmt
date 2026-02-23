import pickle
from pprint import pprint
import typer
from typing import Optional, Annotated

app = typer.Typer()

@app.command()
def main(
    input: Annotated[
        Optional[str],
        typer.Option(..., "--input", "-i", help="input pickle file name with path: equity_data_tsla.pkl")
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
    ] = 300,
    output: Annotated[
        Optional[str],
        typer.Option(..., "--output", "-o", help="output pickle file name with path")
    ] = None,
    count: Annotated[
        Optional[int],
        typer.Option(..., "--count", "-c", help="number of entries to display")
    ] = 10
):
    if input:
        with open(input, "rb") as f:
            data = pickle.load(f)
        print("===== Input Data =====")
        print(f"Loaded data from {input}")
        keys = sorted(data.keys())
        print(f"Date range: {keys[0]} to {keys[-1]}")
        for k in keys[-count:]:
            kk=data[k].keys()
            for j in kk:
                print(f"\nDate: {k} Key: {j}")
                pprint(data[k][j])

        if list_filings:
            filing_dates = []
            for k in keys:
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

    if output:
        with open(output, "rb") as f:
            agent = pickle.load(f)
        print("===== Agent Output=====")
        print(f"Loaded agent from {output}")
        print(agent.keys())
        print("agent_name:", agent["agent_name"])
        print("character_string:", agent["character_string"])
        print("counter:", agent["counter"])
        print("portfolio:", agent["portfolio"])
        print("trading_symbol:", agent["trading_symbol"])

        reflections = agent.get("reflection_result_series_dict", {})

        print(f"Found {len(reflections)} reflection entries")
        for dt, entry in sorted(reflections.items())[-count:]:
            print(f"\nDate: {dt}")
            pprint(entry)
        print("===== End of Agent Output=====")

if __name__ == "__main__":
    app()
