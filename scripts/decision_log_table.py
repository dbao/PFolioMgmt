import re
import pickle
from pathlib import Path
from typing import Dict, List, Optional

import typer


app = typer.Typer(name="decision_log_table")

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_LOG_DIR = ROOT / "data" / "logs"
DEFAULT_INPUT_DIR = ROOT / "data" / "input_data"
SEPARATOR = "-" * 100


def _parse_decision_log(path: Path) -> Dict[str, str]:
    if not path.exists():
        return {}
    text = path.read_text(encoding="utf-8", errors="ignore")
    chunks = [chunk.strip() for chunk in text.split(SEPARATOR) if chunk.strip()]
    out: Dict[str, str] = {}
    for chunk in chunks:
        date_match = re.search(r"^Date:\s+(\d{4}-\d{2}-\d{2})$", chunk, re.MULTILINE)
        decision_match = re.search(r"^Decision:\s+([A-Za-z]+)$", chunk, re.MULTILINE)
        if not date_match or not decision_match:
            continue
        out[date_match.group(1)] = decision_match.group(1).lower()
    return out


def _render_table(rows: List[Dict[str, str]]) -> str:
    headers = ["date", "close", "diff_prev", "1d", "5d", "20d"]
    widths = {header: len(header) for header in headers}
    for row in rows:
        for header in headers:
            widths[header] = max(widths[header], len(str(row.get(header, ""))))

    def fmt_row(row: Dict[str, str]) -> str:
        return " | ".join(str(row.get(header, "")).ljust(widths[header]) for header in headers)

    header_line = " | ".join(header.ljust(widths[header]) for header in headers)
    separator_line = "-+-".join("-" * widths[header] for header in headers)
    body = "\n".join(fmt_row(row) for row in rows)
    return f"{header_line}\n{separator_line}\n{body}" if body else f"{header_line}\n{separator_line}"


@app.command()
def main(
    symbol: str = typer.Option(..., "--symbol", "-s", help="Ticker symbol, e.g. PLTR"),
    log_dir: Path = typer.Option(DEFAULT_LOG_DIR, "--log-dir", help="Directory containing horizon decision logs."),
    input_dir: Path = typer.Option(DEFAULT_INPUT_DIR, "--input-dir", help="Directory containing market-data pickles."),
    output_csv: Optional[Path] = typer.Option(
        None,
        "--output-csv",
        help="Optional CSV path for the merged table.",
    ),
) -> None:
    ticker = symbol.strip().upper()
    decisions = {
        "1d": _parse_decision_log(log_dir / f"{ticker}_h1_decision.log"),
        "5d": _parse_decision_log(log_dir / f"{ticker}_h5_decision.log"),
        "20d": _parse_decision_log(log_dir / f"{ticker}_h20_decision.log"),
    }
    price_path = input_dir / f"equity-data-{''.join(c.lower() if c.isalnum() else '_' for c in ticker).strip('_')}.pkl"
    close_map: Dict[str, float] = {}
    diff_map: Dict[str, float] = {}
    if price_path.exists():
        with price_path.open("rb") as f:
            env = pickle.load(f)
        sorted_dates = sorted(env.keys())
        prev_close: Optional[float] = None
        for cur_date in sorted_dates:
            row = env.get(cur_date, {})
            close_dict = row.get("close", {}) if isinstance(row, dict) else {}
            cur_close = close_dict.get(ticker)
            if cur_close is None:
                continue
            date_key = cur_date.isoformat()
            close_map[date_key] = float(cur_close)
            if prev_close is not None:
                diff_map[date_key] = float(cur_close) - prev_close
            prev_close = float(cur_close)

    all_dates = sorted({d for horizon_map in decisions.values() for d in horizon_map})
    rows = [
        {
            "date": cur_date,
            "close": f"{close_map[cur_date]:.2f}" if cur_date in close_map else "",
            "diff_prev": f"{diff_map[cur_date]:+.2f}" if cur_date in diff_map else "",
            "1d": decisions["1d"].get(cur_date, ""),
            "5d": decisions["5d"].get(cur_date, ""),
            "20d": decisions["20d"].get(cur_date, ""),
        }
        for cur_date in all_dates
    ]

    typer.echo(_render_table(rows))

    if output_csv is not None:
        output_csv.parent.mkdir(parents=True, exist_ok=True)
        with output_csv.open("w", encoding="utf-8") as f:
            f.write("date,close,diff_prev,1d,5d,20d\n")
            for row in rows:
                f.write(
                    f"{row['date']},{row['close']},{row['diff_prev']},{row['1d']},{row['5d']},{row['20d']}\n"
                )
        typer.echo(f"\nWrote CSV: {output_csv}")


if __name__ == "__main__":
    app()
