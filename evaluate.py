from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any

from ke_utils import load_json, score_rows, timestamp, write_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compute ES, PS and NS for result files.")
    parser.add_argument("inputs", nargs="+", help="Result JSON files from baseline.py, edit_rome.py or edit_memit.py.")
    parser.add_argument("--output", default=None, help="Summary JSON path.")
    parser.add_argument("--csv", default=None, help="Optional CSV path.")
    return parser.parse_args()


def rows_from_result(result: dict[str, Any]) -> list[dict[str, Any]]:
    rows = result.get("rows")
    if not isinstance(rows, list):
        raise ValueError("Input result does not contain a rows list.")
    return [row for row in rows if "error" not in row]


def main() -> None:
    args = parse_args()
    summaries = []
    for path in args.inputs:
        result = load_json(path)
        summary = score_rows(rows_from_result(result))
        summary["input"] = path
        summary["mode"] = result.get("mode")
        summary["model"] = result.get("model")
        summaries.append(summary)
        print(
            f"{Path(path).name}: ES={summary['efficacy']}%, "
            f"PS={summary['generalization']}%, NS={summary['locality']}% "
            f"(n={summary['count']})"
        )

    output = args.output or f"results/evaluation_{timestamp()}.json"
    write_json(output, {"summaries": summaries})
    print(f"Wrote evaluation summary to {output}")

    if args.csv:
        csv_path = Path(args.csv)
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        with csv_path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["input", "mode", "count", "efficacy", "generalization", "locality"])
            writer.writeheader()
            for summary in summaries:
                writer.writerow(
                    {
                        "input": summary["input"],
                        "mode": summary["mode"],
                        "count": summary["count"],
                        "efficacy": summary["efficacy"],
                        "generalization": summary["generalization"],
                        "locality": summary["locality"],
                    }
                )
        print(f"Wrote CSV summary to {args.csv}")


if __name__ == "__main__":
    main()
