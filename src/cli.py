"""Score a compatible customer CSV locally without running an app or API."""
import argparse
from pathlib import Path
import pandas as pd

from .ingestion import MAX_BYTES, read_csv_bytes
from .monitoring import drift_report
from .scoring import score


def score_file(input_path, output_path, drift_path=None):
    """Validate first, then export the entire scored batch and optional drift report."""
    source = Path(input_path)
    output = Path(output_path)
    drift = Path(drift_path) if drift_path else None
    paths = [source.resolve(), output.resolve()]
    if drift is not None:
        paths.append(drift.resolve())
    if len(paths) != len(set(paths)):
        raise ValueError("Input, prediction output and drift output must be different files.")
    for target in [output, drift]:
        if target is not None and target.exists():
            raise ValueError(f"Refusing to overwrite {target}. Choose a new output path.")
    with source.open("rb") as stream:
        validated = read_csv_bytes(stream.read(MAX_BYTES + 1))
    predictions = score(validated)
    result = pd.concat([validated.reset_index(drop=True), predictions.reset_index(drop=True)], axis=1)
    result.insert(0, "record_number", range(1, len(result) + 1))
    monitoring = drift_report(validated) if drift is not None else None
    output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output, index=False, mode="x")
    if drift is not None:
        drift.parent.mkdir(parents=True, exist_ok=True)
        monitoring.to_csv(drift, index=False, mode="x")
    return len(result), int(result.retention_review.sum())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path, help="Compatible UTF-8 CSV")
    parser.add_argument("--output", required=True, type=Path, help="New file for scored rows")
    parser.add_argument("--drift", type=Path, help="Optional new file for feature-distribution diagnostics")
    args = parser.parse_args()
    try:
        rows, flagged = score_file(args.input, args.output, args.drift)
    except (OSError, ValueError) as exc:
        parser.exit(2, f"RetainIQ: {exc}\n")
    print(f"Scored {rows:,} records; {flagged:,} flagged for human review.")
    print(f"Predictions: {args.output}")
    if args.drift:
        print(f"Monitoring: {args.drift}")


if __name__ == "__main__":
    main()
