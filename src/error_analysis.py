"""Group every test error of each system into a type and split them by direct/indirect.

Error types:
  opposite_direction - up vs. down, open vs. close, on vs. off
  missed_command     - a real command was predicted as no_action
  false_alarm        - no_action was predicted as a command
  other_confusion    - any other wrong intent

Run from the repo root (after the models have been run):
    python -m src.error_analysis
"""
import argparse
import glob
from pathlib import Path

import pandas as pd

from src.common import DIRECTNESS_DATASET, RESULTS_DIR

OPPOSITE_PAIRS = [
    {"temp_up", "temp_down"}, {"fan_up", "fan_down"}, {"seat_heat_on", "seat_heat_off"},
    {"window_open", "window_close"}, {"volume_up", "volume_down"},
]
ERROR_TYPES = ["opposite_direction", "missed_command", "false_alarm", "other_confusion"]


def error_type(true, pred):
    if {true, pred} in OPPOSITE_PAIRS:
        return "opposite_direction"
    if pred == "no_action":
        return "missed_command"
    if true == "no_action":
        return "false_alarm"
    return "other_confusion"


def count_row(system, label, errors):
    """One row of the summary table."""
    return {
        "system": system, "error_type": label, "total": len(errors),
        "direct": (errors.directness == "direct").sum(),
        "indirect": (errors.directness == "indirect").sum(),
        "n/a": (errors.directness == "n/a").sum(),
    }


def main():
    parser = argparse.ArgumentParser(description="Error analysis")
    parser.add_argument("--directness", default=DIRECTNESS_DATASET)
    parser.add_argument("--preds", nargs="+", default=None)
    parser.add_argument("--outdir", default=RESULTS_DIR)
    args = parser.parse_args()

    pred_files = args.preds or sorted(glob.glob(str(RESULTS_DIR / "*_test_predictions.csv")))
    if not pred_files:
        raise SystemExit("No prediction files found. Run the models first (see README).")

    meta = pd.read_csv(args.directness, keep_default_na=False)[["id", "directness"]]

    summary, details = [], []
    for path in pred_files:
        system = Path(path).name.replace("_test_predictions.csv", "")
        preds = pd.read_csv(path).merge(meta, on="id")
        errors = preds[preds.intent != preds.pred].copy()
        errors["error_type"] = [error_type(t, p) for t, p in zip(errors.intent, errors.pred)]
        errors["system"] = system
        details.append(errors[["system", "id", "directness", "error_type", "intent", "pred", "text"]])

        for kind in ERROR_TYPES:
            summary.append(count_row(system, kind, errors[errors.error_type == kind]))
        summary.append(count_row(system, "ALL ERRORS", errors))

    details = pd.concat(details)
    print(pd.DataFrame(summary).to_string(index=False))

    print("\nMost common wrong pairs (true -> predicted):")
    pairs = details.groupby(["system", "intent", "pred"]).size().reset_index(name="count")
    pairs = pairs.sort_values(["system", "count"], ascending=[True, False])
    print(pairs.groupby("system").head(5).to_string(index=False))

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    details.to_csv(outdir / "error_analysis_details.csv", index=False)
    print(f"\nFull list saved to {outdir / 'error_analysis_details.csv'}")


if __name__ == "__main__":
    main()
