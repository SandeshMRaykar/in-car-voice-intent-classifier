"""First-pass labelling of each sentence as direct or indirect.

A sentence is called "direct" if it looks like an order (starts with a verb like
turn/open/close, optionally after "please" or "could you"), otherwise "indirect".
no_action rows get "n/a". Sentences that are hard to judge (wishes, questions,
"let's ...") get needs_check = "check" so they can be reviewed by hand.

This is only a pre-label. The committed data/intent_dataset_500_directness.csv was
corrected by hand afterwards (see flip_directness.py), so by default this script
refuses to overwrite it.

Run from the repo root:
    python -m src.data_prep.label_directness --out data/directness_prelabels.csv
"""
import argparse
import re
from pathlib import Path

import pandas as pd

from src.common import DATASET, DIRECTNESS_DATASET

COMMAND_VERBS = (r"(turn|raise|lower|increase|decrease|reduce|set|make|open|close|shut|roll|crack|defrost|"
                 r"defog|activate|disable|switch|cut|find|show|locate|search|look up|navigate|take us|guide|"
                 r"route|start|begin|reroute|recalculate|avoid|change|play|pause|resume|stop|put|boost|bring|"
                 r"drop|slow|warm|crank|move|update|use|hold|adjust|choose|let's (put|turn|make|have))")
POLITE_START = r"^(please |could you |can you |can we |let's |would you |i'd like you to )*"

STARTS_WITH_COMMAND = re.compile(POLITE_START + COMMAND_VERBS + r"\b", re.I)
POLITE_THEN_COMMAND = re.compile(r"\b(could you|can you|can we|please|let's (turn|put|make))\b.*\b"
                                 + COMMAND_VERBS + r"\b", re.I)
WISH = re.compile(r"^(i (want|need|would like|would prefer|wish|'d like|'d rather|would rather)|we (should|need)|i need)",
                  re.I)


def label_row(row):
    if row.intent == "no_action":
        return "n/a", ""
    text = row.text.strip()
    if STARTS_WITH_COMMAND.search(text) or POLITE_THEN_COMMAND.search(text):
        directness = "direct"
    else:
        directness = "indirect"
    needs_check = "check" if WISH.search(text) or text.lower().startswith("let's") or "?" in text else ""
    return directness, needs_check


def main():
    parser = argparse.ArgumentParser(description="Pre-label direct/indirect")
    parser.add_argument("--data", default=DATASET)
    parser.add_argument("--out", default=DIRECTNESS_DATASET)
    parser.add_argument("--force", action="store_true", help="overwrite the output file if it exists")
    args = parser.parse_args()

    out_path = Path(args.out)
    if out_path.exists() and not args.force:
        raise SystemExit(f"{out_path} already exists (it has hand corrections). "
                         "Use --out for another file or --force to overwrite.")

    df = pd.read_csv(args.data)
    labels = df.apply(label_row, axis=1, result_type="expand")
    df["directness"], df["needs_check"] = labels[0], labels[1]
    df.to_csv(out_path, index=False)

    print(df.directness.value_counts())
    print(df.needs_check.value_counts())
    print(pd.crosstab(df.domain, df.directness))


if __name__ == "__main__":
    main()
