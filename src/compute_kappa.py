"""Cohen's kappa between our labels and the second annotator's labels.

The annotator only saw the text (annotation_sheet_filled.csv). The labels we
compare against are in annotation_key.csv.

Run from the repo root:
    python -m src.compute_kappa
"""
import argparse
from pathlib import Path

import pandas as pd
from sklearn.metrics import cohen_kappa_score

from src.common import DATA_DIR, RESULTS_DIR

ANNOTATION_DIR = DATA_DIR / "annotation"


def main():
    parser = argparse.ArgumentParser(description="Inter-annotator agreement")
    parser.add_argument("--sheet", default=ANNOTATION_DIR / "annotation_sheet_filled.csv")
    parser.add_argument("--key", default=ANNOTATION_DIR / "annotation_key.csv")
    parser.add_argument("--outdir", default=RESULTS_DIR)
    args = parser.parse_args()

    sheet = pd.read_csv(args.sheet, keep_default_na=False)
    data = sheet.merge(pd.read_csv(args.key), on="id")

    # ignore rows the annotator left empty
    data["annotator_intent"] = data.annotator_intent.str.strip().str.lower()
    data = data[data.annotator_intent != ""]

    kappa = cohen_kappa_score(data.intent, data.annotator_intent)
    agreement = (data.intent == data.annotator_intent).mean()
    print(f"labeled rows: {len(data)}   raw agreement: {agreement:.3f}   Cohen's kappa: {kappa:.3f}")
    print("(rule of thumb: 0.61-0.80 substantial, 0.81+ almost perfect)")

    disagreements = data[data.intent != data.annotator_intent][["id", "intent", "annotator_intent", "text"]]
    print(f"\n{len(disagreements)} disagreements:")
    print(disagreements.to_string(index=False))

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    disagreements.to_csv(outdir / "kappa_disagreements.csv", index=False)


if __name__ == "__main__":
    main()
