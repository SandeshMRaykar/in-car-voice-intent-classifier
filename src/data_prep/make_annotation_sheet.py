"""Make a blind labelling sheet for the second annotator (about 100 sentences, all intents covered).

Writes three files:
  annotation_sheet.csv  - id, text and an empty annotator_intent column (give this to the annotator)
  annotation_key.csv    - our own labels, used later by compute_kappa.py (don't share it)
  label_guide.txt       - the list of allowed labels with short definitions

Run from the repo root:
    python -m src.data_prep.make_annotation_sheet --outdir data/annotation_new
"""
import argparse
from pathlib import Path

import pandas as pd

from src.common import DATA_DIR, DIRECTNESS_DATASET, INTENT_DEFINITIONS


def main():
    parser = argparse.ArgumentParser(description="Create annotation sheet")
    parser.add_argument("--data", default=DIRECTNESS_DATASET)
    parser.add_argument("--n", type=int, default=100, help="roughly how many sentences")
    parser.add_argument("--outdir", default=DATA_DIR / "annotation_new")
    args = parser.parse_args()

    df = pd.read_csv(args.data, keep_default_na=False)

    # take a share of every intent (at least 3 each), then shuffle
    per_intent = {intent: max(3, round(args.n * len(g) / len(df))) for intent, g in df.groupby("intent")}
    sample = pd.concat([g.sample(per_intent[intent], random_state=0) for intent, g in df.groupby("intent")])
    sample = sample.sample(frac=1, random_state=1)

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    sample[["id", "text"]].assign(annotator_intent="").to_csv(outdir / "annotation_sheet.csv", index=False)
    sample[["id", "intent"]].to_csv(outdir / "annotation_key.csv", index=False)

    with open(outdir / "label_guide.txt", "w") as f:
        f.write("Write exactly one of these labels in the annotator_intent column for each utterance.\n")
        f.write("Utterances may be direct commands or indirect statements of a need "
                "(e.g. 'I'm freezing' -> temp_up).\n\n")
        for intent, definition in sorted(INTENT_DEFINITIONS.items()):
            f.write(f"{intent}: {definition}\n")

    print(f"{len(sample)} utterances written to {outdir}. Keep annotation_key.csv away from the annotator.")


if __name__ == "__main__":
    main()
