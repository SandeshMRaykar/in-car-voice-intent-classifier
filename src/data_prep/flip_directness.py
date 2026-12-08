"""Flip direct <-> indirect for some rows after checking them by hand.

Run from the repo root, e.g. to flip rows 67 and 285:
    python -m src.data_prep.flip_directness 67 285
The CSV is edited in place.
"""
import argparse

import pandas as pd

from src.common import DIRECTNESS_DATASET


def main():
    parser = argparse.ArgumentParser(description="Flip directness labels")
    parser.add_argument("ids", nargs="+", type=int, help="row ids to flip")
    parser.add_argument("--csv", default=DIRECTNESS_DATASET)
    args = parser.parse_args()

    df = pd.read_csv(args.csv, keep_default_na=False)
    for row_id in args.ids:
        mask = df.id == row_id
        if not mask.any():
            print(f"id {row_id}: not found")
            continue
        current = df.loc[mask, "directness"].iloc[0]
        if current not in ("direct", "indirect"):
            print(f"id {row_id}: is {current}, skipped")
            continue
        new = "indirect" if current == "direct" else "direct"
        df.loc[mask, "directness"] = new
        print(f"id {row_id}: {current} -> {new}  | {df.loc[mask, 'text'].iloc[0]}")

    df.to_csv(args.csv, index=False)


if __name__ == "__main__":
    main()
