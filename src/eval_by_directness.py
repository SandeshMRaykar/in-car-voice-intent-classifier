"""Accuracy of every system on direct vs. indirect test commands.

Prints three tables: overall, within each domain, and a domain-matched gap
(direct accuracy minus indirect accuracy, averaged over domains that have both
kinds of sentence). The no_action rows are left out because they are neither
direct nor indirect.

By default it reads every results/*_test_predictions.csv, so run the models first.

Run from the repo root:
    python -m src.eval_by_directness
    python -m src.eval_by_directness --preds results/keyword_test_predictions.csv results/fewshot_test_predictions.csv
"""
import argparse
import glob
from pathlib import Path

import pandas as pd
from sklearn.metrics import f1_score

from src.common import DIRECTNESS_DATASET, RESULTS_DIR


def system_name(path):
    return Path(path).name.replace("_test_predictions.csv", "")


def main():
    parser = argparse.ArgumentParser(description="Direct vs. indirect accuracy")
    parser.add_argument("--directness", default=DIRECTNESS_DATASET)
    parser.add_argument("--preds", nargs="+", default=None,
                        help="prediction files (default: all in results/)")
    args = parser.parse_args()

    pred_files = args.preds or sorted(glob.glob(str(RESULTS_DIR / "*_test_predictions.csv")))
    if not pred_files:
        raise SystemExit("No prediction files found. Run the models first (see README).")

    # keep_default_na=False because "n/a" would otherwise be read as a missing value
    meta = pd.read_csv(args.directness, keep_default_na=False)[["id", "domain", "directness"]]

    overall_rows, domain_rows, gap_rows = [], [], []
    for path in pred_files:
        name = system_name(path)
        preds = pd.read_csv(path).drop(columns=["domain"], errors="ignore").merge(meta, on="id")
        preds = preds[preds.directness != "n/a"]
        preds = preds.assign(correct=preds.intent == preds.pred)

        # overall numbers for all / direct / indirect
        subsets = [("all commands", preds)] + list(preds.groupby("directness"))
        for subset_name, g in subsets:
            overall_rows.append({
                "system": name, "subset": subset_name, "n": len(g),
                "accuracy": round(g.correct.mean(), 3),
                "macro_f1": round(f1_score(g.intent, g.pred, average="macro", zero_division=0), 3),
            })

        # per domain, and the gap weighted by the smaller group size
        gaps, weights = [], []
        for domain, g in preds.groupby("domain"):
            direct = g[g.directness == "direct"]
            indirect = g[g.directness == "indirect"]
            domain_rows.append({
                "system": name, "domain": domain,
                "direct": f"{direct.correct.mean():.2f} (n={len(direct)})" if len(direct) else "-",
                "indirect": f"{indirect.correct.mean():.2f} (n={len(indirect)})" if len(indirect) else "-",
            })
            if len(direct) and len(indirect):
                gaps.append(direct.correct.mean() - indirect.correct.mean())
                weights.append(min(len(direct), len(indirect)))
        weighted_gap = sum(g * w for g, w in zip(gaps, weights)) / sum(weights)
        gap_rows.append({"system": name,
                         "domain_matched_gap_direct_minus_indirect": round(weighted_gap, 3),
                         "domains_used": len(gaps)})

    print("\n== Overall ==")
    print(pd.DataFrame(overall_rows).to_string(index=False))
    print("\n== Within each domain (accuracy, n) ==")
    print(pd.DataFrame(domain_rows).to_string(index=False))
    print("\n== Domain-matched gap (positive = indirect is harder) ==")
    print(pd.DataFrame(gap_rows).to_string(index=False))


if __name__ == "__main__":
    main()
