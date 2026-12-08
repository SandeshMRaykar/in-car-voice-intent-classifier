"""Shared paths, label definitions and small helpers used by all the scripts."""
from pathlib import Path

import pandas as pd
from sklearn.metrics import confusion_matrix

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"

DATASET = DATA_DIR / "intent_dataset_500.csv"
DIRECTNESS_DATASET = DATA_DIR / "intent_dataset_500_directness.csv"

# short description of every intent, used in the LLM prompt and the annotation guide
INTENT_DEFINITIONS = {
    "temp_up": "raise the cabin temperature (driver is cold)",
    "temp_down": "lower the cabin temperature (driver is hot)",
    "fan_up": "increase the AC/heater fan speed or airflow",
    "fan_down": "decrease the AC/heater fan speed or airflow/noise",
    "defrost": "defrost or defog the windows/windshield",
    "seat_heat_on": "turn the seat heater on",
    "seat_heat_off": "turn the seat heater off",
    "window_open": "open the car window(s) or let in fresh air",
    "window_close": "close the car window(s)",
    "volume_up": "increase the audio/media volume",
    "volume_down": "decrease the audio/media volume",
    "play_pause": "play, resume, pause or stop the music/podcast/audio",
    "find_charging": "find an EV charging station / battery is low",
    "navigate_home": "navigate to the driver's home",
    "reroute": "change or recalculate the current route (traffic, closure, wrong turn)",
    "no_action": "chatter, questions or statements that should NOT trigger any car action",
}


def load_dataset(path=DATASET):
    """Read the dataset and return (full df, train df, test df)."""
    df = pd.read_csv(path)
    return df, df[df.split == "train"], df[df.split == "test"]


def save_test_results(test_pred, name, outdir=RESULTS_DIR):
    """Write predictions, errors and the confusion matrix for one system.

    test_pred is the test dataframe with an extra 'pred' column. Files are named
    <name>_test_predictions.csv etc. so the evaluation scripts can find them.
    Returns the confusion matrix.
    """
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    labels = sorted(test_pred.intent.unique())
    cm = pd.DataFrame(confusion_matrix(test_pred.intent, test_pred.pred, labels=labels),
                      index=labels, columns=labels)

    test_pred.to_csv(outdir / f"{name}_test_predictions.csv", index=False)
    test_pred[test_pred.intent != test_pred.pred].to_csv(outdir / f"{name}_test_errors.csv", index=False)
    cm.to_csv(outdir / f"{name}_confusion_matrix.csv")
    print(f"\nSaved {name} results to {outdir}")
    return cm
