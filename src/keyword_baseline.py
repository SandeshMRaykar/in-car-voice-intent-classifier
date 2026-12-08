"""Keyword baseline for the in-car intent classifier.

Every intent has a few regex patterns with weights. A sentence gets a score per
intent (sum of the weights of the patterns that match), the intent with the
highest score wins, ties go to PRIORITY, and if nothing matches we say no_action.

The rules were written by reading the TRAIN rows, but I could see the test rows
while writing them too, so the test score of this baseline is probably a bit
optimistic. Treat it as an upper bound.

Run from the repo root:
    python -m src.keyword_baseline --train-only   # only look at train (use while editing rules)
    python -m src.keyword_baseline                # also score the test split
"""
import argparse
import re
from pathlib import Path

from sklearn.metrics import accuracy_score, f1_score, classification_report

from src.common import DATASET, RESULTS_DIR, load_dataset, save_test_results

# (regex, weight). Weight 3 = explicit command, 2 = strong cue, 1 = weak cue.
RULES = {
    "temp_up": [
        (r"\b(turn up|raise|increase|crank up|warm up|up the)\b.*\b(heat|temp\w*|cabin|car)\b", 3),
        (r"\bwarmer\b|\bcozier\b", 3),
        (r"\b(freezing|shivering|chilly|numb|refrigerator)\b", 2),
        (r"\btoo cold\b|\bso cold\b|\bi'?m cold\b|\bcold air\b|\bbrrr\b|\bsee my breath\b", 2),
        (r"\bcan'?t feel my (fingers|hands)\b|\bnose is running\b", 2),
    ],
    "temp_down": [
        (r"\b(lower|decrease|reduce|turn down)\b.*\b(heat|temp\w*|heater)\b", 3),
        (r"\bcooler\b", 3),
        (r"\b(boiling|roasting|sweat\w*|sauna|oven|overheating|burning up|stifling)\b", 2),
        (r"\btoo hot\b|\bso hot\b|\bway too hot\b|\bwarm\b|\bheat anymore\b", 2),
        (r"\bshirt is sticking\b", 2),
    ],
    "fan_up": [
        (r"\b(increase|raise|boost|stronger|faster|maximum|high)\b.*\b(fan|airflow|air)\b", 3),
        (r"\bfan\b.*\b(high|max\w*|up|stronger|faster)\b", 3),
        (r"\bmore air\b|\bincrease the airflow\b", 3),
        (r"\b(barely|hardly|weak|faint|trickle|dead|circulat\w*)\b.*\b(air|vents?|airflow|breeze)\b", 2),
        (r"\b(air|vents?|airflow|breeze)\b.*\b(barely|hardly|weak|faint|trickle|dead|circulating|forever|cutting it|doing anything)\b", 2),
        (r"\bcan'?t feel a breeze\b|\bany airflow\b", 2),
    ],
    "fan_down": [
        (r"\b(lower|reduce|slow|decrease|turn down)\b.*\b(fan|blower|air)\b", 3),
        (r"\bfan\b.*\b(low|down|slower|quieter)\b", 3),
        (r"\bslow the fan\b", 3),
        (r"\b(fan|blower|vents?|wind|air|gust)\b.*\b(loud|noise|deafening|strong|aggressive|too much|too windy)\b", 2),
        (r"\b(loud|noise|too strong)\b.*\b(fan|vents?|blower)\b", 2),
        (r"\bblowing (right )?in my face\b|\btoo windy inside\b|\bhair is blowing\b|\beyes are drying\b", 2),
        (r"\bover the (vents|fan)\b", 2),
    ],
    "defrost": [
        (r"\bdefrost\w*|\bdefog\w*|\bdemist\w*", 4),
        (r"\b(fogg\w+|foggy|frosted|steamed|misted|fogging|ice)\b", 3),
        (r"\b(can'?t|cannot|barely)\b.*\bsee\b.*\b(windshield|rear window|road|glass|out)\b", 3),
        (r"\bvisibility\b|\bwindshield is (blurry|all)\b", 2),
        (r"\bwindows?\b.*\bfog", 3),
    ],
    "seat_heat_on": [
        (r"\b(turn|switch|put) on\b.*\bseat\b.*\b(heat\w*|warm\w*)\b", 4),
        (r"\bseat (heater|warmer)s?\b", 2),
        (r"\b(seat|leather)\b.*\b(cold|ice|freezing|icy)\b", 3),
        (r"\b(cold|freezing|ice)\b.*\bseat\b", 3),
        (r"\b(back|legs|thighs?)\b.*\b(freezing|cold)\b", 3),
        (r"\bheated seats?\b", 1),
        (r"\bactivate\b.*\bseat\b", 3),
    ],
    "seat_heat_off": [
        (r"\b(turn|switch|shut|cut|disable)\b.*\b(off|the heat)\b.*\bseat\b", 4),
        (r"\b(turn|switch|shut|cut|disable)\b.*\bseat\b.*\boff\b", 4),
        (r"\b(disable|cut)\b.*\b(seat|heated)\b", 4),
        (r"\bseat\b.*\b(too hot|too warm|too toasty|scorching|hot plate|roasting|overheating|burning)\b", 4),
        (r"\b(sweating|sweaty|overheating|hot)\b.*\b(seat|against the seat)\b", 3),
        (r"\bseat heater is making\b|\bburning hot sitting\b", 3),
        (r"\bmy seat is (too )?hot\b", 4),
    ],
    "window_open": [
        (r"\b(open|lower|roll down|rolled down|crack)\b.*\bwindows?\b", 3),
        (r"\bwindows?\b.*\b(open|down)\b", 2),
        (r"\b(fresh air|breeze from outside|stale|stagnant|suffocat\w*|breathe|breathing)\b", 3),
        (r"\bsmells weird\b|\btalk to the guy\b|\bdrive-through\b|\bparking attendant\b|\bhand the ticket\b", 3),
    ],
    "window_close": [
        (r"\b(close|shut|put up|keep)\b.*\bwindows?\b|\bwindows?\b.*\b(up|closed)\b", 3),
        (r"\b(wind|noise|rain|drizzle|dust|fumes|exhaust|snow|tunnel|papers|hair|truck|street)\b", 2),
        (r"\bsound professional\b|\bkeep the windows up\b|\bclose up my side\b", 3),
        (r"\bwindow open\b", 2),
    ],
    "volume_up": [
        (r"\b(turn up|increase|raise|boost|bring up|move)\b.*\b(volume|audio|sound|output|radio|podcast)\b", 3),
        (r"\b(louder|volume up|turn up the volume|audio up|one level)\b", 3),
        (r"\b(barely|hardly|cannot|can'?t|almost inaudible|inaudible|whisper\w*|faint|muffled|quiet\w*|distant|soft|buried|drowning|drowned|lost|missing|fades|too quiet)\b.*\b(hear|music|song|radio|podcast|audiobook|vocals?|guitar|bass|dialogue|narrator|melody|chorus|track|playlist|interview|announcements?|navigation|lyrics)\b", 2),
        (r"\b(music|song|radio|podcast|audiobook|vocals?|guitar|bass|dialogue|narrator|melody|chorus|track|playlist|interview|announcements?|singer)\b.*\b(quiet\w*|inaudible|faint|distant|soft|buried|drowning|lost|whisper\w*|muffled|barely|hard to hear|too soft|punch|noticeable)\b", 2),
        (r"\bleaning toward the speaker\b|\bhear the audiobook\b|\bcome through more clearly\b|\blouder than our playlist\b|\bmissing what the narrator\b|\bhardly hear\b", 3),
        (r"\bsounds (so )?distant\b|\bmore punch\b|\bchorus came through\b", 3),
    ],
    "volume_down": [
        (r"\b(lower|reduce|decrease|drop|turn down|take .* down)\b.*\b(volume|audio|sound|speaker|music|radio|podcast|level)\b", 3),
        (r"\bquieter\b|\bmusic down\b|\bvolume lower\b|\bsound down\b", 3),
        (r"\b(too loud|painfully loud|uncomfortably loud|blasting|booming|deafening|thumping|shouting|shaking the windows|overpowering|overwhelming|intense|intrusive|hurting my ears|ears are ringing|headache|startl\w+|rattling|shout over|drowning us)\b", 3),
        (r"\blouder than it needs\b|\bcannot focus with the speakers\b|\bnormal chat\b|\bpeace from\b", 3),
        (r"\bnoise\b.*\bheadache\b|\bhear myself think\b", 3),
    ],
    "play_pause": [
        (r"\b(pause|resume|stop the playback|hold the track)\b", 4),
        (r"\bplay\b.*\b(music|podcast|playlist|album|audio|jazz|audiobook)\b|\bstart the podcast\b", 4),
        (r"\b(silence|quiet moment|without (the )?music|without a soundtrack|think without)\b", 3),
        (r"\b(music|tunes|soundtrack|playlist|audiobook|podcast|audio|songs?)\b.*\b(wait|continue|nice to hear|help|resume|distracting|would be nice|bearable|again|back on|not keep playing|while we talk|can continue)\b", 2),
        (r"\bpick up where\b|\bnext part of my audiobook\b|\bhear the directions, not the song\b|\blisten to the person\b|\benough audio\b", 3),
        (r"\bmiss having something playing\b|\bsilence is getting awkward\b|\btoo quiet without\b|\bnothing is playing\b|\bwould like some music\b|\bbackground music\b|\bcould use a soundtrack\b", 3),
        (r"\bimportant call\b|\bhard to follow this conversation\b|\btrying to listen\b|\bfavorite songs again\b|\bheard? again\b", 2),
    ],
    "find_charging": [
        (r"\bcharg\w+ (station|stop|break|buffer|point)s?\b|\bev charging\b|\bfast-charging\b|\bsomewhere to (plug in|charge)\b", 4),
        (r"\b(battery|charge|range)\b.*\b(low|empty|run out|running out|last|dropping|out of|not going|low-battery|uncomfortably low|almost no|barely enough|buffer|cover|warning)\b", 3),
        (r"\b(run(ning)? out of charge|out of charge|top up|recharg\w+|plug in|get some charge|low-battery)\b", 3),
        (r"\bcharg\w+ (the vehicle|soon)\b|\bcharged the vehicle\b|\bbefore the battery runs out\b|\bone more charging\b", 3),
    ],
    "navigate_home": [
        (r"\b(home|house|apartment|my place|our place)\b", 3),
        (r"\bsaved (home )?(location|address)\b|\bhome address\b", 3),
        (r"\bheading? back\b|\bhead back\b|\bback at my\b|\bcall it a day\b|\bwrap this up\b|\bback before\b|\bmake our way back\b", 2),
        (r"\bget back to my\b|\bend this outing\b|\bour place\b", 3),
    ],
    "reroute": [
        (r"\b(reroute|recalculate|alternate route|another route|different route|different way|another way|faster route|quicker alternative|different road|better way|easier way|way around|around the traffic|update the directions)\b", 4),
        (r"\b(detour|closure|closed|blocked|barricade|congestion|traffic jam|backed up|roadwork|construction|stuck)\b", 3),
        (r"\b(wrong (turn|highway)|missed (our |the )?exit|missed exit|wrong direction|going in circles|off the planned route|no longer seems accessible|taking much longer|moving at all|will be late|avoid)\b", 3),
        (r"\bchange the route\b|\bnot moving\b|\bwill not get through\b|\bnot to drive through\b", 3),
    ],
}

# Tie-break order: more specific / explicit intents first
PRIORITY = ["defrost", "seat_heat_off", "seat_heat_on", "find_charging", "navigate_home", "reroute",
            "play_pause", "volume_down", "volume_up", "fan_down", "fan_up", "temp_down", "temp_up",
            "window_close", "window_open"]

COMPILED = {intent: [(re.compile(pattern, re.I), weight) for pattern, weight in patterns]
            for intent, patterns in RULES.items()}


def scores(text):
    """Total rule weight for every intent."""
    return {intent: sum(w for rx, w in patterns if rx.search(text))
            for intent, patterns in COMPILED.items()}


def predict(text):
    s = scores(text)
    best = max(s.values())
    if best == 0:
        return "no_action"
    for intent in PRIORITY:
        if s[intent] == best:
            return intent


def evaluate(df, name):
    """Print metrics for one split and return the df with a 'pred' column."""
    pred = df["text"].map(predict)
    print(f"\n===== {name} (n={len(df)}) =====")
    print(f"accuracy : {accuracy_score(df.intent, pred):.3f}")
    print(f"macro-F1 : {f1_score(df.intent, pred, average='macro', zero_division=0):.3f}")
    print(classification_report(df.intent, pred, zero_division=0))
    return df.assign(pred=pred)


def main():
    parser = argparse.ArgumentParser(description="Keyword baseline")
    parser.add_argument("--data", default=DATASET)
    parser.add_argument("--train-only", action="store_true",
                        help="only evaluate on train (so the test set stays unseen while tuning)")
    parser.add_argument("--outdir", default=RESULTS_DIR)
    args = parser.parse_args()
    outdir = Path(args.outdir)

    _, train, test = load_dataset(args.data)

    train_pred = evaluate(train, "TRAIN")
    if args.train_only:
        # save the train mistakes so the rules can be improved
        outdir.mkdir(parents=True, exist_ok=True)
        train_pred[train_pred.intent != train_pred.pred].to_csv(outdir / "keyword_train_errors.csv", index=False)
        return

    test_pred = evaluate(test, "TEST")
    cm = save_test_results(test_pred, "keyword", outdir)
    print("\nConfusion matrix (rows = true, cols = predicted):")
    print(cm.to_string())


if __name__ == "__main__":
    main()
