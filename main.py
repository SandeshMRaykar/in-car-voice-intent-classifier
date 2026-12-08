"""Entry point: runs the whole project (or just some steps) in order.

Examples:
    python main.py                      # everything (needs a GPU for the three model steps)
    python main.py --cpu-only           # keyword baseline + analysis, works on a laptop
    python main.py --steps baseline directness errors
    python main.py --list               # show the step names
    python main.py --demo "I'm freezing"   # run the voice demo on a typed sentence

Every step is just one of the scripts in src/, so you can also run them one by one
(see the README). Results are written to results/.
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent

# name -> (description, module, extra args, needs GPU)
STEPS = {
    "baseline":   ("Keyword baseline", "src.keyword_baseline", [], False),
    "distilbert": ("Fine-tune DistilBERT", "src.finetune_bert", ["--epochs", "25", "--bs", "8"], True),
    "roberta":    ("Fine-tune RoBERTa", "src.finetune_bert",
                   ["--model", "roberta-base", "--epochs", "25", "--bs", "8", "--label_smoothing", "0.1"], True),
    "fewshot":    ("Few-shot Qwen2.5-7B", "src.fewshot_llm", ["--k", "3", "--seed", "0"], True),
    "directness": ("Direct vs. indirect accuracy", "src.eval_by_directness", [], False),
    "errors":     ("Error analysis", "src.error_analysis", [], False),
    "kappa":      ("Inter-annotator kappa", "src.compute_kappa", [], False),
}


def run_step(name):
    description, module, extra, _ = STEPS[name]
    print(f"\n{'=' * 60}\n[{name}] {description}\n{'=' * 60}", flush=True)
    start = time.time()
    result = subprocess.run([sys.executable, "-m", module, *extra], cwd=ROOT)
    if result.returncode != 0:
        sys.exit(f"\nStep '{name}' failed (exit code {result.returncode}). Stopping.")
    print(f"[{name}] done in {time.time() - start:.0f}s")


def run_demo(texts, files):
    cmd = [sys.executable, "-m", "src.voice_demo", *files]
    for text in texts:
        cmd += ["--text", text]
    subprocess.run(cmd, cwd=ROOT)


def main():
    parser = argparse.ArgumentParser(description="Run the in-car intent classification project")
    parser.add_argument("--steps", nargs="+", choices=list(STEPS), help="only run these steps (in the given order)")
    parser.add_argument("--cpu-only", action="store_true", help="skip the steps that need a GPU")
    parser.add_argument("--list", action="store_true", help="list the steps and exit")
    parser.add_argument("--demo", nargs="*", metavar="TEXT_OR_FILE",
                        help="run the voice demo instead; give audio files and/or sentences in quotes")
    args = parser.parse_args()

    if args.list:
        for name, (description, _, _, gpu) in STEPS.items():
            print(f"{name:11s} {description}{'  (GPU)' if gpu else ''}")
        return

    if args.demo is not None:
        files = [x for x in args.demo if Path(x).exists()]
        texts = [x for x in args.demo if x not in files]
        run_demo(texts, files)
        return

    steps = args.steps or list(STEPS)
    if args.cpu_only:
        steps = [s for s in steps if not STEPS[s][3]]
    print("Steps to run:", ", ".join(steps))

    for name in steps:
        run_step(name)
    print("\nAll done. Results are in the results/ folder.")


if __name__ == "__main__":
    main()
