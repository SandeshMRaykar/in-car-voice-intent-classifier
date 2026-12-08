# In-car intent classification: direct vs. indirect requests

Course project for CSCI 682 (Topics in AI). By Hrishikesh Hasabnis and Sandesh Raykar.

A driver can ask for something directly ("turn up the heat") or indirectly ("I'm freezing").
This project compares four ways of mapping a spoken or typed request to one of 16 labels
(15 car actions plus `no_action`) and checks whether indirect requests are harder:

| System | Idea |
| --- | --- |
| Keyword baseline | hand-written weighted regex rules |
| DistilBERT | fine-tuned `distilbert-base-uncased` |
| RoBERTa | fine-tuned `roberta-base` |
| Few-shot LLM | `Qwen2.5-7B-Instruct` prompted with 3 examples per intent, no training |

There is also a small demo that takes an audio clip, transcribes it with Whisper and sends the
text through the classifier to get a car action.

## Project layout

```
.
├── data/
│   ├── intent_dataset_500.csv              # 500 sentences, 371 train / 129 test
│   ├── intent_dataset_500_directness.csv   # same + direct / indirect label
│   └── annotation/                         # second annotator's labels (for Cohen's kappa)
├── demo_audio/                             # three short clips for the voice demo
├── src/
│   ├── common.py                           # paths, intent definitions, saving helpers
│   ├── keyword_baseline.py
│   ├── finetune_bert.py                    # DistilBERT and RoBERTa
│   ├── fewshot_llm.py
│   ├── eval_by_directness.py
│   ├── error_analysis.py
│   ├── compute_kappa.py
│   ├── voice_demo.py
│   └── data_prep/                          # scripts used to build the labels
├── main.py                                 # entry point, runs the whole pipeline
└── requirements.txt
```

The `results/` folder is not in the repo. It is created when you run the scripts.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate        # on Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Python 3.10+ is recommended. The keyword baseline and the evaluation scripts only need
pandas and scikit-learn. Fine-tuning and the few-shot model need a GPU.

## How to run

Run everything from the repo root with `python -m ...`.

The easiest way is the entry point:

```bash
python main.py --list        # show the steps
python main.py --cpu-only    # keyword baseline + analysis (no GPU needed)
python main.py               # everything, including DistilBERT, RoBERTa and the few-shot LLM (GPU)
python main.py --steps baseline errors   # only some steps
```

Each step is one of the scripts below, so you can also run them one by one:

```bash
# 1. systems (each one writes <name>_test_predictions.csv, _test_errors.csv and _confusion_matrix.csv to results/)
python -m src.keyword_baseline
python -m src.finetune_bert --epochs 25 --bs 8                                    # DistilBERT
python -m src.finetune_bert --model roberta-base --epochs 25 --bs 8 --label_smoothing 0.1
python -m src.fewshot_llm --k 3 --seed 0

# 2. analysis (reads every results/*_test_predictions.csv)
python -m src.eval_by_directness
python -m src.error_analysis
python -m src.compute_kappa
```

Handy options:
- `python -m src.keyword_baseline --train-only` only scores the train split, so the test set stays unseen while editing rules.
- `python -m src.fewshot_llm --dry_run` prints the prompt without loading the model.
- `finetune_bert.py` runs 3 seeds and prints mean +- std, but only saves the predictions of the last seed.
- If the home folder is full on a shared server, set `export HF_HOME=/some/big/folder/hf_cache` before downloading models.

## Voice demo

```bash
python -m src.voice_demo demo_audio/my_clip.mp4                       # "I am freezing" -> temp_up
python -m src.voice_demo demo_audio/no_action.mp4 --classifier keyword
python -m src.voice_demo --text "I'm freezing"                        # no audio, useful as a backup
python main.py --demo demo_audio/my_clip.mp4                          # same thing through main.py
```

The default classifier is the few-shot Qwen model (GPU). Use `--classifier keyword` to try it on a laptop.
ffmpeg is bundled through `imageio-ffmpeg`, so .mp4, .m4a, .mp3 and .wav files all work.

## Data

- `intent_dataset_500.csv`: columns `id, text, domain, intent, split`. Six domains (climate, media, navigation, cabin, seats, other).
- `intent_dataset_500_directness.csv`: adds `directness` (`direct`, `indirect`, or `n/a` for `no_action`) and `needs_check`.
  The first pass was done by `src/data_prep/label_directness.py`, then checked and corrected by hand.
- `data/annotation/`: a second annotator labelled 104 sentences without seeing our labels. `compute_kappa.py` compares them.

## Notes and limitations

- The test set is small (129 rows, 108 of them direct/indirect commands), so differences of a few points can be noise.
- The keyword rules were written while the test rows were visible, so its test score is optimistic and should be read as an upper bound.
- The direct vs. indirect numbers come from a single run (the saved seed), not an average.
- A lot of the sentences are written or LLM-assisted rather than real driver speech, and the second annotator also wrote part of the dataset, so the kappa is not a fully independent check.
- Running the neural models again will give slightly different numbers because of GPU randomness.
