"""Fine-tune a small BERT-style model (DistilBERT or RoBERTa) for intent classification.

- Trains on the train split only. 10% of train is held out as a validation set
  and used to pick the best epoch. The test split is only scored at the end.
- Repeats everything for a few random seeds because the dataset is small and
  the results move around a bit between runs.
- Only the predictions of the LAST seed are saved (the mean +- std over all
  seeds is printed).

Run from the repo root:
    python -m src.finetune_bert --epochs 25 --bs 8
    python -m src.finetune_bert --model roberta-base --epochs 25 --bs 8 --label_smoothing 0.1
"""
import argparse
import random

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score, classification_report
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification, get_linear_schedule_with_warmup

from src.common import DATASET, RESULTS_DIR, load_dataset, save_test_results

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def make_dataset(tokenizer, texts, label_ids, max_len=48):
    enc = tokenizer(list(texts), padding="max_length", truncation=True,
                    max_length=max_len, return_tensors="pt")
    return TensorDataset(enc["input_ids"], enc["attention_mask"], torch.tensor(label_ids))


@torch.no_grad()
def predict(model, dataset, batch_size=64):
    model.eval()
    preds = []
    for ids, mask, _ in DataLoader(dataset, batch_size=batch_size):
        logits = model(input_ids=ids.to(DEVICE), attention_mask=mask.to(DEVICE)).logits
        preds += logits.argmax(-1).cpu().tolist()
    return np.array(preds)


def run_one_seed(seed, train_all, test, labels, args, tokenizer):
    set_seed(seed)
    label_to_id = {label: i for i, label in enumerate(labels)}

    # hold out 10% of train for validation
    train, val = train_test_split(train_all, test_size=0.1, stratify=train_all.intent, random_state=seed)
    train_ds = make_dataset(tokenizer, train.text, train.intent.map(label_to_id).tolist())
    val_ds = make_dataset(tokenizer, val.text, val.intent.map(label_to_id).tolist())
    test_ds = make_dataset(tokenizer, test.text, test.intent.map(label_to_id).tolist())

    # use_kernels=False avoids a hub-kernels/Triton error I got on the GPU server
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model, num_labels=len(labels), use_kernels=False).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    loader = DataLoader(train_ds, batch_size=args.bs, shuffle=True)
    total_steps = args.epochs * len(loader)
    scheduler = get_linear_schedule_with_warmup(optimizer, int(0.1 * total_steps), total_steps)

    best_f1 = -1
    best_state = None
    for epoch in range(1, args.epochs + 1):
        model.train()
        for ids, mask, y in loader:
            logits = model(input_ids=ids.to(DEVICE), attention_mask=mask.to(DEVICE)).logits
            loss = torch.nn.functional.cross_entropy(logits, y.to(DEVICE),
                                                     label_smoothing=args.label_smoothing)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()

        val_f1 = f1_score(val.intent.map(label_to_id), predict(model, val_ds),
                          average="macro", zero_division=0)
        print(f"  seed {seed} epoch {epoch}: val macro-F1 {val_f1:.3f}")
        if val_f1 > best_f1:
            best_f1 = val_f1
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    # go back to the best epoch (picked on validation, never on test)
    model.load_state_dict(best_state)
    test_preds = predict(model, test_ds)
    return test.assign(pred=[labels[i] for i in test_preds])


def default_name(model_name):
    """Name used for the output files, e.g. 'distilbert' or 'roberta'."""
    lowered = model_name.lower()
    for key in ("distilbert", "roberta"):
        if key in lowered:
            return key
    return lowered.split("/")[-1]


def main():
    parser = argparse.ArgumentParser(description="Fine-tune DistilBERT / RoBERTa")
    parser.add_argument("--data", default=DATASET)
    parser.add_argument("--model", default="distilbert-base-uncased")
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--bs", type=int, default=16)
    parser.add_argument("--label_smoothing", type=float, default=0.0)
    parser.add_argument("--name", default=None, help="prefix for the result files (default: from model name)")
    parser.add_argument("--outdir", default=RESULTS_DIR)
    args = parser.parse_args()
    name = args.name or default_name(args.model)

    df, train_all, test = load_dataset(args.data)
    labels = sorted(df.intent.unique())
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    print(f"device: {DEVICE}   model: {args.model}")

    accs, f1s = [], []
    for seed in range(args.seeds):
        result = run_one_seed(seed, train_all, test, labels, args, tokenizer)
        accs.append(accuracy_score(result.intent, result.pred))
        f1s.append(f1_score(result.intent, result.pred, average="macro", zero_division=0))
        print(f"seed {seed} TEST: acc {accs[-1]:.3f}  macro-F1 {f1s[-1]:.3f}")

    print(f"\n{args.model} over {args.seeds} seeds: "
          f"acc {np.mean(accs):.3f} +- {np.std(accs):.3f}, macro-F1 {np.mean(f1s):.3f} +- {np.std(f1s):.3f}")
    print(classification_report(result.intent, result.pred, zero_division=0))
    save_test_results(result, name, args.outdir)


if __name__ == "__main__":
    main()
