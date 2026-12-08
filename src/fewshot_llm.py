"""Few-shot intent classification with an open LLM running on a local GPU (no API key needed).

The prompt lists the intents and a few labelled examples per intent. The examples
come from the TRAIN split only, and the model labels the TEST split once.

On the GPU server I had to point the Hugging Face cache somewhere with space first:
    export HF_HOME=/path/with/space/hf_cache

Run from the repo root:
    python -m src.fewshot_llm --dry_run                 # just print the prompt
    python -m src.fewshot_llm --k 3 --seed 0            # real run (needs a GPU)
"""
import argparse

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, classification_report

from src.common import DATASET, INTENT_DEFINITIONS, RESULTS_DIR, load_dataset, save_test_results


def build_system_prompt(train, labels, k, seed):
    """System prompt with the intent list and k random train examples per intent."""
    rng = np.random.RandomState(seed)
    lines = [
        "You are the intent classifier of an in-car voice assistant.",
        "Classify each driver utterance into exactly ONE of these intents. Utterances may be",
        "direct commands or indirect statements of a need (e.g. 'I'm freezing' -> temp_up).",
        "If the utterance does not ask for any car action, answer no_action.",
        "",
        "Intents:",
    ]
    lines += [f"- {label}: {INTENT_DEFINITIONS[label]}" for label in labels]

    lines += ["", "Examples:"]
    for label in labels:
        rows = train[train.intent == label]
        for text in rows.sample(min(k, len(rows)), random_state=rng).text:
            lines.append(f'"{text}" -> {label}')

    lines += ["", "Reply with ONLY the intent name, nothing else."]
    return "\n".join(lines)


def parse_reply(reply, labels):
    """Turn the raw LLM output into one of the labels (or None if we can't)."""
    cleaned = reply.strip().lower().strip("\"'`. ")
    if cleaned in labels:
        return cleaned
    # fall back to any label mentioned in the text, longest first so
    # that e.g. "seat_heat_on" is not mistaken for something shorter
    for label in sorted(labels, key=len, reverse=True):
        if label in cleaned:
            return label
    return None


def main():
    parser = argparse.ArgumentParser(description="Few-shot LLM classifier")
    parser.add_argument("--data", default=DATASET)
    parser.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--k", type=int, default=3, help="examples per intent")
    parser.add_argument("--seed", type=int, default=0, help="seed for picking the examples")
    parser.add_argument("--bs", type=int, default=16)
    parser.add_argument("--dry_run", action="store_true", help="print the prompt and stop")
    parser.add_argument("--name", default="fewshot")
    parser.add_argument("--outdir", default=RESULTS_DIR)
    args = parser.parse_args()

    df, train, test = load_dataset(args.data)
    labels = sorted(df.intent.unique())
    system_prompt = build_system_prompt(train, labels, args.k, args.seed)

    if args.dry_run:
        print(system_prompt)
        print(f"\n[{len(system_prompt.split())} words, {len(test)} test utterances]")
        return

    # heavy imports only when we really run the model
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    tokenizer.padding_side = "left"   # needed for batched generation
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    # sdpa attention + use_kernels=False was what worked on our A100 server
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, device_map="cuda",
        attn_implementation="sdpa", use_kernels=False).eval()

    def to_chat(text):
        messages = [{"role": "system", "content": system_prompt}, {"role": "user", "content": text}]
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    texts = list(test.text)
    preds = []
    invalid = 0
    for start in range(0, len(texts), args.bs):
        batch = [to_chat(t) for t in texts[start:start + args.bs]]
        enc = tokenizer(batch, return_tensors="pt", padding=True).to("cuda")
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=8, do_sample=False,
                                 pad_token_id=tokenizer.pad_token_id)
        for row in out[:, enc["input_ids"].shape[1]:]:
            label = parse_reply(tokenizer.decode(row, skip_special_tokens=True), labels)
            if label is None:
                invalid += 1
                label = "no_action"
            preds.append(label)
        print(f"  {len(preds)}/{len(texts)} done")

    result = test.assign(pred=preds)
    acc = accuracy_score(result.intent, result.pred)
    f1 = f1_score(result.intent, result.pred, average="macro", zero_division=0)
    print(f"\nFew-shot ({args.model}, k={args.k}): acc {acc:.3f}  macro-F1 {f1:.3f}  invalid replies: {invalid}")
    print(classification_report(result.intent, result.pred, zero_division=0))
    save_test_results(result, args.name, args.outdir)


if __name__ == "__main__":
    main()
