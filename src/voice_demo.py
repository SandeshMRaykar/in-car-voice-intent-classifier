"""Voice demo: audio file -> Whisper speech-to-text -> intent classifier -> car action.

Needs: pip install faster-whisper imageio-ffmpeg
(imageio-ffmpeg ships its own ffmpeg, so nothing else has to be installed.)

Run from the repo root:
    python -m src.voice_demo demo_audio/my_clip.mp4                  # few-shot Qwen classifier (needs a GPU)
    python -m src.voice_demo demo_audio/my_clip.mp4 --classifier keyword
    python -m src.voice_demo --text "I'm freezing"                   # skip the audio, handy as a backup

Other flags: --whisper_model small|medium|large-v3, --whisper_device cuda|cpu,
--segments (classify every sentence separately instead of the whole clip)
"""
import argparse
import sys
import time

import pandas as pd

from src.common import DATASET

# what the "car" would do for each intent
ACTIONS = {
    "temp_up": "Raise the cabin temperature",
    "temp_down": "Lower the cabin temperature",
    "fan_up": "Increase the fan speed",
    "fan_down": "Decrease the fan speed",
    "defrost": "Turn on the defroster",
    "seat_heat_on": "Turn the seat heater on",
    "seat_heat_off": "Turn the seat heater off",
    "window_open": "Open the window",
    "window_close": "Close the window",
    "volume_up": "Turn the volume up",
    "volume_down": "Turn the volume down",
    "play_pause": "Play / pause the media",
    "find_charging": "Find a nearby charging station",
    "navigate_home": "Navigate home",
    "reroute": "Recalculate the route",
    "no_action": "No action (not a request)",
}


def load_audio(path):
    """Decode any audio/video file (mp4, m4a, mp3, wav...) to 16 kHz mono float32.

    faster-whisper's own decoder failed on our .mp4 files (PyAV version problem),
    so we call ffmpeg ourselves.
    """
    import shutil
    import subprocess
    import numpy as np

    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        import imageio_ffmpeg
        ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()

    cmd = [ffmpeg, "-nostdin", "-v", "error", "-i", str(path),
           "-vn", "-f", "f32le", "-ac", "1", "-ar", "16000", "-"]
    result = subprocess.run(cmd, capture_output=True)
    if result.returncode != 0 or not result.stdout:
        raise RuntimeError(f"ffmpeg could not read {path}: {result.stderr.decode()[:200]}")
    return np.frombuffer(result.stdout, dtype=np.float32)


def transcribe(files, args):
    """Run Whisper on every file. Returns a list of (file, [segment texts])."""
    from faster_whisper import WhisperModel

    try:
        compute_type = "float16" if args.whisper_device == "cuda" else "int8"
        model = WhisperModel(args.whisper_model, device=args.whisper_device, compute_type=compute_type)
    except Exception as err:
        print(f"[whisper] {args.whisper_device} failed ({str(err)[:80]}...), using CPU instead")
        model = WhisperModel(args.whisper_model, device="cpu", compute_type="int8")

    transcripts = []
    for path in files:
        start = time.time()
        segments, _ = model.transcribe(load_audio(path), language="en", beam_size=5, vad_filter=True)
        texts = [s.text.strip() for s in segments if s.text.strip()]
        print(f"[whisper] {path}: {len(texts)} segment(s) in {time.time() - start:.1f}s")
        transcripts.append((path, texts))
    return transcripts


def build_classifier(args):
    """Return a function text -> intent."""
    if args.classifier == "keyword":
        from src.keyword_baseline import predict
        return predict

    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    from src.fewshot_llm import build_system_prompt, parse_reply

    df = pd.read_csv(args.data)
    labels = sorted(df.intent.unique())
    system_prompt = build_system_prompt(df[df.split == "train"], labels, 3, 0)

    tokenizer = AutoTokenizer.from_pretrained(args.llm)
    model = AutoModelForCausalLM.from_pretrained(
        args.llm, dtype=torch.bfloat16, device_map="cuda",
        attn_implementation="sdpa", use_kernels=False).eval()

    def predict(text):
        messages = [{"role": "system", "content": system_prompt}, {"role": "user", "content": text}]
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        enc = tokenizer(prompt, return_tensors="pt").to("cuda")
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=8, do_sample=False,
                                 pad_token_id=tokenizer.eos_token_id)
        reply = tokenizer.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        return parse_reply(reply, labels) or "no_action"

    return predict


def main():
    parser = argparse.ArgumentParser(description="Speech-to-intent demo")
    parser.add_argument("files", nargs="*", help="audio or video files")
    parser.add_argument("--text", action="append", help="classify this text instead of audio")
    parser.add_argument("--classifier", choices=["fewshot", "keyword"], default="fewshot")
    parser.add_argument("--data", default=DATASET)
    parser.add_argument("--llm", default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--whisper_model", default="small")
    parser.add_argument("--whisper_device", default="cuda")
    parser.add_argument("--segments", action="store_true", help="classify each sentence separately")
    args = parser.parse_args()

    if not args.files and not args.text:
        sys.exit('Give an audio/video file or --text "..."')

    items = [("(typed text)", [t]) for t in (args.text or [])]
    if args.files:
        items += transcribe(args.files, args)

    predict = build_classifier(args)
    for source, segments in items:
        pieces = segments if args.segments else [" ".join(segments)]
        for text in pieces:
            intent = predict(text)
            print(f'\nSource    : {source}')
            print(f'Heard     : "{text}"')
            print(f'Intent    : {intent}')
            print(f'Car action: {ACTIONS.get(intent, intent)}')


if __name__ == "__main__":
    main()
