"""Interactive terminal chat with a trained NeboAI model.

Example:
    python predict.py --model-dir model
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

EXIT_COMMANDS = {"exit", "quit", "выход"}
STOP_SEQUENCES = ("\nПользователь:", "\nАссистент:", "\nСистема:")


def build_prompt(history: list[tuple[str, str]], question: str, eos_token: str) -> str:
    parts = []
    for user, assistant in history:
        parts.append(f"Пользователь: {user}\nАссистент: {assistant}{eos_token}\n")
    parts.append(f"Пользователь: {question}\nАссистент:")
    return "".join(parts)


def strip_continuation(text: str) -> str:
    end = len(text)
    for stop in STOP_SEQUENCES:
        position = text.find(stop)
        if position >= 0:
            end = min(end, position)
    return text[:end].strip()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model-dir", type=Path, default=Path(__file__).resolve().parent / "model", help="Directory with the trained model.")
    parser.add_argument("--history-turns", type=int, default=3, help="How many past exchanges the bot remembers.")
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--temperature", type=float, default=0.5)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--repetition-penalty", type=float, default=1.1)
    return parser.parse_args()


@torch.no_grad()
def generate_reply(model, tokenizer, device: str, prompt: str, args: argparse.Namespace) -> str:
    """Generate the assistant's reply for ``prompt``."""
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    inputs.pop("token_type_ids", None)
    output = model.generate(
        **inputs,
        max_new_tokens=args.max_new_tokens,
        do_sample=True,
        temperature=args.temperature,
        top_p=args.top_p,
        repetition_penalty=args.repetition_penalty,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )
    new_tokens = output[0][inputs["input_ids"].shape[1]:]
    return strip_continuation(tokenizer.decode(new_tokens, skip_special_tokens=True))


def main() -> int:
    args = parse_args()
    if not (args.model_dir / "config.json").is_file():
        print(f"Model not found: {args.model_dir}. Train a model first: python {Path(__file__).with_name('train.py')}", file=sys.stderr)
        return 1

    print("Loading model...")
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir)
    model = AutoModelForCausalLM.from_pretrained(args.model_dir)
    if model.config.model_type == "bert":
        print("This is a BERT model, which cannot generate text. Retrain with train.py.", file=sys.stderr)
        return 1

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device).eval()
    print(f"Model loaded on: {device}")
    print("Ready! Type a message (or 'exit' to quit).\n")

    history: list[tuple[str, str]] = []
    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if user_input.lower() in EXIT_COMMANDS:
            break
        if not user_input:
            continue

        prompt = build_prompt(history[-args.history_turns:], user_input, tokenizer.eos_token)
        reply = generate_reply(model, tokenizer, device, prompt, args)
        print(f"AI: {reply}\n")
        history.append((user_input, reply))

    print("Bye!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
