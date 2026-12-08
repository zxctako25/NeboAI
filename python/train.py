"""Fine-tune a small Russian GPT-2 model on chat dialogues from a data directory.

Example:
    python train.py --data-dir data --output-dir model --epochs 8
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import torch
from datasets import Dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    DataCollatorForLanguageModeling,
    PreTrainedTokenizerBase,
    Trainer,
    TrainingArguments,
    set_seed,
)

logger = logging.getLogger("neboai.train")

DEFAULT_BASE_MODEL = "ai-forever/rugpt3small_based_on_gpt2"


def load_dialogs(data_dir: Path, eos_token: str) -> list[str]:
    if not data_dir.is_dir():
        raise FileNotFoundError(f"Dataset directory not found: {data_dir}")

    texts: list[str] = []
    seen: set[tuple[tuple[str, str], ...]] = set()
    files = sorted(
        path
        for path in data_dir.rglob("*.jsonl")
        if path.is_file() and path.name.lower() != "val.jsonl"
    )
    if not files:
        raise FileNotFoundError(f"No .jsonl dataset files found in {data_dir}")

    labels = {"system": "Система", "user": "Пользователь", "assistant": "Ассистент"}
    for path in files:
        added = 0
        skipped = 0
        with path.open("r", encoding="utf-8-sig") as stream:
            for line in stream:
                if not line.strip():
                    continue
                try:
                    payload = json.loads(line)
                except json.JSONDecodeError:
                    skipped += 1
                    continue
                messages = payload.get("messages") if isinstance(payload, dict) else None
                if not isinstance(messages, list):
                    skipped += 1
                    continue
                normalized = []
                for message in messages:
                    if not isinstance(message, dict):
                        continue
                    role = message.get("role")
                    content = message.get("content")
                    if isinstance(role, str) and role in labels and isinstance(content, str) and content.strip():
                        normalized.append((role, content.strip()))
                if not any(role == "assistant" for role, _ in normalized):
                    skipped += 1
                    continue
                key = tuple(normalized)
                if key in seen:
                    continue
                seen.add(key)
                parts = []
                for role, content in normalized:
                    if role == "assistant":
                        parts.append(f"Ассистент: {content}{eos_token}\n")
                    else:
                        parts.append(f"{labels[role]}: {content}\n")
                texts.append("".join(parts))
                added += 1
        logger.info("%s: +%d, пропущено: %d", path.relative_to(data_dir), added, skipped)
    return texts


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    project_dir = Path(__file__).resolve().parents[1]
    parser.add_argument("--data-dir", type=Path, default=project_dir / "data", help="Directory with *.jsonl datasets (searched recursively).")
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent / "model", help="Where to save the trained model.")
    parser.add_argument("--base-model", default=DEFAULT_BASE_MODEL, help="Hugging Face model to start from.")
    parser.add_argument("--epochs", type=int, default=8, help="Use 1-2 for very large datasets (100k+ dialogues).")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=5e-5)
    parser.add_argument("--max-length", type=int, default=256, help="Maximum tokens per dialogue.")
    parser.add_argument("--warmup-steps", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def load_tokenizer(model_name: str) -> PreTrainedTokenizerBase:
    """Load the tokenizer and make sure it has distinct pad and eos tokens.

    pad must differ from eos, otherwise padding is masked out of the loss together
    with the end-of-answer token and the model never learns where to stop.
    """
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.eos_token is None:
        tokenizer.add_special_tokens({"eos_token": "</s>"})
    if tokenizer.pad_token is None:
        tokenizer.add_special_tokens({"pad_token": "<pad>"})
    return tokenizer


def build_dataset(texts: list[str], tokenizer: PreTrainedTokenizerBase, max_length: int, seed: int) -> Dataset:
    """Tokenize texts without padding; the data collator pads each batch dynamically."""
    dataset = Dataset.from_dict({"text": texts}).shuffle(seed=seed)
    return dataset.map(
        lambda batch: tokenizer(batch["text"], truncation=True, max_length=max_length),
        batched=True,
        remove_columns=["text"],
    )


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    args = parse_args()
    set_seed(args.seed)

    if args.epochs < 1 or args.batch_size < 1 or args.max_length < 2:
        logger.error("epochs and batch-size must be positive, and max-length must be at least 2")
        return 2

    use_cuda = torch.cuda.is_available()
    logger.info("Device: %s", "cuda" if use_cuda else "cpu")

    tokenizer = load_tokenizer(args.base_model)

    try:
        texts = load_dialogs(args.data_dir, tokenizer.eos_token)
    except FileNotFoundError as error:
        logger.error("%s", error)
        return 1
    if not texts:
        logger.error("No usable dialogues found in %s (expected .jsonl files with a 'messages' field).", args.data_dir)
        return 1
    logger.info("Total dialogues: %d\nExample:\n%s", len(texts), texts[0])

    model = AutoModelForCausalLM.from_pretrained(args.base_model)
    model.resize_token_embeddings(len(tokenizer))
    model.config.pad_token_id = tokenizer.pad_token_id

    dataset = build_dataset(texts, tokenizer, args.max_length, args.seed)
    trainer = Trainer(
        model=model,
        args=TrainingArguments(
            output_dir=str(args.output_dir / "checkpoints"),
            num_train_epochs=args.epochs,
            per_device_train_batch_size=args.batch_size,
            learning_rate=args.learning_rate,
            warmup_steps=args.warmup_steps,
            weight_decay=0.01,
            fp16=use_cuda,
            logging_steps=50,
            save_strategy="no",
            report_to="none",
        ),
        train_dataset=dataset,
        data_collator=DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False),
    )

    logger.info("\nStarting training...")
    trainer.train()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    logger.info("\nDone! Model saved to: %s", args.output_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
