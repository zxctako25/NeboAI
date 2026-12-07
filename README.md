# NeboAI

A tiny **test** Russian-language chatbot, built for learning and experiments.

> **Please note:** NeboAI is a very small, early-stage test project. It is not smart yet.
> It knows how to answer simple things (greetings, small talk, a few basic facts) and it will often
> make mistakes or answer nonsense on anything else. Don't use it for anything important.
> It may be developed further in the future.

## What is it?

NeboAI is a small test ai. The goal of the project is to learn how language models
are trained and run, not to build something production-ready.

There are two versions of the code:

- **Python** (PyTorch + Transformers): the main, working version.
- **Rust** ([candle](https://github.com/huggingface/candle)): an experimental port. It may contain bugs or fail to build.

## What it can do (for now)

- Say hello and have a very short small talk
- Answer a few simple questions it saw in training (capitals, basic math, simple facts)
- Reply in Russian

What it can't do: reason, answer unfamiliar questions reliably, or hold a long conversation.

## Project structure

```
NeboAI/
├── data/              # put your .jsonl datasets here
├── train.py           # train the model
├── predict.py         # chat with the trained model
└── rust_ai/           # experimental Rust version
```

## Quick start (Python)

```bash
pip install torch transformers datasets

# 1. put .jsonl files into ./data  (all of them in the folder are used)
# 2. train
python train.py
# 3. chat
python predict.py
```

## Dataset format

One JSON object per line:

```json
{"messages": [
  {"role": "user", "content": "Привет"},
  {"role": "assistant", "content": "Привет! Чем могу помочь?"}
]}
```

Roles: `system`, `user`, `assistant`. Extra fields are ignored. Lines without `messages` are skipped.

## Rust version (experimental)

```bash
python rust_ai/prepare_base.py
cd rust_ai
cargo run --release --features cuda --bin train
cargo run --release --features cuda --bin chat
```

Needs the Rust toolchain, a C++ build toolchain and the CUDA Toolkit for GPU training.
This version is untested and may need fixes.

## Plans (maybe)

- Bigger and cleaner dataset
- A larger base model
- Better answers and an evaluation script

No promises, this is a hobby project.

## License

MIT