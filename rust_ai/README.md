# ИИ на Rust (candle)

Папки рядом с Cargo.toml: `data/` (все .jsonl), `base/` (создаётся prepare_base.py).

1. `py prepare_base.py`                       — один раз, создаёт base/
2. `cargo run --release --features cuda --bin train`   — обучение (читает ВСЕ .jsonl из data/)
3. `cargo run --release --features cuda --bin chat`    — чат с обученной моделью (папка model_rust/)

Флаги train: --data data --base base --out model_rust --epochs 8 --batch 4 --max-len 256 --lr 5e-5
Флаги chat:  --model model_rust --temp 0.5 --max-new 128 --history 3
Если в консоли каракули вместо русских букв: `chcp 65001`.
