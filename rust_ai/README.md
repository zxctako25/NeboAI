# ИИ на Rust (candle)

Датасеты для Python и Rust хранятся вместе в `../data/` (все .jsonl). Базовая модель хранится в `base/` рядом с Cargo.toml.

1. `py prepare_base.py`                       — один раз, создаёт base/
2. `cargo run --release --bin train`   — обучение (читает ВСЕ .jsonl из ../data/)
3. `cargo run --release --bin chat`    — чат с обученной моделью (папка model_rust/)

Добавь `--features cuda` к командам Cargo, если установлены CUDA Toolkit и совместимые драйверы.

Флаги train: --data ../data --base base --out model_rust --epochs 8 --batch 4 --max-len 256 --lr 5e-5
Флаги chat:  --model model_rust --temp 0.5 --max-new 128 --history 3
Если в консоли каракули вместо русских букв: `chcp 65001`.
