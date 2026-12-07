use anyhow::Result;
use candle_core::Device;
use rugpt::{arg, encode_prompt, generate, load_model, Tok};
use std::io::{self, Write};
use std::path::Path;

fn main() -> Result<()> {
    let dir = arg("--model", "model_rust");
    let history_turns: usize = arg("--history", "3").parse()?;
    let max_new: usize = arg("--max-new", "128").parse()?;
    let temp: f32 = arg("--temp", "0.5").parse()?;

    println!("Загружаем обученную модель...");
    let dev = Device::cuda_if_available(0)?;
    let (model, _vm) = load_model(Path::new(&dir), &dev)?;
    let tok = Tok::load(Path::new(&dir))?;
    println!("Модель загружена на устройство: {}", if dev.is_cuda() { "cuda" } else { "cpu" });
    println!("Бот готов! Напиши что-нибудь (или 'exit' для выхода):\n");

    let mut history: Vec<(String, String)> = vec![];
    loop {
        print!("Ты: ");
        io::stdout().flush()?;
        let mut q = String::new();
        if io::stdin().read_line(&mut q)? == 0 {
            break;
        }
        let q = q.trim();
        if ["exit", "выход", "quit"].contains(&q.to_lowercase().as_str()) {
            println!("Пока!");
            break;
        }
        if q.is_empty() {
            continue;
        }
        let from = history.len().saturating_sub(history_turns);
        let mut ids = encode_prompt(&tok, &history[from..], q)?;
        let limit = model.cfg.n_positions.saturating_sub(max_new);
        if ids.len() > limit {
            ids = ids[ids.len() - limit..].to_vec();
        }
        let reply = generate(&model, &tok, ids, &dev, max_new, temp, 0.9, 1.1)?;
        println!("ИИ: {reply}\n");
        history.push((q.to_string(), reply));
    }
    Ok(())
}
