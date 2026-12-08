use anyhow::Result;
use candle_core::Device;
use rugpt::{load_model, Args, Conversation, DialogEncoder, Generator, SamplingParams, Tok};
use std::io::{self, Write};
use std::path::{Path, PathBuf};

fn main() -> Result<()> {
    let args = Args::from_env();
    let default_model = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("model_rust");
    let dir = args.get("--model", default_model.to_string_lossy().as_ref());
    let params = SamplingParams {
        max_new: args.parse("--max-new", "128")?,
        temperature: args.parse("--temp", "0.5")?,
        ..SamplingParams::default()
    };
    let mut conversation = Conversation::new(args.parse("--history", "3")?);

    println!("Загружаем обученную модель...");
    let dev = Device::cuda_if_available(0)?;
    let (model, _varmap) = load_model(Path::new(&dir), &dev)?;
    let tok = Tok::load(Path::new(&dir))?;
    println!(
        "Модель загружена на устройство: {}",
        if dev.is_cuda() { "cuda" } else { "cpu" }
    );
    println!("Бот готов! Напиши что-нибудь (или 'exit' для выхода):\n");

    let encoder = DialogEncoder::new(&tok);
    let generator = Generator::new(&model, &tok, &dev, params);

    loop {
        print!("Ты: ");
        io::stdout().flush()?;
        let mut line = String::new();
        if io::stdin().read_line(&mut line)? == 0 {
            break;
        }
        let question = line.trim();
        if ["exit", "выход", "quit"].contains(&question.to_lowercase().as_str()) {
            println!("Пока!");
            break;
        }
        if question.is_empty() {
            continue;
        }
        let prompt = encoder.encode_prompt(conversation.recent(), question)?;
        let reply = generator.reply(prompt)?;
        println!("ИИ: {reply}\n");
        conversation.add(question.to_string(), reply);
    }
    Ok(())
}
