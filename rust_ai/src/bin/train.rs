use anyhow::Result;
use candle_core::Device;
use candle_nn::VarMap;
use rugpt::{load_model, Args, DatasetLoader, Tok, TrainConfig, Trainer};
use std::{fs, path::Path};

fn save_checkpoint(varmap: &VarMap, base: &Path, out: &Path) -> Result<()> {
    fs::create_dir_all(out)?;
    varmap.save(out.join("model.safetensors"))?;
    fs::copy(base.join("config.json"), out.join("config.json"))?;
    fs::copy(base.join("tokenizer.json"), out.join("tokenizer.json"))?;
    Ok(())
}

fn main() -> Result<()> {
    let args = Args::from_env();
    let data_dir = args.get("--data", "data");
    let base_dir = args.get("--base", "base");
    let out_dir = args.get("--out", "model_rust");
    let cfg = TrainConfig {
        epochs: args.parse("--epochs", "8")?,
        batch_size: args.parse("--batch", "4")?,
        max_len: args.parse("--max-len", "256")?,
        lr: args.parse("--lr", "5e-5")?,
        warmup: args.parse("--warmup", "30")?,
    };

    let dev = Device::cuda_if_available(0)?;
    println!(
        "Устройство: {}",
        if dev.is_cuda() { "cuda" } else { "cpu (будет очень медленно; собери с --features cuda)" }
    );

    let base = Path::new(&base_dir);
    let out = Path::new(&out_dir);
    println!("Загружаю модель из {base_dir} ...");
    let (model, varmap) = load_model(base, &dev)?;
    let tok = Tok::load(base)?;

    println!("Читаю датасеты из {data_dir} ...");
    let data = DatasetLoader::new(&data_dir).load(&tok)?;

    let trainer = Trainer::new(&model, &varmap, &tok, &dev, cfg);
    trainer.fit(data, |epoch| {
        save_checkpoint(&varmap, base, out)?;
        println!("Эпоха {epoch} готова, модель сохранена в {out_dir}");
        Ok(())
    })?;
    println!("\nГотово! Модель сохранена в: {out_dir}");
    Ok(())
}
