use anyhow::{bail, Result};
use candle_core::{Device, Tensor, D};
use candle_nn::{ops, AdamW, Optimizer, ParamsAdamW};
use rand::seq::SliceRandom;
use rugpt::{arg, load_dialogs, load_model, Tok};
use std::{fs, path::Path};

fn main() -> Result<()> {
    // Настройки (можно менять флагами: --epochs 3 --batch 2 ...)
    let data_dir = arg("--data", "data");        // папка с .jsonl (грузятся ВСЕ файлы)
    let base_dir = arg("--base", "base");        // папка с config.json, model.safetensors, tokenizer.json
    let out_dir = arg("--out", "model_rust");    // куда сохранить результат
    let epochs: usize = arg("--epochs", "8").parse()?;
    let bs: usize = arg("--batch", "4").parse()?;     // уменьши до 2, если не хватает видеопамяти
    let max_len: usize = arg("--max-len", "256").parse()?;
    let lr: f64 = arg("--lr", "5e-5").parse()?;
    let warmup: usize = arg("--warmup", "30").parse()?;

    let dev = Device::cuda_if_available(0)?;
    println!("Устройство: {}", if dev.is_cuda() { "cuda" } else { "cpu (будет очень медленно; собери с --features cuda)" });

    let base = Path::new(&base_dir);
    println!("Загружаю модель из {base_dir} ...");
    let (model, varmap) = load_model(base, &dev)?;
    let tok = Tok::load(base)?;

    println!("Читаю датасеты из {data_dir} ...");
    let mut data = load_dialogs(Path::new(&data_dir), &tok)?;
    for s in data.iter_mut() {
        s.ids.truncate(max_len.min(model.cfg.n_positions));
        s.train.truncate(max_len.min(model.cfg.n_positions));
    }
    data.retain(|s| s.ids.len() >= 2 && s.train.iter().skip(1).any(|&x| x));
    if data.is_empty() {
        bail!("нет данных для обучения: в {data_dir} не найдено .jsonl с полем 'messages'");
    }
    println!("Всего диалогов: {}", data.len());

    let steps_per_epoch = (data.len() + bs - 1) / bs;
    let total = steps_per_epoch * epochs;
    let mut opt = AdamW::new(varmap.all_vars(), ParamsAdamW { lr, ..Default::default() })?;
    let mut rng = rand::thread_rng();
    let mut step = 0usize;
    let mut run_loss = 0f32;

    println!("\nЗапуск обучения: {epochs} эпох, {total} шагов");
    for ep in 0..epochs {
        data.shuffle(&mut rng);
        for chunk in data.chunks(bs) {
            let l = chunk.iter().map(|s| s.ids.len()).max().unwrap();
            let (mut inp, mut tgt, mut msk): (Vec<u32>, Vec<u32>, Vec<f32>) = (vec![], vec![], vec![]);
            for s in chunk {
                for j in 0..(l - 1) {
                    inp.push(s.ids.get(j).copied().unwrap_or(tok.eos));
                    tgt.push(s.ids.get(j + 1).copied().unwrap_or(tok.eos));
                    let m = j + 1 < s.ids.len() && s.train[j + 1];
                    msk.push(if m { 1.0 } else { 0.0 });
                }
            }
            let n = chunk.len() * (l - 1);
            let denom = msk.iter().sum::<f32>().max(1.0) as f64;
            let inp = Tensor::from_vec(inp, (chunk.len(), l - 1), &dev)?;
            let tgt = Tensor::from_vec(tgt, n, &dev)?;
            let msk = Tensor::from_vec(msk, n, &dev)?;

            let logits = model.forward(&inp, false)?;
            let v = logits.dim(D::Minus1)?;
            let lp = ops::log_softmax(&logits.reshape((n, v))?, D::Minus1)?;
            let nll = lp.gather(&tgt.unsqueeze(1)?, 1)?.squeeze(1)?.neg()?;
            let loss = (&nll * &msk)?.sum_all()?.affine(1.0 / denom, 0.0)?;

            // lr: прогрев, затем линейное снижение до нуля
            let cur = if step < warmup {
                lr * (step + 1) as f64 / warmup as f64
            } else {
                lr * (1.0 - (step - warmup) as f64 / (total - warmup).max(1) as f64).max(0.0)
            };
            opt.set_learning_rate(cur);
            opt.backward_step(&loss)?;

            step += 1;
            run_loss += loss.to_scalar::<f32>()?;
            if step % 25 == 0 {
                println!("шаг {step}/{total}  эпоха {}  loss {:.4}", ep + 1, run_loss / 25.0);
                run_loss = 0.0;
            }
        }
        // сохраняем после каждой эпохи, чтобы можно было прервать
        fs::create_dir_all(&out_dir)?;
        varmap.save(Path::new(&out_dir).join("model.safetensors"))?;
        fs::copy(base.join("config.json"), Path::new(&out_dir).join("config.json"))?;
        fs::copy(base.join("tokenizer.json"), Path::new(&out_dir).join("tokenizer.json"))?;
        println!("Эпоха {} готова, модель сохранена в {out_dir}", ep + 1);
    }
    println!("\nГотово! Модель сохранена в: {out_dir}");
    Ok(())
}
