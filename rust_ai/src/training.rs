use crate::dialog::Seq;
use crate::model::Gpt2;
use crate::tokenizer::Tok;
use anyhow::{bail, Result};
use candle_core::{Device, Tensor, D};
use candle_nn::{ops, AdamW, Optimizer, ParamsAdamW, VarMap};
use rand::seq::SliceRandom;

#[derive(Clone, Debug)]
pub struct TrainConfig {
    pub epochs: usize,
    pub batch_size: usize,
    pub max_len: usize,
    pub lr: f64,
    pub warmup: usize,
}

pub struct LrSchedule {
    base: f64,
    warmup: usize,
    total: usize,
}

impl LrSchedule {
    pub fn new(base: f64, warmup: usize, total: usize) -> Self {
        Self { base, warmup, total }
    }

    pub fn at(&self, step: usize) -> f64 {
        if step < self.warmup {
            self.base * (step + 1) as f64 / self.warmup as f64
        } else {
            let left = (self.total - self.warmup).max(1) as f64;
            self.base * (1.0 - (step - self.warmup) as f64 / left).max(0.0)
        }
    }
}

pub struct Batch {
    pub input: Tensor,
    pub target: Tensor,
    pub mask: Tensor,
    pub denom: f64,
}

impl Batch {
    pub fn from_seqs(seqs: &[Seq], eos: u32, dev: &Device) -> Result<Self> {
        let l = seqs.iter().map(|s| s.ids.len()).max().unwrap_or(2);
        let (mut inp, mut tgt, mut msk): (Vec<u32>, Vec<u32>, Vec<f32>) = (vec![], vec![], vec![]);
        for s in seqs {
            for j in 0..(l - 1) {
                inp.push(s.ids.get(j).copied().unwrap_or(eos));
                tgt.push(s.ids.get(j + 1).copied().unwrap_or(eos));
                let counts = j + 1 < s.ids.len() && s.train[j + 1];
                msk.push(if counts { 1.0 } else { 0.0 });
            }
        }
        let n = seqs.len() * (l - 1);
        let denom = msk.iter().sum::<f32>().max(1.0) as f64;
        Ok(Self {
            input: Tensor::from_vec(inp, (seqs.len(), l - 1), dev)?,
            target: Tensor::from_vec(tgt, n, dev)?,
            mask: Tensor::from_vec(msk, n, dev)?,
            denom,
        })
    }
}

pub struct Trainer<'a> {
    model: &'a Gpt2,
    varmap: &'a VarMap,
    tok: &'a Tok,
    dev: &'a Device,
    cfg: TrainConfig,
}

impl<'a> Trainer<'a> {
    pub fn new(model: &'a Gpt2, varmap: &'a VarMap, tok: &'a Tok, dev: &'a Device, cfg: TrainConfig) -> Self {
        Self { model, varmap, tok, dev, cfg }
    }

    fn prepare(&self, data: &mut Vec<Seq>) {
        let limit = self.cfg.max_len.min(self.model.cfg.n_positions);
        for s in data.iter_mut() {
            s.ids.truncate(limit);
            s.train.truncate(limit);
        }
        data.retain(|s| s.ids.len() >= 2 && s.train.iter().skip(1).any(|&x| x));
    }

    fn loss(&self, batch: &Batch) -> Result<Tensor> {
        let logits = self.model.forward(&batch.input, false)?;
        let v = logits.dim(D::Minus1)?;
        let n = batch.target.dim(0)?;
        let log_probs = ops::log_softmax(&logits.reshape((n, v))?, D::Minus1)?;
        let nll = log_probs.gather(&batch.target.unsqueeze(1)?, 1)?.squeeze(1)?.neg()?;
        Ok((&nll * &batch.mask)?.sum_all()?.affine(1.0 / batch.denom, 0.0)?)
    }

    pub fn fit(&self, mut data: Vec<Seq>, mut on_epoch_end: impl FnMut(usize) -> Result<()>) -> Result<()> {
        self.prepare(&mut data);
        if data.is_empty() {
            bail!("нет данных для обучения: не найдено диалогов с ответами ассистента");
        }
        println!("Всего диалогов: {}", data.len());

        let bs = self.cfg.batch_size;
        let total = ((data.len() + bs - 1) / bs) * self.cfg.epochs;
        let schedule = LrSchedule::new(self.cfg.lr, self.cfg.warmup, total);
        let params = ParamsAdamW { lr: self.cfg.lr, ..Default::default() };
        let mut opt = AdamW::new(self.varmap.all_vars(), params)?;
        let mut rng = rand::thread_rng();
        let (mut step, mut run_loss) = (0usize, 0f32);

        println!("\nЗапуск обучения: {} эпох, {total} шагов", self.cfg.epochs);
        for epoch in 0..self.cfg.epochs {
            data.shuffle(&mut rng);
            for chunk in data.chunks(bs) {
                let batch = Batch::from_seqs(chunk, self.tok.eos, self.dev)?;
                let loss = self.loss(&batch)?;
                opt.set_learning_rate(schedule.at(step));
                opt.backward_step(&loss)?;

                step += 1;
                run_loss += loss.to_scalar::<f32>()?;
                if step % 25 == 0 {
                    println!("шаг {step}/{total}  эпоха {}  loss {:.4}", epoch + 1, run_loss / 25.0);
                    run_loss = 0.0;
                }
            }
            on_epoch_end(epoch + 1)?;
        }
        Ok(())
    }
}
