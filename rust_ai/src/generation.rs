use crate::dialog::STOP_SEQUENCES;
use crate::model::Gpt2;
use crate::tokenizer::Tok;
use anyhow::Result;
use candle_core::{DType, Device, Tensor};
use rand::rngs::ThreadRng;
use rand::Rng;
use std::collections::HashSet;

#[derive(Clone, Copy, Debug)]
pub struct SamplingParams {
    pub max_new: usize,
    pub temperature: f32,
    pub top_p: f32,
    pub repetition_penalty: f32,
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self { max_new: 128, temperature: 0.5, top_p: 0.9, repetition_penalty: 1.1 }
    }
}

pub struct Sampler {
    params: SamplingParams,
    rng: ThreadRng,
}

impl Sampler {
    pub fn new(params: SamplingParams) -> Self {
        Self { params, rng: rand::thread_rng() }
    }

    fn penalize(&self, logits: &mut [f32], generated: &[u32]) {
        let unique: HashSet<u32> = generated.iter().cloned().collect();
        for t in unique {
            let x = &mut logits[t as usize];
            *x = if *x > 0.0 { *x / self.params.repetition_penalty } else { *x * self.params.repetition_penalty };
        }
    }

    fn nucleus(&mut self, logits: &[f32]) -> u32 {
        let maxv = logits.iter().cloned().fold(f32::MIN, f32::max);
        let mut p: Vec<(usize, f32)> = logits
            .iter()
            .enumerate()
            .map(|(i, &x)| (i, ((x - maxv) / self.params.temperature).exp()))
            .collect();
        let sum: f32 = p.iter().map(|x| x.1).sum();
        p.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));

        let mut keep: Vec<(usize, f32)> = vec![];
        let mut cum = 0f32;
        for (i, w) in p {
            let pr = w / sum;
            keep.push((i, pr));
            cum += pr;
            if cum >= self.params.top_p {
                break;
            }
        }
        let total: f32 = keep.iter().map(|x| x.1).sum();
        let mut r = self.rng.gen::<f32>() * total;
        for (i, pr) in &keep {
            r -= pr;
            if r <= 0.0 {
                return *i as u32;
            }
        }
        keep.last().map(|x| x.0 as u32).unwrap_or(0)
    }

    pub fn pick(&mut self, logits: &mut [f32], generated: &[u32]) -> u32 {
        self.penalize(logits, generated);
        self.nucleus(logits)
    }
}

pub struct Generator<'a> {
    model: &'a Gpt2,
    tok: &'a Tok,
    device: &'a Device,
    params: SamplingParams,
}

impl<'a> Generator<'a> {
    pub fn new(model: &'a Gpt2, tok: &'a Tok, device: &'a Device, params: SamplingParams) -> Self {
        Self { model, tok, device, params }
    }

    fn next_logits(&self, ids: &[u32]) -> Result<Vec<f32>> {
        let start = ids.len().saturating_sub(self.model.cfg.n_positions);
        let inp = Tensor::new(&ids[start..], self.device)?.unsqueeze(0)?;
        let logits = self.model.forward(&inp, true)?.squeeze(0)?.squeeze(0)?;
        Ok(logits.to_dtype(DType::F32)?.to_vec1()?)
    }

    fn clean(mut text: String) -> String {
        for stop in STOP_SEQUENCES {
            if let Some(i) = text.find(stop) {
                text.truncate(i);
            }
        }
        text.trim().to_string()
    }

    pub fn reply(&self, mut ids: Vec<u32>) -> Result<String> {
        let limit = self.model.cfg.n_positions.saturating_sub(self.params.max_new);
        if ids.len() > limit {
            ids = ids[ids.len() - limit..].to_vec();
        }
        let mut sampler = Sampler::new(self.params);
        let mut out: Vec<u32> = vec![];
        for _ in 0..self.params.max_new {
            let mut logits = self.next_logits(&ids)?;
            let next = sampler.pick(&mut logits, &out);
            if next == self.tok.eos {
                break;
            }
            out.push(next);
            ids.push(next);
        }
        Ok(Self::clean(self.tok.dec(&out)?))
    }
}
