use crate::block::Block;
use crate::config::Config;
use crate::embeddings::Embeddings;
use crate::layers::LayerNorm;
use crate::weights::load_pretrained;
use anyhow::Result;
use candle_core::{DType, Device, Tensor};
use candle_nn::{VarBuilder, VarMap};
use std::path::Path;

pub struct Gpt2 {
    embeddings: Embeddings,
    blocks: Vec<Block>,
    ln_f: LayerNorm,
    pub cfg: Config,
}

fn causal_mask(t: usize, dev: &Device) -> Result<Tensor> {
    let mut data = vec![0f32; t * t];
    for i in 0..t {
        for j in (i + 1)..t {
            data[i * t + j] = -1e9;
        }
    }
    Ok(Tensor::from_vec(data, (t, t), dev)?)
}

impl Gpt2 {
    fn build(vb: &VarBuilder, cfg: Config) -> Result<Self> {
        let mut blocks = Vec::with_capacity(cfg.n_layer);
        for i in 0..cfg.n_layer {
            blocks.push(Block::new(&vb.pp(format!("h.{i}")), &cfg)?);
        }
        Ok(Self {
            embeddings: Embeddings::new(vb, &cfg)?,
            ln_f: LayerNorm::new(&vb.pp("ln_f"), cfg.n_embd, cfg.eps)?,
            blocks,
            cfg,
        })
    }

    pub fn forward(&self, ids: &Tensor, last_only: bool) -> Result<Tensor> {
        let mut x = self.embeddings.embed(ids)?;
        let t = x.dim(1)?;
        let mask = causal_mask(t, ids.device())?;
        for block in &self.blocks {
            x = block.forward(&x, &mask)?;
        }
        let mut x = self.ln_f.forward(&x)?;
        if last_only {
            x = x.narrow(1, t - 1, 1)?;
        }
        self.embeddings.project(&x)
    }
}

pub fn load_model(dir: &Path, dev: &Device) -> Result<(Gpt2, VarMap)> {
    let cfg = Config::load(dir)?;
    let varmap = VarMap::new();
    let vb = VarBuilder::from_varmap(&varmap, DType::F32, dev);
    let model = Gpt2::build(&vb, cfg)?;
    load_pretrained(&varmap, &dir.join("model.safetensors"), dev)?;
    Ok((model, varmap))
}
