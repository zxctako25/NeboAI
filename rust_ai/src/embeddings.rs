use crate::config::Config;
use anyhow::Result;
use candle_core::Tensor;
use candle_nn::{Init, VarBuilder};

pub struct Embeddings {
    wte: Tensor,
    wpe: Tensor,
    n_embd: usize,
}

impl Embeddings {
    pub fn new(vb: &VarBuilder, cfg: &Config) -> Result<Self> {
        Ok(Self {
            wte: vb.get_with_hints((cfg.vocab_size, cfg.n_embd), "wte.weight", Init::Const(0.0))?,
            wpe: vb.get_with_hints((cfg.n_positions, cfg.n_embd), "wpe.weight", Init::Const(0.0))?,
            n_embd: cfg.n_embd,
        })
    }

    pub fn embed(&self, ids: &Tensor) -> Result<Tensor> {
        let (b, t) = ids.dims2()?;
        let tok = self
            .wte
            .index_select(&ids.flatten_all()?, 0)?
            .reshape((b, t, self.n_embd))?;
        let pos = Tensor::arange(0u32, t as u32, ids.device())?;
        let pe = self.wpe.index_select(&pos, 0)?;
        Ok(tok.broadcast_add(&pe)?)
    }

    pub fn project(&self, x: &Tensor) -> Result<Tensor> {
        let (b, t, c) = x.dims3()?;
        let v = self.wte.dim(0)?;
        let logits = x
            .contiguous()?
            .reshape((b * t, c))?
            .matmul(&self.wte.t()?.contiguous()?)?;
        Ok(logits.reshape((b, t, v))?)
    }
}
