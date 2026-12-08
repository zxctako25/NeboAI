use crate::attention::Attention;
use crate::config::Config;
use crate::layers::{Conv1D, LayerNorm};
use anyhow::Result;
use candle_core::Tensor;
use candle_nn::VarBuilder;

pub struct Mlp {
    fc: Conv1D,
    proj: Conv1D,
}

impl Mlp {
    pub fn new(vb: &VarBuilder, cfg: &Config) -> Result<Self> {
        let c = cfg.n_embd;
        Ok(Self {
            fc: Conv1D::new(&vb.pp("c_fc"), c, 4 * c)?,
            proj: Conv1D::new(&vb.pp("c_proj"), 4 * c, c)?,
        })
    }

    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        self.proj.forward(&self.fc.forward(x)?.gelu()?)
    }
}

pub struct Block {
    ln1: LayerNorm,
    attn: Attention,
    ln2: LayerNorm,
    mlp: Mlp,
}

impl Block {
    pub fn new(vb: &VarBuilder, cfg: &Config) -> Result<Self> {
        Ok(Self {
            ln1: LayerNorm::new(&vb.pp("ln_1"), cfg.n_embd, cfg.eps)?,
            attn: Attention::new(&vb.pp("attn"), cfg)?,
            ln2: LayerNorm::new(&vb.pp("ln_2"), cfg.n_embd, cfg.eps)?,
            mlp: Mlp::new(&vb.pp("mlp"), cfg)?,
        })
    }

    pub fn forward(&self, x: &Tensor, mask: &Tensor) -> Result<Tensor> {
        let x = (x + self.attn.forward(&self.ln1.forward(x)?, mask)?)?;
        let m = self.mlp.forward(&self.ln2.forward(&x)?)?;
        Ok((x + m)?)
    }
}
