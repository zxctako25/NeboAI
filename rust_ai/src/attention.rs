use crate::config::Config;
use crate::layers::Conv1D;
use anyhow::Result;
use candle_core::{Tensor, D};
use candle_nn::{ops, VarBuilder};

pub struct Attention {
    qkv: Conv1D,
    proj: Conv1D,
    n_head: usize,
}

impl Attention {
    pub fn new(vb: &VarBuilder, cfg: &Config) -> Result<Self> {
        let c = cfg.n_embd;
        Ok(Self {
            qkv: Conv1D::new(&vb.pp("c_attn"), c, 3 * c)?,
            proj: Conv1D::new(&vb.pp("c_proj"), c, c)?,
            n_head: cfg.n_head,
        })
    }

    fn split_heads(&self, x: &Tensor) -> Result<Tensor> {
        let (b, t, c) = x.dims3()?;
        Ok(x.contiguous()?
            .reshape((b, t, self.n_head, c / self.n_head))?
            .transpose(1, 2)?
            .contiguous()?)
    }

    pub fn forward(&self, h: &Tensor, mask: &Tensor) -> Result<Tensor> {
        let (b, t, c) = h.dims3()?;
        let dh = c / self.n_head;
        let parts = self.qkv.forward(h)?.chunk(3, D::Minus1)?;
        let (q, k, v) = (
            self.split_heads(&parts[0])?,
            self.split_heads(&parts[1])?,
            self.split_heads(&parts[2])?,
        );
        let scores = q
            .matmul(&k.transpose(2, 3)?.contiguous()?)?
            .affine(1.0 / (dh as f64).sqrt(), 0.0)?
            .broadcast_add(mask)?;
        let att = ops::softmax(&scores, D::Minus1)?;
        let y = att.matmul(&v)?.transpose(1, 2)?.contiguous()?.reshape((b, t, c))?;
        self.proj.forward(&y)
    }
}
