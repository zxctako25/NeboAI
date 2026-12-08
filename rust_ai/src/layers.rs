use anyhow::Result;
use candle_core::{Tensor, D};
use candle_nn::{Init, VarBuilder};

pub struct LayerNorm {
    w: Tensor,
    b: Tensor,
    eps: f64,
}

impl LayerNorm {
    pub fn new(vb: &VarBuilder, size: usize, eps: f64) -> Result<Self> {
        Ok(Self {
            w: vb.get_with_hints(size, "weight", Init::Const(1.0))?,
            b: vb.get_with_hints(size, "bias", Init::Const(0.0))?,
            eps,
        })
    }

    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let mean = x.mean_keepdim(D::Minus1)?;
        let xc = x.broadcast_sub(&mean)?;
        let var = xc.sqr()?.mean_keepdim(D::Minus1)?;
        let inv = var.affine(1.0, self.eps)?.sqrt()?;
        Ok(xc.broadcast_div(&inv)?.broadcast_mul(&self.w)?.broadcast_add(&self.b)?)
    }
}

pub struct Conv1D {
    w: Tensor,
    b: Tensor,
}

impl Conv1D {
    pub fn new(vb: &VarBuilder, input: usize, output: usize) -> Result<Self> {
        Ok(Self {
            w: vb.get_with_hints((input, output), "weight", Init::Const(0.0))?,
            b: vb.get_with_hints(output, "bias", Init::Const(0.0))?,
        })
    }

    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let (b, t, i) = x.dims3()?;
        let o = self.w.dim(1)?;
        Ok(x.contiguous()?
            .reshape((b * t, i))?
            .matmul(&self.w)?
            .broadcast_add(&self.b)?
            .reshape((b, t, o))?)
    }
}
