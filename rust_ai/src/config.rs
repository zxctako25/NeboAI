use anyhow::{anyhow, Result};
use std::fs;
use std::path::Path;

pub struct Config {
    pub n_embd: usize,
    pub n_head: usize,
    pub n_layer: usize,
    pub n_positions: usize,
    pub vocab_size: usize,
    pub eps: f64,
}

impl Config {
    pub fn load(dir: &Path) -> Result<Self> {
        let path = dir.join("config.json");
        let v: serde_json::Value = serde_json::from_str(&fs::read_to_string(&path)?)?;
        let g = |k: &str| v.get(k).and_then(|x| x.as_u64()).map(|x| x as usize);
        let need = |k: &str| g(k).ok_or_else(|| anyhow!("в config.json нет поля {k}"));
        Ok(Self {
            n_embd: need("n_embd")?,
            n_head: need("n_head")?,
            n_layer: need("n_layer")?,
            vocab_size: need("vocab_size")?,
            n_positions: g("n_positions").or(g("n_ctx")).unwrap_or(1024),
            eps: v.get("layer_norm_epsilon").and_then(|x| x.as_f64()).unwrap_or(1e-5),
        })
    }
}
