use anyhow::{anyhow, Result};
use std::path::Path;
use tokenizers::Tokenizer;

pub struct Tok {
    tk: Tokenizer,
    pub eos: u32,
}

impl Tok {
    pub fn load(dir: &Path) -> Result<Self> {
        let tk = Tokenizer::from_file(dir.join("tokenizer.json")).map_err(|e| anyhow!(e.to_string()))?;
        let eos = tk
            .token_to_id("</s>")
            .or_else(|| tk.token_to_id("<|endoftext|>"))
            .ok_or_else(|| anyhow!("в tokenizer.json не найден токен конца текста (</s>)"))?;
        Ok(Self { tk, eos })
    }

    pub fn enc(&self, s: &str) -> Result<Vec<u32>> {
        let e = self.tk.encode(s, false).map_err(|e| anyhow!(e.to_string()))?;
        Ok(e.get_ids().to_vec())
    }

    pub fn dec(&self, ids: &[u32]) -> Result<String> {
        self.tk.decode(ids, true).map_err(|e| anyhow!(e.to_string()))
    }
}
