use anyhow::{bail, Result};
use candle_core::{DType, Device};
use candle_nn::VarMap;
use std::path::Path;

pub fn load_pretrained(varmap: &VarMap, path: &Path, dev: &Device) -> Result<()> {
    let weights = candle_core::safetensors::load(path, dev)?;
    let data = varmap.data().lock().unwrap();
    let mut loaded = 0usize;
    for (name, tensor) in weights {
        let key = name.strip_prefix("transformer.").unwrap_or(&name).to_string();
        if let Some(var) = data.get(&key) {
            var.set(&tensor.to_dtype(DType::F32)?)?;
            loaded += 1;
        }
    }
    if loaded != data.len() {
        bail!(
            "из {} загружено {loaded} тензоров, а модели нужно {}. Проверь, что это rugpt3small (GPT-2).",
            path.display(),
            data.len()
        );
    }
    Ok(())
}
