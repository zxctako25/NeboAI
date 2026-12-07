//! Русская GPT-2 (rugpt3small) на Rust + candle: модель, токенизация диалогов, загрузка данных, генерация.
use anyhow::{anyhow, bail, Result};
use candle_core::{DType, Device, Tensor, D};
use candle_nn::{ops, Init, VarBuilder, VarMap};
use rand::Rng;
use std::collections::HashSet;
use std::fs::{self, File};
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use tokenizers::Tokenizer;

/// Значение аргумента командной строки: `--name value`, иначе default.
pub fn arg(name: &str, default: &str) -> String {
    let a: Vec<String> = std::env::args().collect();
    a.iter()
        .position(|x| x == name)
        .and_then(|i| a.get(i + 1))
        .cloned()
        .unwrap_or_else(|| default.to_string())
}

// ------------------------------------------------------------------ конфиг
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

// ------------------------------------------------------------------ слои
struct LayerNorm {
    w: Tensor,
    b: Tensor,
    eps: f64,
}

impl LayerNorm {
    fn new(vb: &VarBuilder, c: usize, eps: f64) -> Result<Self> {
        Ok(Self {
            w: vb.get_with_hints(c, "weight", Init::Const(1.0))?,
            b: vb.get_with_hints(c, "bias", Init::Const(0.0))?,
            eps,
        })
    }
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let mean = x.mean_keepdim(D::Minus1)?;
        let xc = x.broadcast_sub(&mean)?;
        let var = xc.sqr()?.mean_keepdim(D::Minus1)?;
        let inv = var.affine(1.0, self.eps)?.sqrt()?;
        Ok(xc.broadcast_div(&inv)?.broadcast_mul(&self.w)?.broadcast_add(&self.b)?)
    }
}

/// "Conv1D" из GPT-2: вес лежит как [вход, выход].
struct Conv1D {
    w: Tensor,
    b: Tensor,
}

impl Conv1D {
    fn new(vb: &VarBuilder, i: usize, o: usize) -> Result<Self> {
        Ok(Self {
            w: vb.get_with_hints((i, o), "weight", Init::Const(0.0))?,
            b: vb.get_with_hints(o, "bias", Init::Const(0.0))?,
        })
    }
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let (b, t, i) = x.dims3()?;
        let o = self.w.dim(1)?;
        Ok(x.contiguous()?
            .reshape((b * t, i))?
            .matmul(&self.w)?
            .broadcast_add(&self.b)?
            .reshape((b, t, o))?)
    }
}

struct Block {
    ln1: LayerNorm,
    qkv: Conv1D,
    proj: Conv1D,
    ln2: LayerNorm,
    fc: Conv1D,
    mproj: Conv1D,
    n_head: usize,
}

impl Block {
    fn new(vb: &VarBuilder, cfg: &Config) -> Result<Self> {
        let c = cfg.n_embd;
        Ok(Self {
            ln1: LayerNorm::new(&vb.pp("ln_1"), c, cfg.eps)?,
            qkv: Conv1D::new(&vb.pp("attn.c_attn"), c, 3 * c)?,
            proj: Conv1D::new(&vb.pp("attn.c_proj"), c, c)?,
            ln2: LayerNorm::new(&vb.pp("ln_2"), c, cfg.eps)?,
            fc: Conv1D::new(&vb.pp("mlp.c_fc"), c, 4 * c)?,
            mproj: Conv1D::new(&vb.pp("mlp.c_proj"), 4 * c, c)?,
            n_head: cfg.n_head,
        })
    }

    fn forward(&self, x: &Tensor, mask: &Tensor) -> Result<Tensor> {
        let h = self.ln1.forward(x)?;
        let (b, t, c) = h.dims3()?;
        let dh = c / self.n_head;
        let parts = self.qkv.forward(&h)?.chunk(3, D::Minus1)?;
        let split = |p: &Tensor| -> Result<Tensor> {
            Ok(p.contiguous()?
                .reshape((b, t, self.n_head, dh))?
                .transpose(1, 2)?
                .contiguous()?)
        };
        let (q, k, v) = (split(&parts[0])?, split(&parts[1])?, split(&parts[2])?);
        let scores = q
            .matmul(&k.transpose(2, 3)?.contiguous()?)?
            .affine(1.0 / (dh as f64).sqrt(), 0.0)?
            .broadcast_add(mask)?;
        let att = ops::softmax(&scores, D::Minus1)?;
        let y = att.matmul(&v)?.transpose(1, 2)?.contiguous()?.reshape((b, t, c))?;
        let x = (x + self.proj.forward(&y)?)?;
        let h2 = self.ln2.forward(&x)?;
        let m = self.mproj.forward(&self.fc.forward(&h2)?.gelu()?)?;
        Ok((x + m)?)
    }
}

// ------------------------------------------------------------------ модель
pub struct Gpt2 {
    wte: Tensor,
    wpe: Tensor,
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
        let c = cfg.n_embd;
        let mut blocks = Vec::new();
        for i in 0..cfg.n_layer {
            blocks.push(Block::new(&vb.pp(format!("h.{i}")), &cfg)?);
        }
        Ok(Self {
            wte: vb.get_with_hints((cfg.vocab_size, c), "wte.weight", Init::Const(0.0))?,
            wpe: vb.get_with_hints((cfg.n_positions, c), "wpe.weight", Init::Const(0.0))?,
            ln_f: LayerNorm::new(&vb.pp("ln_f"), c, cfg.eps)?,
            blocks,
            cfg,
        })
    }

    /// ids: [B, T] (u32). Возвращает логиты [B, T, V] или [B, 1, V], если last_only.
    pub fn forward(&self, ids: &Tensor, last_only: bool) -> Result<Tensor> {
        let (b, t) = ids.dims2()?;
        let dev = ids.device();
        let tok = self
            .wte
            .index_select(&ids.flatten_all()?, 0)?
            .reshape((b, t, self.cfg.n_embd))?;
        let pos = Tensor::arange(0u32, t as u32, dev)?;
        let pe = self.wpe.index_select(&pos, 0)?;
        let mut x = tok.broadcast_add(&pe)?;
        let mask = causal_mask(t, dev)?;
        for blk in &self.blocks {
            x = blk.forward(&x, &mask)?;
        }
        let mut x = self.ln_f.forward(&x)?;
        if last_only {
            x = x.narrow(1, t - 1, 1)?;
        }
        let (b2, t2, c) = x.dims3()?;
        let v = self.wte.dim(0)?;
        // lm_head связан (tied) с wte
        let logits = x
            .contiguous()?
            .reshape((b2 * t2, c))?
            .matmul(&self.wte.t()?.contiguous()?)?;
        Ok(logits.reshape((b2, t2, v))?)
    }
}

/// Создаёт модель и загружает веса из <dir>/model.safetensors (префикс "transformer." необязателен).
pub fn load_model(dir: &Path, dev: &Device) -> Result<(Gpt2, VarMap)> {
    let cfg = Config::load(dir)?;
    let varmap = VarMap::new();
    let vb = VarBuilder::from_varmap(&varmap, DType::F32, dev);
    let model = Gpt2::build(&vb, cfg)?;
    let weights = candle_core::safetensors::load(dir.join("model.safetensors"), dev)?;
    {
        let data = varmap.data().lock().unwrap();
        let mut loaded = 0usize;
        for (name, t) in weights {
            let key = name.strip_prefix("transformer.").unwrap_or(&name).to_string();
            if let Some(var) = data.get(&key) {
                var.set(&t.to_dtype(DType::F32)?)?;
                loaded += 1;
            }
        }
        if loaded != data.len() {
            bail!(
                "из model.safetensors загружено {loaded} тензоров, а модели нужно {}. Проверь, что это rugpt3small (GPT-2).",
                data.len()
            );
        }
    }
    Ok((model, varmap))
}

// ------------------------------------------------------------------ токенизатор и диалоги
pub struct Tok {
    pub tk: Tokenizer,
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

/// Токены диалога и флаги "учить на этом токене" (только ответы ассистента).
pub struct Seq {
    pub ids: Vec<u32>,
    pub train: Vec<bool>,
}

fn push(seq: &mut Seq, toks: Vec<u32>, train: bool) {
    seq.train.extend(std::iter::repeat(train).take(toks.len()));
    seq.ids.extend(toks);
}

/// Формат тот же, что в Python-версии:
/// "Система: ...\n", "Пользователь: ...\n", "Ассистент: ...</s>\n"
pub fn encode_dialog(tok: &Tok, msgs: &[(String, String)]) -> Result<Seq> {
    let mut s = Seq { ids: vec![], train: vec![] };
    for (role, c) in msgs {
        match role.as_str() {
            "system" => push(&mut s, tok.enc(&format!("Система: {c}\n"))?, false),
            "user" => push(&mut s, tok.enc(&format!("Пользователь: {c}\n"))?, false),
            "assistant" => {
                push(&mut s, tok.enc("Ассистент:")?, false);
                push(&mut s, tok.enc(&format!(" {c}"))?, true);
                push(&mut s, vec![tok.eos], true);
                push(&mut s, tok.enc("\n")?, false);
            }
            _ => {}
        }
    }
    Ok(s)
}

/// Промпт для чата: история + новый вопрос + "Ассистент:".
pub fn encode_prompt(tok: &Tok, history: &[(String, String)], q: &str) -> Result<Vec<u32>> {
    let mut msgs: Vec<(String, String)> = vec![];
    for (u, a) in history {
        msgs.push(("user".into(), u.clone()));
        msgs.push(("assistant".into(), a.clone()));
    }
    let mut ids = encode_dialog(tok, &msgs)?.ids;
    ids.extend(tok.enc(&format!("Пользователь: {q}\n"))?);
    ids.extend(tok.enc("Ассистент:")?);
    Ok(ids)
}

fn walk(dir: &Path, out: &mut Vec<PathBuf>) -> Result<()> {
    for e in fs::read_dir(dir)? {
        let p = e?.path();
        if p.is_dir() {
            walk(&p, out)?;
        } else if p.extension().map(|x| x.eq_ignore_ascii_case("jsonl")).unwrap_or(false) {
            out.push(p);
        }
    }
    Ok(())
}

/// Загружает ВСЕ *.jsonl из папки (и вложенных), кроме val.jsonl. Файлы без поля "messages" пропускаются.
pub fn load_dialogs(dir: &Path, tok: &Tok) -> Result<Vec<Seq>> {
    let mut files = vec![];
    walk(dir, &mut files)?;
    files.sort();
    files.retain(|p| {
        p.file_name().map(|n| n.to_string_lossy() != "val.jsonl").unwrap_or(true)
    });
    println!("Найдено .jsonl файлов: {}", files.len());
    let mut out = vec![];
    let mut seen: HashSet<String> = HashSet::new();
    for p in files {
        let (mut added, mut skipped) = (0usize, 0usize);
        for line in BufReader::new(File::open(&p)?).lines() {
            let line = line?;
            let line = line.trim();
            if line.is_empty() {
                continue;
            }
            let v: serde_json::Value = match serde_json::from_str(line) {
                Ok(v) => v,
                Err(_) => {
                    skipped += 1;
                    continue;
                }
            };
            let arr = match v.get("messages").and_then(|m| m.as_array()) {
                Some(a) => a,
                None => {
                    skipped += 1;
                    continue;
                }
            };
            let mut msgs: Vec<(String, String)> = vec![];
            for m in arr {
                let role = m.get("role").and_then(|x| x.as_str()).unwrap_or("");
                let c = m.get("content").and_then(|x| x.as_str()).unwrap_or("").trim();
                if c.is_empty() || !["system", "user", "assistant"].contains(&role) {
                    continue;
                }
                msgs.push((role.to_string(), c.to_string()));
            }
            if !msgs.iter().any(|(r, _)| r == "assistant") {
                skipped += 1;
                continue;
            }
            let key = msgs
                .iter()
                .map(|(r, c)| format!("{r}\u{1}{c}"))
                .collect::<Vec<_>>()
                .join("\u{2}");
            if !seen.insert(key) {
                continue; // одинаковый диалог уже был в другом файле
            }
            out.push(encode_dialog(tok, &msgs)?);
            added += 1;
        }
        let note = if skipped > 0 { format!(", пропущено строк другого формата: {skipped}") } else { String::new() };
        println!("  {}: +{added}{note}", p.strip_prefix(dir).unwrap_or(&p).display());
    }
    Ok(out)
}

// ------------------------------------------------------------------ генерация
fn sample(l: &[f32], temp: f32, top_p: f32, rng: &mut impl Rng) -> u32 {
    let maxv = l.iter().cloned().fold(f32::MIN, f32::max);
    let mut p: Vec<(usize, f32)> = l
        .iter()
        .enumerate()
        .map(|(i, &x)| (i, ((x - maxv) / temp).exp()))
        .collect();
    let sum: f32 = p.iter().map(|x| x.1).sum();
    p.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    let mut keep: Vec<(usize, f32)> = vec![];
    let mut cum = 0f32;
    for (i, w) in p {
        let pr = w / sum;
        keep.push((i, pr));
        cum += pr;
        if cum >= top_p {
            break;
        }
    }
    let tot: f32 = keep.iter().map(|x| x.1).sum();
    let mut r = rng.gen::<f32>() * tot;
    for (i, pr) in &keep {
        r -= pr;
        if r <= 0.0 {
            return *i as u32;
        }
    }
    keep.last().map(|x| x.0 as u32).unwrap_or(0)
}

pub fn generate(
    model: &Gpt2,
    tok: &Tok,
    mut ids: Vec<u32>,
    dev: &Device,
    max_new: usize,
    temp: f32,
    top_p: f32,
    rep_penalty: f32,
) -> Result<String> {
    let mut rng = rand::thread_rng();
    let mut out: Vec<u32> = vec![];
    for _ in 0..max_new {
        let start = ids.len().saturating_sub(model.cfg.n_positions);
        let inp = Tensor::new(&ids[start..], dev)?.unsqueeze(0)?;
        let logits = model.forward(&inp, true)?.squeeze(0)?.squeeze(0)?;
        let mut l: Vec<f32> = logits.to_dtype(DType::F32)?.to_vec1()?;
        let uniq: HashSet<u32> = out.iter().cloned().collect();
        for t in uniq {
            let x = &mut l[t as usize];
            *x = if *x > 0.0 { *x / rep_penalty } else { *x * rep_penalty };
        }
        let next = sample(&l, temp, top_p, &mut rng);
        if next == tok.eos {
            break;
        }
        out.push(next);
        ids.push(next);
    }
    let mut s = tok.dec(&out)?;
    for stop in ["\nПользователь:", "\nАссистент:", "\nСистема:"] {
        if let Some(i) = s.find(stop) {
            s.truncate(i);
        }
    }
    Ok(s.trim().to_string())
}
