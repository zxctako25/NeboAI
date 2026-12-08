use crate::dialog::{DialogEncoder, Message, Seq};
use crate::tokenizer::Tok;
use anyhow::Result;
use std::collections::HashSet;
use std::fs::{self, File};
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};

pub struct DatasetLoader {
    dir: PathBuf,
    exclude: Vec<String>,
}

impl DatasetLoader {
    pub fn new(dir: impl Into<PathBuf>) -> Self {
        Self { dir: dir.into(), exclude: vec!["val.jsonl".to_string()] }
    }

    fn collect(dir: &Path, out: &mut Vec<PathBuf>) -> Result<()> {
        for entry in fs::read_dir(dir)? {
            let path = entry?.path();
            if path.is_dir() {
                Self::collect(&path, out)?;
            } else if path.extension().map(|x| x.eq_ignore_ascii_case("jsonl")).unwrap_or(false) {
                out.push(path);
            }
        }
        Ok(())
    }

    pub fn find_files(&self) -> Result<Vec<PathBuf>> {
        let mut files = vec![];
        Self::collect(&self.dir, &mut files)?;
        files.sort();
        files.retain(|p| {
            p.file_name()
                .map(|n| !self.exclude.iter().any(|e| n.to_string_lossy() == e.as_str()))
                .unwrap_or(true)
        });
        Ok(files)
    }

    fn parse_line(line: &str) -> Option<Vec<Message>> {
        let v: serde_json::Value = serde_json::from_str(line).ok()?;
        let arr = v.get("messages")?.as_array()?;
        let mut msgs: Vec<Message> = vec![];
        for m in arr {
            let role = m.get("role").and_then(|x| x.as_str()).unwrap_or("");
            let content = m.get("content").and_then(|x| x.as_str()).unwrap_or("").trim();
            if content.is_empty() || !["system", "user", "assistant"].contains(&role) {
                continue;
            }
            msgs.push((role.to_string(), content.to_string()));
        }
        if msgs.iter().any(|(r, _)| r == "assistant") {
            Some(msgs)
        } else {
            None
        }
    }

    fn dedup_key(msgs: &[Message]) -> String {
        msgs.iter()
            .map(|(r, c)| format!("{r}\u{1}{c}"))
            .collect::<Vec<_>>()
            .join("\u{2}")
    }

    pub fn load(&self, tok: &Tok) -> Result<Vec<Seq>> {
        let files = self.find_files()?;
        println!("Найдено .jsonl файлов: {}", files.len());
        let encoder = DialogEncoder::new(tok);
        let mut out = vec![];
        let mut seen: HashSet<String> = HashSet::new();
        for path in files {
            let (mut added, mut skipped) = (0usize, 0usize);
            for line in BufReader::new(File::open(&path)?).lines() {
                let line = line?;
                let line = line.trim();
                if line.is_empty() {
                    continue;
                }
                let Some(msgs) = Self::parse_line(line) else {
                    skipped += 1;
                    continue;
                };
                if !seen.insert(Self::dedup_key(&msgs)) {
                    continue;
                }
                out.push(encoder.encode_dialog(&msgs)?);
                added += 1;
            }
            let note = if skipped > 0 {
                format!(", пропущено строк другого формата: {skipped}")
            } else {
                String::new()
            };
            println!("  {}: +{added}{note}", path.strip_prefix(&self.dir).unwrap_or(&path).display());
        }
        Ok(out)
    }
}
