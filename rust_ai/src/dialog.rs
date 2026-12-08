use crate::tokenizer::Tok;
use anyhow::Result;

pub type Message = (String, String);
pub type Exchange = (String, String);

pub const STOP_SEQUENCES: [&str; 3] = ["\nПользователь:", "\nАссистент:", "\nСистема:"];

pub struct Seq {
    pub ids: Vec<u32>,
    pub train: Vec<bool>,
}

impl Seq {
    pub fn new() -> Self {
        Self { ids: vec![], train: vec![] }
    }

    fn push(&mut self, toks: Vec<u32>, train: bool) {
        self.train.extend(std::iter::repeat(train).take(toks.len()));
        self.ids.extend(toks);
    }
}

impl Default for Seq {
    fn default() -> Self {
        Self::new()
    }
}
pub struct DialogEncoder<'a> {
    tok: &'a Tok,
}

impl<'a> DialogEncoder<'a> {
    pub fn new(tok: &'a Tok) -> Self {
        Self { tok }
    }

    pub fn encode_dialog(&self, msgs: &[Message]) -> Result<Seq> {
        let tok = self.tok;
        let mut s = Seq::new();
        for (role, c) in msgs {
            match role.as_str() {
                "system" => s.push(tok.enc(&format!("Система: {c}\n"))?, false),
                "user" => s.push(tok.enc(&format!("Пользователь: {c}\n"))?, false),
                "assistant" => {
                    s.push(tok.enc("Ассистент:")?, false);
                    s.push(tok.enc(&format!(" {c}"))?, true);
                    s.push(vec![tok.eos], true);
                    s.push(tok.enc("\n")?, false);
                }
                _ => {}
            }
        }
        Ok(s)
    }

    pub fn encode_prompt(&self, history: &[Exchange], question: &str) -> Result<Vec<u32>> {
        let mut msgs: Vec<Message> = vec![];
        for (user, assistant) in history {
            msgs.push(("user".into(), user.clone()));
            msgs.push(("assistant".into(), assistant.clone()));
        }
        let mut ids = self.encode_dialog(&msgs)?.ids;
        ids.extend(self.tok.enc(&format!("Пользователь: {question}\n"))?);
        ids.extend(self.tok.enc("Ассистент:")?);
        Ok(ids)
    }
}

pub struct Conversation {
    turns: Vec<Exchange>,
    max_turns: usize,
}

impl Conversation {
    pub fn new(max_turns: usize) -> Self {
        Self { turns: vec![], max_turns }
    }

    pub fn recent(&self) -> &[Exchange] {
        let from = self.turns.len().saturating_sub(self.max_turns);
        &self.turns[from..]
    }

    pub fn add(&mut self, question: String, answer: String) {
        self.turns.push((question, answer));
    }
}
