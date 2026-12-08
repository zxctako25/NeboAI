use anyhow::{anyhow, Result};
use std::fmt::Display;
use std::str::FromStr;

pub struct Args {
    raw: Vec<String>,
}

impl Args {
    pub fn from_env() -> Self {
        Self { raw: std::env::args().collect() }
    }

    pub fn get(&self, name: &str, default: &str) -> String {
        self.raw
            .iter()
            .position(|x| x == name)
            .and_then(|i| self.raw.get(i + 1))
            .cloned()
            .unwrap_or_else(|| default.to_string())
    }

    pub fn parse<T>(&self, name: &str, default: &str) -> Result<T>
    where
        T: FromStr,
        T::Err: Display,
    {
        let value = self.get(name, default);
        value
            .parse::<T>()
            .map_err(|e| anyhow!("неверное значение {name} = '{value}': {e}"))
    }
}
