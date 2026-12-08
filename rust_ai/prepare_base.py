from pathlib import Path

from transformers import AutoModelForCausalLM, AutoTokenizer

NAME = "ai-forever/rugpt3small_based_on_gpt2"
BASE_DIR = Path(__file__).resolve().parent / "base"
tok = AutoTokenizer.from_pretrained(NAME)
BASE_DIR.mkdir(parents=True, exist_ok=True)
tok.save_pretrained(BASE_DIR)
tok.backend_tokenizer.save(str(BASE_DIR / "tokenizer.json"))
AutoModelForCausalLM.from_pretrained(NAME).save_pretrained(BASE_DIR)
print("Готово: папка base/ (config.json, model.safetensors, tokenizer.json)")
