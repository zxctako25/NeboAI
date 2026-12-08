from transformers import AutoModelForCausalLM, AutoTokenizer

NAME = "ai-forever/rugpt3small_based_on_gpt2"
tok = AutoTokenizer.from_pretrained(NAME)
tok.save_pretrained("base")
tok.backend_tokenizer.save("base/tokenizer.json")
AutoModelForCausalLM.from_pretrained(NAME).save_pretrained("base")
print("Готово: папка base/ (config.json, model.safetensors, tokenizer.json)")
