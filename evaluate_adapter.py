import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel

BASE_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
ADAPTER_DIR = "outputs/nexus-qwen-lora"

def main():
    if not torch.cuda.is_available():
        raise RuntimeError("Run evaluation in a GPU runtime (e.g. Colab).")
    tokenizer = AutoTokenizer.from_pretrained(ADAPTER_DIR, use_fast=True)
    quant = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )
    base = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL, quantization_config=quant, device_map="auto"
    )
    model = PeftModel.from_pretrained(base, ADAPTER_DIR)
    model.eval()

    questions = [
        "Introduce yourself as NEXUS AI.",
        "ما الفرق بين الذكاء الاصطناعي وتعلم الآلة؟",
        "What should you do when you do not know an answer?",
    ]
    for question in questions:
        messages = [
            {"role": "system", "content": "You are NEXUS AI. Be accurate, clear, and helpful."},
            {"role": "user", "content": question},
        ]
        prompt = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        with torch.no_grad():
            output = model.generate(
                **inputs, max_new_tokens=160, do_sample=False,
                pad_token_id=tokenizer.eos_token_id
            )
        new_tokens = output[0][inputs["input_ids"].shape[1]:]
        print("\nUSER:", question)
        print("NEXUS:", tokenizer.decode(new_tokens, skip_special_tokens=True))

if __name__ == "__main__":
    main()
