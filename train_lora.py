import json
import os
import torch
from datasets import Dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    DataCollatorForLanguageModeling,
    Trainer,
    TrainingArguments,
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"
TRAIN_FILE = "data/train.jsonl"
VALID_FILE = "data/validation.jsonl"
OUTPUT_DIR = "outputs/nexus-qwen-lora"
MAX_LENGTH = 512

def load_jsonl(path):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            if not line.strip():
                continue
            item = json.loads(line)
            if not all(k in item for k in ("instruction", "output")):
                raise ValueError(f"Missing instruction/output at {path}:{line_no}")
            rows.append(item)
    if not rows:
        raise ValueError(f"No examples found in {path}")
    return rows

def main():
    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA GPU not detected. Run this script in Google Colab with a GPU runtime; "
            "do not attempt 4-bit QLoRA training on this 8GB CPU-only PC."
        )

    print("GPU:", torch.cuda.get_device_name(0))
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    quant_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        quantization_config=quant_config,
        device_map="auto",
        torch_dtype=torch.float16,
    )
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model)

    lora_config = LoraConfig(
        r=8,
        lora_alpha=16,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj"
        ],
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    def to_dataset(path):
        records = load_jsonl(path)
        texts = []
        for item in records:
            user_text = item["instruction"]
            if item.get("input"):
                user_text += "\n\nContext:\n" + item["input"]
            messages = [
                {"role": "system", "content": "You are NEXUS AI. Be accurate, clear, helpful, and honest about uncertainty. Respond in the language used by the user."},
                {"role": "user", "content": user_text},
                {"role": "assistant", "content": item["output"]},
            ]
            text = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=False
            )
            texts.append(text)
        return Dataset.from_dict({"text": texts})

    train_ds = to_dataset(TRAIN_FILE)
    eval_ds = to_dataset(VALID_FILE)

    def tokenize_batch(batch):
        encoded = tokenizer(
            batch["text"],
            truncation=True,
            max_length=MAX_LENGTH,
            padding="max_length",
        )
        encoded["labels"] = [ids.copy() for ids in encoded["input_ids"]]
        return encoded

    train_ds = train_ds.map(tokenize_batch, batched=True, remove_columns=["text"])
    eval_ds = eval_ds.map(tokenize_batch, batched=True, remove_columns=["text"])

    args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        num_train_epochs=3,
        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=4,
        learning_rate=2e-4,
        logging_steps=1,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=2,
        fp16=True,
        optim="paged_adamw_8bit",
        gradient_checkpointing=True,
        report_to="none",
        load_best_model_at_end=False,
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        data_collator=DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False),
    )

    trainer.train()
    model.save_pretrained(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)
    print(f"\nLoRA adapter saved to: {OUTPUT_DIR}")

if __name__ == "__main__":
    main()
