"""Production-scale QLoRA fine-tuning script (3B-8B Korean-capable base models).

Use this recipe when real-world Finance/OSINT multi-hop reasoning exceeds the capacity
of the 81.4M pure-PyTorch Manuka scratch backbone.

Install optional deps:
    pip install -e ".[qlora]"
"""

from __future__ import annotations

import argparse
from pathlib import Path


def run_qlora(
    base_model: str,
    data_path: Path,
    output_dir: Path,
    epochs: int = 3,
    lr: float = 2e-4,
    lora_r: int = 16,
) -> None:
    import torch
    from datasets import load_dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from trl import SFTConfig, SFTTrainer

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(base_model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        base_model,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True,
    )

    peft_config = LoraConfig(
        r=lora_r,
        lora_alpha=lora_r * 2,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )

    dataset = load_dataset("json", data_files=str(data_path), split="train")

    def format_row(row):
        domain = row.get("domain", "finance")
        ctx = row.get("context", "")
        text = (
            f"<|domain:{domain}|>\n"
            f"<|context|>\n{ctx}\n<|/context|>\n"
            f"<|user|> {row['instruction']}\n"
            f"<|assistant|> {row['response']}{tokenizer.eos_token}"
        )
        return {"text": text}

    dataset = dataset.map(format_row)

    trainer = SFTTrainer(
        model=model,
        train_dataset=dataset,
        peft_config=peft_config,
        args=SFTConfig(
            output_dir=str(output_dir),
            num_train_epochs=epochs,
            per_device_train_batch_size=2,
            gradient_accumulation_steps=4,
            learning_rate=lr,
            lr_scheduler_type="cosine",
            warmup_ratio=0.05,
            bf16=torch.cuda.is_available(),
            logging_steps=10,
            save_strategy="epoch",
            max_length=2048,
            dataset_text_field="text",
        ),
    )
    trainer.train()
    trainer.save_model(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))


def main() -> None:
    parser = argparse.ArgumentParser(description="Production QLoRA fine-tuning for Finance/OSINT")
    parser.add_argument("--base-model", default="Qwen/Qwen2.5-3B-Instruct")
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("checkpoints/qlora_out"))
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--rank", type=int, default=16)
    args = parser.parse_args()
    run_qlora(args.base_model, args.data, args.output, args.epochs, args.lr, args.rank)


if __name__ == "__main__":
    main()
