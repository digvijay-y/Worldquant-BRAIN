"""QLoRA training entry point for a short lived Colab GPU runtime.

Run only after export_slm_data.py reports enough independent examples.
Dependencies are installed on Colab, not in the project's base environment.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path


def load_examples(path: Path) -> tuple[list[dict], set[str]]:
    examples = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    papers = set()
    for item in examples:
        messages = item["messages"]
        papers.add(json.loads(messages[0]["content"])["paper_id"])
    return examples, papers


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, default=Path("train.jsonl"))
    parser.add_argument("--validation", type=Path, default=Path("validation.jsonl"))
    parser.add_argument("--output", type=Path, default=Path("alpha-slm-adapter"))
    parser.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--max-steps", type=int, default=100)
    args = parser.parse_args()
    train, train_papers = load_examples(args.train)
    validation, validation_papers = load_examples(args.validation)
    if len(train) < 100 or len(validation) < 20 or len(train_papers) < 5 or len(validation_papers) < 2:
        raise SystemExit("Need at least 100 train and 20 validation examples from 5 and 2 independent papers.")
    if train_papers & validation_papers:
        raise SystemExit("Paper leakage across training and validation splits.")
    if not 1 <= args.max_steps <= 500:
        raise SystemExit("max-steps must be 1..500")

    import torch
    from datasets import Dataset
    from peft import LoraConfig, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from trl import SFTConfig, SFTTrainer

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                 bnb_4bit_compute_dtype=torch.float16),
        device_map="auto",
    )
    model = prepare_model_for_kbit_training(model)
    trainer = SFTTrainer(
        model=model,
        train_dataset=Dataset.from_list(train),
        eval_dataset=Dataset.from_list(validation),
        processing_class=tokenizer,
        peft_config=LoraConfig(r=8, lora_alpha=16, target_modules="all-linear", task_type="CAUSAL_LM"),
        args=SFTConfig(
            output_dir=str(args.output / "checkpoints"),
            max_steps=args.max_steps,
            per_device_train_batch_size=1,
            per_device_eval_batch_size=1,
            gradient_accumulation_steps=4,
            learning_rate=1e-4,
            max_length=1024,
            eval_strategy="steps",
            eval_steps=25,
            save_strategy="steps",
            save_steps=25,
            save_total_limit=2,
            fp16=True,
            bf16=False,
            report_to="none",
        ),
    )
    trainer.train()
    trainer.model.save_pretrained(args.output)
    tokenizer.save_pretrained(args.output)
    archive = shutil.make_archive(str(args.output), "zip", root_dir=args.output)
    print(f"Saved adapter and tokenizer to {archive}")


if __name__ == "__main__":
    main()
