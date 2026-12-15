"""4-bit QLoRA SFT on *public* TODS/CSDS-topic (not synthetic)."""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).parent


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen3-1.7B")
    p.add_argument("--train", default=str(ROOT / "data/processed/train.jsonl"))
    p.add_argument("--val", default=str(ROOT / "data/processed/val.jsonl"))
    p.add_argument("--output", default=str(ROOT / "outputs/qlora"))
    p.add_argument("--train-limit", type=int, default=0)
    p.add_argument("--val-limit", type=int, default=0)
    p.add_argument("--max-steps", type=int, default=-1)
    p.add_argument("--epochs", type=float, default=2)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--grad-accum", type=int, default=8)
    p.add_argument("--max-length", type=int, default=2048)
    p.add_argument("--eval-steps", type=int, default=100)
    a = p.parse_args()

    import torch
    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from peft import LoraConfig, prepare_model_for_kbit_training
    from trl import SFTTrainer, SFTConfig
    from prompts import training_record

    if not torch.cuda.is_available():
        raise SystemExit("QLoRA training requires an NVIDIA CUDA GPU.")
    bf16 = torch.cuda.get_device_capability()[0] >= 8
    dtype = torch.bfloat16 if bf16 else torch.float16
    tok = AutoTokenizer.from_pretrained(a.model)
    tok.pad_token = tok.eos_token
    raw = load_dataset("json", data_files={"train": a.train, "validation": a.val})
    train = raw["train"]
    val = raw["validation"]
    if a.train_limit:
        train = train.select(range(min(a.train_limit, len(train))))
    if a.val_limit:
        val = val.select(range(min(a.val_limit, len(val))))
    train = train.map(lambda ex: training_record(ex, tok), remove_columns=train.column_names)
    val = val.map(lambda ex: training_record(ex, tok), remove_columns=val.column_names)

    def fits(ex):
        return len(tok(ex["prompt"] + ex["completion"], add_special_tokens=False)["input_ids"]) <= a.max_length
    old_count, old_val = len(train), len(val)
    train = train.filter(fits)
    val = val.filter(fits)
    print(f"length filter: train {old_count} -> {len(train)}; val {old_val} -> {len(val)}", flush=True)
    if not train or not val:
        raise SystemExit("Length limit removed all data. Try --max-length 3072 or 4096 (requires more VRAM).")

    cfg = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                             bnb_4bit_use_double_quant=True,
                             bnb_4bit_compute_dtype=dtype)
    model = AutoModelForCausalLM.from_pretrained(
        a.model, device_map="auto", quantization_config=cfg, torch_dtype=dtype,
    )
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    lora = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05,
                      target_modules="all-linear", task_type="CAUSAL_LM", bias="none")
    config = SFTConfig(
        output_dir=a.output, max_length=a.max_length,
        num_train_epochs=a.epochs, max_steps=a.max_steps,
        per_device_train_batch_size=a.batch_size,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=a.grad_accum,
        learning_rate=2e-4, warmup_ratio=0.03,
        lr_scheduler_type="cosine", optim="paged_adamw_8bit",
        bf16=bf16, fp16=not bf16,
        completion_only_loss=True, packing=False,
        gradient_checkpointing=True,
        logging_steps=10,
        eval_strategy="steps", eval_steps=a.eval_steps,
        save_strategy="steps", save_steps=a.eval_steps,
        save_total_limit=2, report_to="none",
        eos_token=tok.eos_token,
    )
    trainer = SFTTrainer(model=model, args=config, train_dataset=train,
                         eval_dataset=val, processing_class=tok, peft_config=lora)
    trainer.train()
    trainer.save_model(a.output)
    tok.save_pretrained(a.output)
    Path(a.output).mkdir(parents=True, exist_ok=True)
    (Path(a.output) / "run_info.json").write_text(
        json.dumps({"model": a.model, "train_rows": len(train), "validation_rows": len(val),
                    "max_length": a.max_length, "source": "TODS/CSDS-topic"}, indent=2), encoding="utf8")
    print("Saved LoRA adapter to", a.output)


if __name__ == "__main__":
    main()
