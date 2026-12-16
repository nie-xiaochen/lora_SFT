"""Qwen3-8B 4-bit QLoRA SFT on public TODS/CSDS-topic; validation-loss checkpoint selection."""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=str(ROOT / "models/Qwen3-8B"))
    p.add_argument("--train", default=str(ROOT / "data/processed/train.jsonl"))
    p.add_argument("--val", default=str(ROOT / "data/processed/val.jsonl"))
    p.add_argument("--output", default=str(ROOT / "outputs/qwen3-8b-reproduce"))
    p.add_argument("--train-limit", type=int, default=0)
    p.add_argument("--val-limit", type=int, default=0)
    p.add_argument("--max-steps", type=int, default=-1)
    p.add_argument("--epochs", type=float, default=4)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--max-length", type=int, default=2048)
    p.add_argument("--eval-steps", type=int, default=5, help="Used only with --max-steps > 0 (smoke runs)")
    p.add_argument("--learning-rate", type=float, default=1e-4)
    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--lora-alpha", type=int, default=32)
    p.add_argument("--resume-from-checkpoint", default=None)
    a = p.parse_args()

    output = Path(a.output)
    if output.exists() and any(output.iterdir()) and not a.resume_from_checkpoint:
        p.error("Output directory is not empty; choose a new --output or resume from a checkpoint")

    import torch
    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from peft import LoraConfig, prepare_model_for_kbit_training
    from trl import SFTTrainer, SFTConfig
    from .prompts import training_record

    if not torch.cuda.is_available():
        raise SystemExit("QLoRA training requires an NVIDIA CUDA GPU.")
    bf16 = torch.cuda.get_device_capability()[0] >= 8
    dtype = torch.bfloat16 if bf16 else torch.float16
    local = Path(a.model).is_dir()
    if not local:
        raise SystemExit(f"Local model directory does not exist: {a.model}. Download Qwen3-8B from ModelScope first.")
    tok = AutoTokenizer.from_pretrained(a.model, local_files_only=local)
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
        a.model, device_map="auto", quantization_config=cfg,
        torch_dtype=dtype, local_files_only=local,
    )
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    lora = LoraConfig(r=a.lora_r, lora_alpha=a.lora_alpha, lora_dropout=0.05,
                      target_modules="all-linear", task_type="CAUSAL_LM", bias="none")
    config = SFTConfig(
        output_dir=a.output, max_length=a.max_length,
        num_train_epochs=a.epochs, max_steps=a.max_steps,
        per_device_train_batch_size=a.batch_size,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=a.grad_accum,
        learning_rate=a.learning_rate, warmup_ratio=0.03,
        lr_scheduler_type="cosine", optim="paged_adamw_8bit",
        bf16=bf16, fp16=not bf16,
        completion_only_loss=True, packing=False,
        gradient_checkpointing=True,
        logging_steps=10,
        eval_strategy="steps" if a.max_steps > 0 else "epoch",
        eval_steps=a.eval_steps if a.max_steps > 0 else None,
        save_strategy="steps" if a.max_steps > 0 else "epoch",
        save_steps=a.eval_steps if a.max_steps > 0 else 500,
        save_total_limit=5,
        load_best_model_at_end=True, metric_for_best_model="eval_loss",
        greater_is_better=False, prediction_loss_only=True,
        report_to="none", seed=42, data_seed=42,
        eos_token=tok.eos_token,
    )
    trainer = SFTTrainer(model=model, args=config, train_dataset=train,
                         eval_dataset=val, processing_class=tok, peft_config=lora)
    trainer.train(resume_from_checkpoint=a.resume_from_checkpoint)
    print("Best checkpoint:", trainer.state.best_model_checkpoint,
          "best validation loss:", trainer.state.best_metric, flush=True)
    trainer.save_model(a.output)
    tok.save_pretrained(a.output)
    Path(a.output).mkdir(parents=True, exist_ok=True)
    (Path(a.output) / "run_info.json").write_text(
        json.dumps({"model": a.model, "train_rows": len(train), "validation_rows": len(val),
                    "max_length": a.max_length, "source": "TODS/CSDS-topic",
                    "epochs": a.epochs, "learning_rate": a.learning_rate,
                    "lora_r": a.lora_r, "lora_alpha": a.lora_alpha,
                    "best_model_checkpoint": trainer.state.best_model_checkpoint,
                    "best_validation_loss": trainer.state.best_metric}, indent=2), encoding="utf8")
    print("Saved LoRA adapter to", a.output)


if __name__ == "__main__":
    main()
