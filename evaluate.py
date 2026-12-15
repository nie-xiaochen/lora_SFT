"""Identical held-out samples and prompt for base/LoRA; saves predictions and scores."""
import argparse
import hashlib
import json
from pathlib import Path
from scoring import summarize
from prompts import messages

ROOT = Path(__file__).parent


def load_rows(path, limit):
    with open(path, encoding="utf8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    return rows[:limit] if limit else rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen3-1.7B")
    p.add_argument("--adapter", help="LoRA adapter folder; omitted = base model")
    p.add_argument("--test", default=str(ROOT / "data/processed/test.jsonl"))
    p.add_argument("--output", default=str(ROOT / "results/base"))
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--max-new-tokens", type=int, default=180)
    a = p.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from peft import PeftModel
    if not torch.cuda.is_available():
        raise SystemExit("This evaluation script expects a CUDA GPU (same quantization for both models).")
    dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
    tokenizer = AutoTokenizer.from_pretrained(a.model)
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                              bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=dtype)
    model = AutoModelForCausalLM.from_pretrained(
        a.model, torch_dtype=dtype, device_map="auto", quantization_config=quant)
    if a.adapter:
        model = PeftModel.from_pretrained(model, a.adapter)
    model.eval()

    rows = load_rows(a.test, a.limit)
    if not rows:
        raise SystemExit("Test set is empty")
    out = []
    for i, row in enumerate(rows):
        inputs = tokenizer.apply_chat_template(
            messages(row["dialogue"], row["topic"]),
            tokenize=True, add_generation_prompt=True,
            enable_thinking=False, return_tensors="pt").to(next(model.parameters()).device)
        with torch.inference_mode():
            ids = model.generate(inputs, max_new_tokens=a.max_new_tokens,
                                 do_sample=False, pad_token_id=tokenizer.eos_token_id,
                                 eos_token_id=tokenizer.eos_token_id)
        text = tokenizer.decode(ids[0, inputs.shape[-1]:], skip_special_tokens=True).strip()
        out.append({"source_id": row["source_id"], "topic": row["topic"],
                    "prediction": text, "reference": row["summary"]})
        if (i + 1) % 25 == 0:
            print(f"predicted {i+1}/{len(rows)}", flush=True)
    sha = hashlib.sha256(Path(a.test).read_bytes()).hexdigest()
    metrics = summarize(out)
    metrics.update({"model": a.model, "adapter": a.adapter,
                    "test_file_sha256": sha, "test_first_n": len(rows),
                    "metric_definition": "macro-average, Chinese character-level ROUGE-F1 (0-100)"})
    prefix = Path(a.output)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    with prefix.with_suffix(".jsonl").open("w", encoding="utf8") as f:
        for item in out:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
    prefix.with_suffix(".metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf8")
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
