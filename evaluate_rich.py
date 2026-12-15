"""Generate deterministic CSDS-topic summaries with per-sample latency metadata.

Scoring is deliberately separate: use score_rich.py on the saved JSONL.
"""
import argparse
import hashlib
import json
from pathlib import Path
import time

from prompts import messages


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default="./models/Qwen3-8B")
    p.add_argument("--adapter", default=None)
    p.add_argument("--test", default="data/processed/test.jsonl")
    p.add_argument("--output", required=True, help="Output prefix, e.g. results/8b_base")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--max-new-tokens", type=int, default=180)
    a = p.parse_args()

    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    if not torch.cuda.is_available():
        raise SystemExit("A CUDA GPU is needed for 4-bit QLoRA evaluation")
    test_path = Path(a.test)
    examples = [json.loads(line) for line in test_path.read_text(encoding="utf8").splitlines() if line.strip()]
    if a.limit:
        examples = examples[:a.limit]
    if not examples:
        raise SystemExit("Empty evaluation set")

    local = Path(a.model).is_dir()
    dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                               bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=dtype)
    tokenizer = AutoTokenizer.from_pretrained(a.model, local_files_only=local)
    model = AutoModelForCausalLM.from_pretrained(
        a.model, torch_dtype=dtype, device_map="auto", quantization_config=quant,
        local_files_only=local,
    )
    if a.adapter:
        model = PeftModel.from_pretrained(model, a.adapter)
    model.eval()

    prefix = Path(a.output)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    output_jsonl = prefix.with_suffix(".jsonl")
    with output_jsonl.open("w", encoding="utf8") as f:
        for i, r in enumerate(examples, 1):
            input_ids = tokenizer.apply_chat_template(
                messages(r["dialogue"], r["topic"]), tokenize=True,
                add_generation_prompt=True, enable_thinking=False, return_tensors="pt"
            ).to(model.get_input_embeddings().weight.device)
            # CUDA synchronize is necessary for trustworthy wall-clock GPU timings.
            torch.cuda.synchronize()
            start = time.perf_counter()
            with torch.inference_mode():
                ids = model.generate(input_ids, max_new_tokens=a.max_new_tokens,
                                     do_sample=False, pad_token_id=tokenizer.eos_token_id,
                                     eos_token_id=tokenizer.eos_token_id)
            torch.cuda.synchronize()
            latency = time.perf_counter() - start
            generated = ids[0, input_ids.shape[-1]:]
            answer = tokenizer.decode(generated, skip_special_tokens=True).strip()
            record = {"source_id": r["source_id"], "topic": r["topic"],
                      "prediction": answer, "reference": r["summary"],
                      "latency_seconds": round(latency, 6),
                      "input_tokens": input_ids.shape[-1], "generated_tokens": len(generated)}
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            if i % 25 == 0 or i == len(examples):
                print(f"Generated {i}/{len(examples)}", flush=True)

    generation = {
        "model": a.model, "adapter": a.adapter,
        "test_file_sha256": hashlib.sha256(test_path.read_bytes()).hexdigest(),
        "n": len(examples), "max_new_tokens": a.max_new_tokens,
        "do_sample": False, "prompt_version": "prompts.py:messages+Qwen3-nonthinking",
        "quantization": "4bit-nf4-doublequant",
        "gpu": torch.cuda.get_device_name(0),
        "latency_definition": "synchronized model.generate() wall time, includes prompt prefill",
    }
    prefix.with_suffix(".meta.json").write_text(
        json.dumps(generation, ensure_ascii=False, indent=2), encoding="utf8")
    print(f"Saved: {output_jsonl} and {prefix.with_suffix('.meta.json')}")


if __name__ == "__main__":
    main()
