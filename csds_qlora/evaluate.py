"""Generate deterministic CSDS-topic summaries with per-sample latency metadata.

Scoring is deliberately separate: use csds_qlora.score on the saved JSONL.
"""
import argparse
import hashlib
import json
from pathlib import Path

from .inference import DEFAULT_MODEL, generate_summary, load_model


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--adapter", default=None)
    p.add_argument("--test", default="data/processed/test.jsonl")
    p.add_argument("--output", required=True, help="Output prefix, e.g. results/8b_base")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--max-new-tokens", type=int, default=180)
    a = p.parse_args()

    import torch
    test_path = Path(a.test)
    examples = [json.loads(line) for line in test_path.read_text(encoding="utf8").splitlines() if line.strip()]
    if a.limit:
        examples = examples[:a.limit]
    if not examples:
        raise SystemExit("Empty evaluation set")

    model, tokenizer = load_model(a.model, a.adapter)

    prefix = Path(a.output)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    output_jsonl = prefix.with_suffix(".jsonl")
    with output_jsonl.open("w", encoding="utf8") as f:
        for i, r in enumerate(examples, 1):
            record = {"source_id": r["source_id"], "topic": r["topic"],
                      "reference": r["summary"],
                      **generate_summary(model, tokenizer, r["dialogue"], r["topic"], a.max_new_tokens)}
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
