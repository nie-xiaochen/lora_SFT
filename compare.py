"""Compare evaluations only when the held-out file and subset match."""
import argparse
import json
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    p.add_argument("base", nargs="?", default="results/base.metrics.json")
    p.add_argument("adapter", nargs="?", default="results/qlora.metrics.json")
    a = p.parse_args()
    before = json.loads(Path(a.base).read_text(encoding="utf8"))
    after = json.loads(Path(a.adapter).read_text(encoding="utf8"))
    for key in ("test_file_sha256", "test_first_n", "metric_definition"):
        if before[key] != after[key]:
            raise SystemExit(f"Incomparable evals: {key} differs")
    print("指标 (字符级 F1, %)                 base     QLoRA    delta")
    for key in ("rouge1_f1", "rouge2_f1", "rougeL_f1"):
        x, y = before[key], after[key]
        print(f"{key:<30} {x:7.2f} {y:9.2f} {y-x:+8.2f}")
    print(f"test samples = {before['n']}")


if __name__ == "__main__":
    main()
