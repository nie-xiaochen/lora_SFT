"""Paired base-versus-QLoRA comparison, with bootstrap CI and worst-regression cases."""
import argparse
import json
from pathlib import Path
import random


def read(path):
    return json.loads(Path(path).read_text(encoding="utf8"))


def read_jsonl(path):
    with Path(path).open(encoding="utf8") as f:
        return [json.loads(t) for t in f if t.strip()]


def sample_path(metric_path):
    suffix = ".metrics.json"
    name = str(metric_path)
    if not name.endswith(suffix):
        raise ValueError("Metrics filename must end in .metrics.json")
    return name[:-len(suffix)] + ".samples.jsonl"


def paired_bootstrap_ci(differences, draws=2000, seed=42):
    if not differences or draws <= 0:
        raise ValueError("Paired differences and a positive bootstrap draw count are required")
    rand = random.Random(seed)
    n = len(differences)
    samples = []
    for _ in range(draws):
        samples.append(sum(differences[rand.randrange(n)] for _ in range(n)) / n)
    samples.sort()
    return [samples[int(0.025 * (draws - 1))], samples[int(0.975 * (draws - 1))]]


def compare(base_path, tuned_path, output_path, bootstrap=2000):
    base, tuned = read(base_path), read(tuned_path)
    if base["test_file_sha256"] != tuned["test_file_sha256"] or base["n"] != tuned["n"]:
        raise ValueError("Different held-out test set or sample count; comparison is invalid")
    if base["metric_config"] != tuned["metric_config"]:
        raise ValueError("Metric configurations differ. Rescore with identical options.")
    bgen, tgen = base.get("generation", {}), tuned.get("generation", {})
    for key in ("max_new_tokens", "do_sample", "prompt_version", "quantization"):
        if key in bgen and key in tgen and bgen[key] != tgen[key]:
            raise ValueError(f"Generation settings differ: {key}")
    if not bgen or not tgen:
        print("NOTICE: one or both prediction files lack generation metadata; verify prompts, decoding and GPU are matched manually.")
    b_rows = read_jsonl(sample_path(base_path))
    t_rows = read_jsonl(sample_path(tuned_path))
    if len(b_rows) != base["n"] or len(t_rows) != base["n"]:
        raise ValueError("Sample detail files are incomplete")
    diffs = []
    for i, (b, t) in enumerate(zip(b_rows, t_rows)):
        if (str(b["source_id"]), b["topic"], b["reference"]) != (str(t["source_id"]), t["topic"], t["reference"]):
            raise ValueError(f"Different sample or order at row {i}")
        diffs.append({"source_id": b["source_id"], "topic": b["topic"],
                      "reference": b["reference"], "base": b["prediction"],
                      "qlora": t["prediction"],
                      "delta_char_rougeL_f1": round(t["char_rougeL_f1"] - b["char_rougeL_f1"], 4),
                      "delta_bertscore_f1": round(t["bertscore_f1"] - b["bertscore_f1"], 4)
                      if "bertscore_f1" in b and "bertscore_f1" in t else None})
    result = {
        "n": base["n"], "test_file_sha256": base["test_file_sha256"],
        "metrics": {}, "paired_rougeL_delta_95pct_bootstrap_CI": [],
        "paired_rougeL_win_tie_loss": {},
    }
    print(f"{'metric':<32} {'base':>11} {'qlora':>11} {'delta':>11}")
    print("-" * 69)
    if base["metrics"].keys() != tuned["metrics"].keys():
        raise ValueError("Different metric keys")
    for metric, value in base["metrics"].items():
        b, t = value, tuned["metrics"][metric]
        result["metrics"][metric] = {"base": b, "qlora": t, "delta": round(t - b, 4)}
        print(f"{metric:<32} {b:11.3f} {t:11.3f} {t-b:+11.3f}")
    deltas = [x["delta_char_rougeL_f1"] for x in diffs]
    win = sum(d > 1e-9 for d in deltas)
    lose = sum(d < -1e-9 for d in deltas)
    ties = len(deltas) - win - lose
    result["paired_rougeL_win_tie_loss"] = {"win": win, "tie": ties, "loss": lose}
    result["paired_rougeL_delta_95pct_bootstrap_CI"] = [round(x, 4) for x in paired_bootstrap_ci(deltas, bootstrap)]
    print("\nPaired character ROUGE-L 95% bootstrap CI of delta:", result["paired_rougeL_delta_95pct_bootstrap_CI"])
    print(f"Win/tie/loss (per sample): {win}/{ties}/{lose}")
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf8")
    regressions = sorted(diffs, key=lambda row: row["delta_char_rougeL_f1"])
    worst_path = output_path.with_name(output_path.stem + ".regressions.jsonl")
    with worst_path.open("w", encoding="utf8") as f:
        for row in regressions[:min(30, len(regressions))]:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print("Saved:", output_path, "and", worst_path)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base", help="results/8b_base_rich.metrics.json")
    p.add_argument("tuned", help="results/8b_qlora_rich.metrics.json")
    p.add_argument("--output", default="results/8b_rich_comparison.json")
    p.add_argument("--bootstrap", type=int, default=2000)
    a = p.parse_args()
    compare(a.base, a.tuned, a.output, a.bootstrap)


if __name__ == "__main__":
    main()
