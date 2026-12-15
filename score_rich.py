"""CSDS-topic evaluation: char/word ROUGE, BLEU, chrF, diversity and optional BERTScore.

Run *after* the existing evaluate.py (or evaluate_rich.py) has generated predictions.
No LLM model or GPU is required for the core metrics.
"""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import re
from statistics import mean, median


def read_jsonl(path):
    with Path(path).open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def chars(text):
    return list(re.sub(r"\s+", "", text))


def tokens(text):
    import jieba
    return [t.strip() for t in jieba.lcut(text) if t.strip()]


def ngrams(seq, n):
    return list(zip(*(seq[i:] for i in range(n)))) if len(seq) >= n else []


def overlap_f1(seq1, seq2):
    if not seq1 or not seq2:
        return 0.0
    intersect = sum((Counter(seq1) & Counter(seq2)).values())
    return 2 * intersect / (len(seq1) + len(seq2))


def lcs_len(a, b):
    if len(b) > len(a):
        a, b = b, a
    prev = [0] * (len(b) + 1)
    for x in a:
        curr = [0]
        for j, y in enumerate(b, 1):
            curr.append(prev[j - 1] + 1 if x == y else max(prev[j], curr[-1]))
        prev = curr
    return prev[-1]


def rouge_scores(pred_seq, ref_seq, prefix):
    denom = len(pred_seq) + len(ref_seq)
    return {
        f"{prefix}rouge1_f1": 100 * overlap_f1(pred_seq, ref_seq),
        f"{prefix}rouge2_f1": 100 * overlap_f1(ngrams(pred_seq, 2), ngrams(ref_seq, 2)),
        f"{prefix}rougeL_f1": 100 * (2 * lcs_len(pred_seq, ref_seq) / denom if denom else 0.0),
    }


def percentiles(values, q):
    if not values:
        return None
    a = sorted(values)
    pos = (len(a) - 1) * q
    low = math.floor(pos)
    high = math.ceil(pos)
    return a[low] * (high - pos) + a[high] * (pos - low) if low != high else a[low]


def distinct_ratio(items, n):
    grams = ngrams(items, n)
    return len(set(grams)) / len(grams) if grams else 0.0


def score(pred_path, test_path, output, bertscore_model=None, bertscore_layers=8, bertscore_batch=8):
    from sacrebleu.metrics import BLEU, CHRF
    import jieba
    import sacrebleu

    predictions = read_jsonl(pred_path)
    references = read_jsonl(test_path)
    if not predictions:
        raise ValueError("No predictions")
    if len(predictions) > len(references):
        raise ValueError("Prediction count exceeds test set")
    # A --limit run must be a prefix of the original test set. Never shuffle or rescore mismatched rows.
    for i, (p, r) in enumerate(zip(predictions, references)):
        if str(p.get("source_id")) != str(r.get("source_id")) or p.get("topic") != r.get("topic") or p.get("reference") != r.get("summary"):
            raise ValueError(f"Prediction/reference mismatch at row {i}; use the exact original test file and order")
    metadata_path = Path(pred_path).with_suffix(".meta.json")
    metadata = json.loads(metadata_path.read_text(encoding="utf8")) if metadata_path.exists() else {}
    old_path = Path(pred_path).with_suffix(".metrics.json")
    if old_path.exists():
        old = json.loads(old_path.read_text(encoding="utf8"))
        if old.get("test_file_sha256") and old["test_file_sha256"] != sha256_file(test_path):
            raise ValueError("Existing original evaluation used a different test file")

    preds = [r["prediction"].strip() for r in predictions]
    refs = [r["reference"].strip() for r in predictions]
    char_lengths = []
    pred_word_sentences, ref_word_sentences = [], []
    all_generated_words = []
    detailed = []
    for row, pred, ref in zip(predictions, preds, refs):
        pc, rc = chars(pred), chars(ref)
        pw, rw = tokens(pred), tokens(ref)
        pred_word_sentences.append(" ".join(pw))
        ref_word_sentences.append(" ".join(rw))
        all_generated_words.extend(pw)
        char_lengths.append(len(pc))
        individual = {**rouge_scores(pc, rc, "char_"), **rouge_scores(pw, rw, "word_")}
        individual.update({
            "pred_chars": len(pc), "ref_chars": len(rc),
            "length_ratio": len(pc) / len(rc) if rc else None,
            "empty": not bool(pred),
            "repeat_bigram_rate": 1 - distinct_ratio(pw, 2) if len(pw) >= 2 else 0.0,
        })
        # Latency is *only* available when evaluate_rich.py generated the predictions.
        for optional in ("latency_seconds", "generated_tokens", "input_tokens"):
            if optional in row:
                individual[optional] = row[optional]
        detailed.append({"source_id": row["source_id"], "topic": row["topic"],
                         "prediction": pred, "reference": ref, **individual})

    keys = ("char_rouge1_f1", "char_rouge2_f1", "char_rougeL_f1",
            "word_rouge1_f1", "word_rouge2_f1", "word_rougeL_f1")
    metrics = {key: round(mean(s[key] for s in detailed), 4) for key in keys}
    metrics["bleu4_corpus"] = round(BLEU(tokenize="zh").corpus_score(preds, [refs]).score, 4)
    metrics["chrf2_corpus"] = round(CHRF(beta=2).corpus_score(preds, [refs]).score, 4)
    metrics["chrf2pp_jieba_corpus"] = round(CHRF(beta=2, word_order=2).corpus_score(
        pred_word_sentences, [ref_word_sentences]).score, 4)
    metrics.update({
        "avg_pred_chars": round(mean(char_lengths), 4),
        "median_pred_chars": round(median(char_lengths), 4),
        "avg_ref_chars": round(mean(len(chars(t)) for t in refs), 4),
        "avg_length_ratio": round(mean(s["length_ratio"] for s in detailed if s["length_ratio"] is not None), 4),
        "empty_rate_pct": round(100 * mean(int(s["empty"]) for s in detailed), 4),
        "repeat_bigram_rate_pct": round(100 * mean(s["repeat_bigram_rate"] for s in detailed), 4),
        "distinct1_corpus_pct": round(100 * distinct_ratio(all_generated_words, 1), 4),
        "distinct2_corpus_pct": round(100 * distinct_ratio(all_generated_words, 2), 4),
    })
    lat = [s["latency_seconds"] for s in detailed if "latency_seconds" in s]
    if len(lat) == len(detailed) and sum(lat) > 0 and all("generated_tokens" in s for s in detailed):
        metrics.update({
            "latency_mean_s": round(mean(lat), 4),
            "latency_p50_s": round(percentiles(lat, 0.5), 4),
            "latency_p95_s": round(percentiles(lat, 0.95), 4),
            "generation_tokens_per_sec": round(sum(s["generated_tokens"] for s in detailed) / sum(lat), 4),
        })

    if bertscore_model:
        from bert_score import score as bert_score
        model_path = Path(bertscore_model)
        if not model_path.is_dir():
            raise ValueError("BERTScore model must be an existing local folder; download it from ModelScope first")
        # BERTScore handles empty strings, but keep the model configuration identical in all runs.
        bp, br, bf = bert_score(preds, refs, model_type=str(model_path),
                                num_layers=bertscore_layers, batch_size=bertscore_batch,
                                idf=False, rescale_with_baseline=False, verbose=True)
        for item, p, r, f in zip(detailed, bp.tolist(), br.tolist(), bf.tolist()):
            item.update({"bertscore_precision": 100 * p,
                         "bertscore_recall": 100 * r, "bertscore_f1": 100 * f})
        for key in ("bertscore_precision", "bertscore_recall", "bertscore_f1"):
            metrics[key] = round(mean(row[key] for row in detailed), 4)

    metric_conf = {
        "version": "csds-rich-eval-v1", "char_rouge": "macro F1, whitespace removed",
        "word_rouge": "macro F1, jieba default tokenizer",
        "bleu": "SacreBLEU corpus BLEU-4, tokenize=zh",
        "chrf": "SacreBLEU corpus chrF2, beta=2",
        "chrf++": "SacreBLEU corpus chrF2++, beta=2, jieba-presegmented",
        "bertscore_model": str(Path(bertscore_model).resolve()) if bertscore_model else None,
        "bertscore_layers": bertscore_layers if bertscore_model else None,
        "bertscore_idf": False, "bertscore_rescale": False,
        "sacrebleu_version": sacrebleu.__version__,
        "jieba_version": getattr(jieba, "__version__", "unknown"),
    }
    summary = {
        "n": len(predictions),
        "test_file_sha256": sha256_file(test_path),
        "predictions_sha256": sha256_file(pred_path),
        "source_prediction_file": str(pred_path),
        "generation": metadata,
        "metric_config": metric_conf,
        "metrics": metrics,
    }
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.with_suffix(".metrics.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf8")
    with output.with_suffix(".samples.jsonl").open("w", encoding="utf8") as f:
        for row in detailed:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print("Sample details:", output.with_suffix(".samples.jsonl"))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--predictions", required=True, help="Existing evaluate.py results/...jsonl")
    p.add_argument("--test", default="data/processed/test.jsonl")
    p.add_argument("--output", required=True, help="Prefix, e.g. results/8b_base_rich")
    p.add_argument("--bertscore-model", default=None, help="Optional local bert-base-chinese folder")
    p.add_argument("--bertscore-layers", type=int, default=8)
    p.add_argument("--bertscore-batch", type=int, default=8)
    a = p.parse_args()
    score(a.predictions, a.test, a.output, a.bertscore_model, a.bertscore_layers, a.bertscore_batch)


if __name__ == "__main__":
    main()
