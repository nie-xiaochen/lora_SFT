"""Convert publicly released TODS/CSDS-topic triples to model-independent JSONL.

Topic-level rows share dialogues. Preserve the release's splits and reject exact cross-split dialogue overlap.
"""
from pathlib import Path
import argparse
import hashlib
import json

ROOT = Path(__file__).resolve().parent.parent


def normalize_dialogue(raw: str, max_chars: int) -> tuple[str, bool]:
    if not isinstance(raw, str) or not raw.strip():
        return "", False
    s = raw.replace("[SEP][CLS]", "\n").replace("[CLS]", "\n").replace("[SEP]", "\n").strip()
    lines = [x.strip() for x in s.splitlines() if x.strip()]
    s = "\n".join(lines)
    if len(s) <= max_chars:
        return s, False
    # Save both the beginning and end of a conversation; summarize only visible text.
    marker = "\n……（部分历史轮次因长度限制省略）……\n"
    budget = max_chars - len(marker)
    if budget < 100:
        raise ValueError("max_chars too small: use >= 200")
    head = int(budget * 0.65)
    tail = budget - head
    return s[:head] + marker + s[-tail:], True


def convert_record(row, index: int, max_chars: int):
    if not isinstance(row, dict):
        return None
    dialogue, clipped = normalize_dialogue(row.get("Dialogue", ""), max_chars)
    topic = row.get("Topic", "")
    summary = row.get("QASumm", "")
    if not all(isinstance(x, str) and x.strip() for x in [dialogue, topic, summary]):
        return None
    return {
        "source_id": index, "dialogue": dialogue,
        "topic": topic.strip(), "summary": summary.strip(),
        "dialogue_clipped": clipped,
    }


def read_json_list(path):
    with Path(path).open(encoding="utf-8") as f:
        obj = json.load(f)
    if not isinstance(obj, list):
        raise ValueError(f"Expected list in {path}")
    return obj


def prepare(raw_dir: Path, output_dir: Path, max_chars: int = 1800):
    output_dir.mkdir(parents=True, exist_ok=True)
    stat = {"source": "https://github.com/xiaolinAndy/TODS/tree/main/data/CSDS/topic", "max_chars": max_chars}
    split_keys = {}
    split_rows = {}
    for split in ("train", "val", "test"):
        path = raw_dir / f"{split}.json"
        src = read_json_list(path)
        seen = set()
        original_keys = set()
        rows = []
        for i, raw in enumerate(src):
            record = convert_record(raw, i, max_chars)
            if record is None:
                continue
            # Fingerprint original (unclipped) fields to spot duplicates and cross-split overlap.
            rawkey = hashlib.sha256((raw["Dialogue"] + "\u0001" + raw["Topic"]).encode("utf8")).hexdigest()
            dialogue_key = hashlib.sha256(raw["Dialogue"].encode("utf8")).hexdigest()
            original_keys.add(dialogue_key)
            if rawkey in seen:
                continue
            seen.add(rawkey)
            rows.append(record)
        split_rows[split] = rows
        stat[split] = {"source_rows": len(src), "kept": len(rows),
                       "dropped": len(src) - len(rows),
                       "clipped": sum(r["dialogue_clipped"] for r in rows)}
        split_keys[split] = original_keys
        print(split, stat[split], flush=True)
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        n = len(split_keys[a] & split_keys[b])
        stat[f"overlap_dialogues_{a}_{b}"] = n
        if n:
            raise ValueError(f"{a} and {b} share {n} source dialogues: data leakage detected")
    for split, rows in split_rows.items():
        with (output_dir / f"{split}.jsonl").open("w", encoding="utf8") as f:
            for item in rows:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
    (output_dir / "stats.json").write_text(json.dumps(stat, ensure_ascii=False, indent=2), encoding="utf8")
    return stat


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--raw", default=str(ROOT / "data/raw"))
    p.add_argument("--output", default=str(ROOT / "data/processed"))
    p.add_argument("--max-chars", type=int, default=1800)
    args = p.parse_args()
    prepare(Path(args.raw), Path(args.output), args.max_chars)
