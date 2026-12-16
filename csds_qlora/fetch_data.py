"""Download *public, preprocessed* CSDS-topic data from the TODS repository.

Source: https://github.com/xiaolinAndy/TODS/tree/main/data/CSDS/topic
These are NOT the full original CSDS DialogueID/QA files.
"""
from pathlib import Path
import argparse
import json
import urllib.request
import urllib.error

ROOT = Path(__file__).resolve().parent.parent
BASE = "https://raw.githubusercontent.com/xiaolinAndy/TODS/main/data/CSDS/topic"
SPLITS = ("train", "val", "test")


def verify(path: Path):
    with path.open(encoding="utf-8") as f:
        items = json.load(f)
    if not isinstance(items, list) or not items:
        raise ValueError(f"{path} must contain a non-empty JSON list")
    required = {"Dialogue", "Topic", "QASumm"}
    for i, item in enumerate(items):
        if not isinstance(item, dict) or not required <= item.keys():
            raise ValueError(f"{path}: record {i} missing keys {required}")
    return len(items)


def download(dest: Path, force: bool = False):
    dest.mkdir(parents=True, exist_ok=True)
    for split in SPLITS:
        path = dest / f"{split}.json"
        if not path.exists() or force:
            url = f"{BASE}/{split}.json"
            print(f"Downloading {url}", flush=True)
            tmp = path.with_suffix(".download")
            try:
                request = urllib.request.Request(url, headers={"User-Agent": "csds-qlora-education/1.0"})
                with urllib.request.urlopen(request, timeout=180) as response, tmp.open("wb") as output:
                    import shutil
                    shutil.copyfileobj(response, output)
                verify(tmp)
                tmp.replace(path)
            finally:
                tmp.unlink(missing_ok=True)
        print(f"{split}: verified {verify(path):,} public source records")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--output", default=str(ROOT / "data/raw"))
    p.add_argument("--force", action="store_true")
    args = p.parse_args()
    try:
        download(Path(args.output), force=args.force)
    except (urllib.error.URLError, ValueError) as e:
        raise SystemExit(
            f"数据获取或校验失败：{e}\n"
            f"可手动从 {BASE}/ 下载 train.json、val.json、test.json，放进 data/raw/ 后重试。"
        )
