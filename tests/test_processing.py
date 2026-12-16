import json
import tempfile
import unittest
from pathlib import Path
from csds_qlora.prepare_data import convert_record, normalize_dialogue, prepare
from csds_qlora.metrics import chars, rouge_scores


class ProcessTests(unittest.TestCase):
    def test_convert_source_fields(self):
        rec = {"Dialogue": "用户:包裹还没到[SEP][CLS]客服:我帮您查", "Topic": "物流查询", "QASumm": "用户询问物流，客服协助查询"}
        row = convert_record(rec, 8, 500)
        self.assertIn("客服:我帮您查", row["dialogue"])
        self.assertEqual(row["topic"], "物流查询")
        self.assertEqual(row["summary"], "用户询问物流，客服协助查询")
        self.assertEqual(row["source_id"], 8)

    def test_clip(self):
        s, clipped = normalize_dialogue("用户:" + "长" * 1200 + "[SEP][CLS]客服:收到", 250)
        self.assertTrue(clipped)
        self.assertLessEqual(len(s), 250)
        self.assertTrue(s.endswith("客服:收到"))

    def test_rouge(self):
        x = rouge_scores(chars("物流延迟"), chars("物流延迟"), "")
        self.assertEqual(x["rouge1_f1"], 100)
        self.assertEqual(x["rougeL_f1"], 100)
        self.assertEqual(rouge_scores(chars("完全无关"), chars("物流延迟"), "")["rougeL_f1"], 0)

    def test_files_and_split_validation(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            src = root / "raw"
            src.mkdir()
            for name in ("train", "val", "test"):
                src.joinpath(f"{name}.json").write_text(json.dumps([
                    {"Dialogue": f"用户:{name}", "Topic": "咨询", "QASumm": "用户咨询"}
                ], ensure_ascii=False), encoding="utf8")
            stats = prepare(src, root / "out")
            self.assertEqual(stats["train"]["kept"], 1)
            self.assertTrue((root / "out/test.jsonl").exists())
            src.joinpath("test.json").write_text(src.joinpath("train.json").read_text(encoding="utf8"), encoding="utf8")
            with self.assertRaisesRegex(ValueError, "leakage"):
                prepare(src, root / "out")


if __name__ == "__main__":
    unittest.main()
