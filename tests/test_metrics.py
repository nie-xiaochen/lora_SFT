import unittest
from csds_qlora.metrics import chars, rouge_scores, percentiles, distinct_ratio
from csds_qlora.compare import paired_bootstrap_ci
from csds_qlora.prompts import training_record


class MetricsTests(unittest.TestCase):
    def test_whitespace(self):
        self.assertEqual(chars('中文 \n 摘要'), list('中文摘要'))

    def test_empty(self):
        self.assertEqual(rouge_scores([], [], 'char_'), {
            'char_rouge1_f1': 0, 'char_rouge2_f1': 0, 'char_rougeL_f1': 0})

    def test_order(self):
        scores = rouge_scores(list('甲乙'), list('乙甲'), '')
        self.assertEqual(scores['rouge1_f1'], 100)
        self.assertEqual(scores['rouge2_f1'], 0)
        self.assertEqual(scores['rougeL_f1'], 50)

    def test_diagnostics(self):
        self.assertEqual(percentiles([1, 3], .5), 2)
        self.assertIsNone(percentiles([], .5))
        self.assertEqual(distinct_ratio(['甲', '甲', '甲'], 2), .5)

    def test_bootstrap(self):
        self.assertEqual(paired_bootstrap_ci([3, 3], 20), [3, 3])
        with self.assertRaises(ValueError):
            paired_bootstrap_ci([3], 0)

    def test_training_prompt(self):
        class Tokenizer:
            eos_token = '<eos>'
            def apply_chat_template(self, messages, **kwargs):
                assert kwargs['enable_thinking'] is False
                return messages[-1]['content']
        row = training_record({'dialogue': '客服:收到', 'topic': '物流', 'summary': '已收到'}, Tokenizer())
        self.assertIn('指定话题：物流', row['prompt'])
        self.assertEqual(row['completion'], '已收到<eos>')
