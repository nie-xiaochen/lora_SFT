# 使用指南

以下命令均在仓库根目录执行。

## 环境与数据

使用 Python 3.10/3.11 和兼容 CUDA 的 PyTorch。安装训练与评估依赖：

```bash
pip install -r requirements.txt
pip install -r requirements-eval.txt
python -m csds_qlora.fetch_data
python -m csds_qlora.prepare_data
```

将 Qwen3-8B 下载到 `models/Qwen3-8B`。也可通过 `--model` 指定已有的本地模型目录。

TODS 的 CSDS-topic 数据使用 `Dialogue`、`Topic`、`QASumm` 三个字段；预处理保留原始划分，输出 `data/processed/{train,val,test}.jsonl` 及 `stats.json`。默认对话长度上限为 1800 字符，超长对话保留首尾内容。根据 `stats.json` 检查裁剪与去重数量。

| 数据划分 | 实验任务数 |
| --- | ---: |
| Train | 14,430 |
| Validation | 1,277 |
| Test | 1,232 |

测试任务来自 781 段不同对话。跨集合原始对话完全重复检查不等于语义近重复检查。

## 训练

| 参数 | 默认值 |
| --- | --- |
| Epoch | 4 |
| Micro batch | 2 |
| Gradient accumulation | 4 |
| Learning rate | 1e-4 |
| Max length | 2048 |
| LoRA rank / alpha | 16 / 32 |
| LoRA dropout | 0.05 |
| Quantization | 4-bit NF4 + double quant |
| Precision | BF16（支持时），否则 FP16 |
| Optimizer | paged AdamW 8-bit |

小规模训练：

```bash
python -m csds_qlora.train --train-limit 64 --val-limit 16 --max-steps 10 --output outputs/8b-smoke
```

正式训练：

```bash
python -m csds_qlora.train --model models/Qwen3-8B --output outputs/qwen3-8b-reproduce
```

训练仅对 completion 计算损失，每 Epoch 验证并选择最低验证损失的 Adapter。通过 `--resume-from-checkpoint` 指定已有 checkpoint 继续训练。

实验验证曲线：

| Epoch | Eval Loss | Token Accuracy |
| --- | ---: | ---: |
| 1 | 1.285676 | 68.19% |
| 2 | 1.273968 | 68.40% |
| 3 | 1.351288 | 67.85% |
| 4 | 1.453776 | 67.14% |

## 推理与评估

将已有的 V1 Adapter 放入 `outputs/qwen3-8b-4epoch`，或将下面的 `--adapter` 改为新训练输出路径。

```bash
python -m csds_qlora.evaluate --output results/8b_base
python -m csds_qlora.evaluate --adapter outputs/qwen3-8b-4epoch --output results/8b_qlora
python -m csds_qlora.score --predictions results/8b_base.jsonl --output results/8b_base_rich
python -m csds_qlora.score --predictions results/8b_qlora.jsonl --output results/8b_qlora_rich
python -m csds_qlora.compare results/8b_base_rich.metrics.json results/8b_qlora_rich.metrics.json --output results/8b_rich_comparison.json
```

推理采用非思考模式、贪心解码、最多生成 180 tokens。使用 `--limit` 可评估测试集前 N 条任务，两组需使用相同数据、顺序与解码参数。评估保存预测、生成元数据、逐样本评分及回归案例。

字符级 ROUGE 为去空白后的逐任务 Macro F1；词级 ROUGE 采用 jieba 分词；BLEU-4 采用 SacreBLEU 中文分词；chrF++ 使用 jieba 预分词。配对 Bootstrap 以任务为单位，不能替代对话聚类置信区间。可选 BERTScore：安装 `bert-score`，向评分命令传入 `--bertscore-model` 指定本地模型目录。

## Web 演示

```bash
pip install "gradio>=5.0,<7"
python -m csds_qlora.app --adapter outputs/qwen3-8b-4epoch
```

默认监听 `127.0.0.1:7860`。需要远程访问时可通过 SSH 端口转发，或在受保护的网络中设置 `--host` 和 `--port`。

## 测试

```bash
python -m unittest discover -s tests -v
```
