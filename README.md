# Qwen3-8B QLoRA 客服话题摘要

基于 Qwen3-8B 的中文电商客服对话摘要项目。给定多轮客服对话和指定话题，模型生成简洁的中文摘要。使用 TODS/CSDS-topic 数据集，通过 4-bit QLoRA 进行监督微调（SFT）。

## 核心功能

- 客服对话清洗、话题摘要样本构建与跨集合重复检查
- NF4 双重量化、LoRA 微调及验证集最优 Checkpoint 选择
- 基座模型与 Adapter 的统一推理、自动评估及配对 Bootstrap 分析
- Gradio 交互式摘要演示

## 实验结果

在 CSDS-topic 测试集的 1,232 个话题任务上，使用相同量化、提示词和贪心解码设置对比基座模型与最优 Adapter。

| 指标（百分制） | Qwen3-8B | QLoRA | 提升 |
| --- | ---: | ---: | ---: |
| 字符级 ROUGE-1 F1 | 42.924 | 57.801 | +14.877 |
| 字符级 ROUGE-2 F1 | 24.253 | 41.789 | +17.537 |
| 字符级 ROUGE-L F1 | 34.145 | 53.222 | +19.077 |
| 分词级 ROUGE-L F1 | 30.398 | 49.974 | +19.576 |
| BLEU-4 | 13.906 | 33.570 | +19.664 |
| chrF++ | 21.125 | 31.748 | +10.623 |

训练采用单卡 A100 40GB、4 Epoch、LoRA rank 16 / alpha 32，按最低验证损失选择 Epoch 2 权重。字符级 ROUGE-L 的逐任务胜/平/负为 1060/2/170。

完整配置与实验数据见 [实验记录](results/V1_experiment_results.json)。指标衡量摘要与参考答案的文本匹配程度，不等同于事实正确率。常见错误包括最终处理状态误判、关键事实遗漏、话题偏离与重复生成。

在另取的 200 个验证任务上，Final-first 与 Evidence-first 提示词的字符级 ROUGE-L 分别为 51.877 和 51.109，原提示词为 51.490；Final-first 的对话聚类 Bootstrap 差值置信区间跨越 0，因此主实验保留原提示词。

## 快速开始

环境：Python 3.10/3.11、NVIDIA CUDA GPU。先安装与 CUDA 环境匹配的 [PyTorch](https://pytorch.org/get-started/locally/)。

```bash
pip install -r requirements.txt
python -m csds_qlora.fetch_data
python -m csds_qlora.prepare_data
```

将 Qwen3-8B 模型下载至 `models/Qwen3-8B`，执行训练：

```bash
python -m csds_qlora.train --model models/Qwen3-8B --output outputs/qwen3-8b-reproduce
```

评估与演示的完整命令见 [使用指南](docs/usage.md)。

## 项目结构

```text
lora_SFT/
├── csds_qlora/     # 数据处理、训练、推理、评估与演示
├── docs/           # 使用指南
├── results/        # 实验指标
├── tests/          # 单元测试
├── requirements.txt
└── requirements-eval.txt
```

## 数据与模型来源

- [Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B)
- [TODS](https://github.com/xiaolinAndy/TODS)：`data/CSDS/topic/{train,val,test}.json`
- [CSDS](https://github.com/xiaolinAndy/CSDS) · [论文](https://aclanthology.org/2021.emnlp-main.365/)

数据及模型的使用遵循各自的许可条款。
