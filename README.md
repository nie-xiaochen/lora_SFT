# Qwen3-8B + QLoRA：中文电商客服话题摘要（V1 最终实验）

> **项目状态：已完成 V1 训练、测试集对比评测及错误分析。** 本 README 记录实际实验结果，而不是尚未验证的预期效果。本文数据来自用户在 AutoDL 上的训练/评估日志及已保存的预测结果；此代码包未在当前环境重新运行 A100 训练。训练好的 LoRA Adapter 权重需在 AutoDL 上单独备份。

## 1. 项目简介

面向中文电商客服多轮对话，模型接收**完整客服对话 + 指定话题**，输出该话题的简洁摘要。使用公开的 **TODS/CSDS-topic 预处理版本**（`Dialogue`、`Topic`、`QASumm`），不是原始 CSDS 全字段格式。同一段对话可以有多个话题样本。

- **基座模型**：Qwen3-8B（对照组采用相同的 4-bit 量化加载）。
- **微调技术**：4-bit NF4 QLoRA、double quantization、BF16、LoRA r=16 / alpha=32。
- **训练硬件**：NVIDIA A100 40GB。
- **任务目标**：根据指定话题生成中文客服摘要；不是意图识别或事实三元组抽取任务。
- **训练过程**：训练 4 Epoch，依据验证集 Loss 选择 **Epoch 2 最优模型**。

### 最终成绩速览（完整测试集 1,232 条）

| 指标 | 原始 Qwen3-8B | QLoRA V1 | 提升（分） |
| --- | ---: | ---: | ---: |
| 字符级 ROUGE-1 F1 | 42.924 | 57.801 | +14.877 |
| 字符级 ROUGE-2 F1 | 24.253 | 41.789 | +17.537 |
| **字符级 ROUGE-L F1** | **34.145** | **53.222** | **+19.077** |
| 分词级 ROUGE-L F1 | 30.398 | 49.974 | +19.576 |
| BLEU-4（语料级） | 13.906 | 33.570 | +19.664 |
| chrF++（jieba 分词） | 21.125 | 31.748 | +10.623 |

**核心结果：ROUGE-L 从 34.14 提高到 53.22，提升约 19.08 个百分点；这不是 53.22% 的事实正确率。**

## 2. 数据来源与划分

来源：

- TODS 开源仓库：<https://github.com/xiaolinAndy/TODS> ，使用 `data/CSDS/topic/{train,val,test}.json`。
- CSDS 项目：<https://github.com/xiaolinAndy/CSDS>；相关论文：<https://aclanthology.org/2021.emnlp-main.365/>。
- 使用公开数据前仍需检查原项目许可要求，不默认具有商业授权。

| Split | 话题摘要任务数 |
| --- | ---: |
| Train | 14,430 |
| Validation | 1,277 |
| Test | 1,232 |

测试集中 **1,232 个话题任务对应 781 段不同客服对话**。检查结果：不同 split 之间完全相同、NFKC 等标准化后完全相同的对话交叉数均为 **0**；但尚未穷尽排查语义近重复，不能据此声称不存在任何形式的数据泄漏。

本代码包不重复分发 CSDS-topic 原始数据。下载、预处理入口为 `fetch_data.py`、`prepare_data.py`。如预处理脚本进行首尾裁剪，应检查 `stats.json` 中的裁剪统计，以免丢失末尾处理结果。

## 3. 最终 V1 训练配置

| 配置项 | 实际设置 |
| --- | --- |
| 基座 | Qwen3-8B |
| GPU | NVIDIA A100 40GB |
| 量化 | 4-bit NF4 + double quant |
| 计算精度 | BF16 |
| LoRA Rank / Alpha | 16 / 32 |
| LoRA Dropout | 0.05 |
| Learning Rate | 1e-4 |
| Micro Batch Size | 2 |
| Gradient Accumulation | 4 |
| Effective Batch Size | 8 |
| Max Sequence Length | 2048 tokens |
| 完成 Epoch | 4 |
| 验证与模型选择 | 每 Epoch 验证，按最低 Eval Loss 选择 |
| 推理 | 非思考模式、贪心解码、最多生成 180 tokens |

### 四轮验证集表现

| Epoch | Eval Loss（越低越好） | Token Accuracy（越高越好） |
| ---: | ---: | ---: |
| 1 | 1.285676 | 68.19% |
| **2（最佳）** | **1.273968** | **68.40%** |
| 3 | 1.351288 | 67.85% |
| 4 | 1.453776 | 67.14% |

第 2 轮验证集 Loss 最低；第 3～4 轮 Loss 上升，提示出现过拟合迹象。因此最终评估采用 **Epoch 2 最优 Adapter**，而不是最后一轮的权重。

AutoDL 上记录的最佳 Checkpoint：`outputs/qwen3-8b-4epoch/checkpoint-3608`。最佳权重另保存于 `outputs/qwen3-8b-4epoch/`；**本仓库不包含该目录的训练后权重**。

## 4. 完整测试集评测与诊断

以下均为相同 1,232 条测试样本、相同 Prompt、相同量化和解码设置下，原始模型与最优 Adapter 的对比。

| 评测项 | 原始 8B | QLoRA V1 |
| --- | ---: | ---: |
| 字符级 ROUGE-1 F1 | 42.924 | 57.801 |
| 字符级 ROUGE-2 F1 | 24.253 | 41.789 |
| 字符级 ROUGE-L F1 | 34.145 | 53.222 |
| 分词级 ROUGE-1 F1 | 37.285 | 53.430 |
| 分词级 ROUGE-2 F1 | 11.822 | 30.590 |
| 分词级 ROUGE-L F1 | 30.398 | 49.974 |
| BLEU-4（语料级） | 13.906 | 33.570 |
| chrF2 | 18.497 | 29.142 |
| chrF++（jieba） | 21.125 | 31.748 |
| 平均摘要长度（字符） | 75.975 | 41.659 |
| 平均参考摘要长度（字符） | 45.222 | 45.222 |
| 重复 Bigram 率 | 3.708% | 2.878% |
| 空摘要率 | 0% | 0% |
| 平均推理延迟 | 3.227s | 3.511s |
| P95 推理延迟 | 5.261s | 6.618s |

逐样本字符级 ROUGE-L：**1,060 条改善、2 条持平、170 条下降**。配对 Bootstrap 估计的 ROUGE-L 提升 **95% 置信区间约为 [18.08, 20.10] 分**。由于同一对话可能有多个话题，逐任务 Bootstrap 不等于完全独立对话层面的不确定性。

**指标定义**：字符级 ROUGE 是去空格后逐任务 Macro F1（百分制）；词级 ROUGE 使用中文分词；BLEU-4 和 chrF++ 为语料级指标。不同分词方式或实现的结果不能直接与论文或其他项目混比。

## 5. 错误分析与结论

模型的自动评测得分提升明显，但原始对话核查发现以下问题：

1. **最终状态误判**：部分摘要把客服中途的处理状态当作最后结论，例如实际已经申请成功却摘要成“尚未申请”或“不支持”。
2. **关键事实遗漏**：部分样本省略退款时效、具体处理动作等业务要点。
3. **指定话题偏离**：同一段对话针对不同话题的摘要，有时生成近乎相同内容。
4. **重复生成与标签噪声**：有极少数摘要重复，参考标签中也存在少量占位符残留。

**结论**：V1 已完成从训练、最优权重选择到完整测试集对照的有效 QLoRA 实验，明显改善了**摘要与参考答案的文本匹配表现**；但 ROUGE、BLEU、chrF **不能等同于事实准确率**，目前没有经过充分人工核实的事实正确率统计，也不能宣称已达到生产部署标准。

### Prompt 试验（补充，不是新一轮微调）

在另外 200 个验证任务上比较了不同推理提示词：

| Prompt | 字符级 ROUGE-L | BLEU-4 | 平均延迟 |
| --- | ---: | ---: | ---: |
| V1 原 Prompt | 51.490 | 31.019 | 3.427s |
| Final-first | 51.877 | 31.511 | 3.436s |
| Evidence-first | 51.109 | 29.640 | 11.187s |

Final-first 仅小幅改善自动指标，按对话聚类 Bootstrap 的 ROUGE-L 差值 95% CI 跨过 0，且人工核查仍见新的状态判断错误。**因此 V1 最终版本保留原 Prompt**。

## 6. 代码目录和使用方式

本打包仓库整合了早期通用项目脚本及 V1 的 **8B 训练/详细评测脚本参考副本**；以 AutoDL 上实际执行、保留日志的代码版本为最终复现依据。

```text
csds-qwen3-qlora/
├── README.md                 # 本文：Qwen3-8B V1 最终实验报告
├── fetch_data.py             # 下载 TODS/CSDS-topic
├── prepare_data.py           # 格式转换、划分检查、数据预处理
├── prompts.py                # 训练与推理统一 Prompt
├── train_8b.py               # Qwen3-8B QLoRA 训练（主实验参考脚本）
├── evaluate_rich.py          # 8B 推理、预测、耗时记录
├── score_rich.py             # 多维指标及逐样本评分
├── compare_rich.py           # Base 与 QLoRA 的指标对比
├── requirements.txt
├── requirements_eval.txt
├── docs/V1_experiment_report.md
├── results/V1_experiment_results.json
├── train.py                  # 早期 1.7B 示例脚本，非本次主实验
├── evaluate.py               # 早期简版评测脚本，默认 1.7B
├── app.py                    # 早期 UI 示例，使用前检查默认模型配置
└── tests/test_processing.py
```

### 环境与数据

推荐 Python 3.10/3.11 + NVIDIA CUDA，先按照 PyTorch 官方指引安装适配云实例 CUDA 的 PyTorch，再执行：

```bash
pip install -r requirements.txt
pip install -r requirements_eval.txt
python fetch_data.py
python prepare_data.py
python -m unittest discover -s tests -v
```

如本地已保存 Qwen3-8B（例如 `./models/Qwen3-8B`），可使用如下指令**重新运行同配置实验**。重新运行不保证与之前指标逐位一致，需固定模型版本、数据版本与依赖版本：

```bash
# 先在 AutoDL A100 上冒烟测试
python train_8b.py --model ./models/Qwen3-8B \
  --train-limit 64 --val-limit 16 --max-steps 10 \
  --batch-size 2 --grad-accum 4 --output outputs/8b-smoke

# 正式训练，必须运行在独立于原 V1 权重的目录中，避免覆盖已完成实验
python train_8b.py --model ./models/Qwen3-8B \
  --epochs 4 --batch-size 2 --grad-accum 4 \
  --learning-rate 1e-4 --max-length 2048 \
  --output outputs/qwen3-8b-reproduce
```

### 复评已备份的 V1 Adapter

若已将最佳权重保存在 `outputs/qwen3-8b-4epoch`，可在同一张 GPU 上重新评测：

```bash
python evaluate_rich.py --model ./models/Qwen3-8B \
  --output results/8b_base --max-new-tokens 180
python evaluate_rich.py --model ./models/Qwen3-8B \
  --adapter outputs/qwen3-8b-4epoch \
  --output results/8b_qlora --max-new-tokens 180

python score_rich.py --predictions results/8b_base.jsonl \
  --test data/processed/test.jsonl --output results/8b_base_rich
python score_rich.py --predictions results/8b_qlora.jsonl \
  --test data/processed/test.jsonl --output results/8b_qlora_rich
python compare_rich.py results/8b_base_rich.metrics.json \
  results/8b_qlora_rich.metrics.json \
  --output results/8b_rich_comparison.json
```

**注意**：原 V1 最佳权重 **并未包含在本代码 ZIP**；需要单独从 AutoDL 下载 `adapter_model.safetensors`、`adapter_config.json`、Tokenizer 相关文件与训练日志。不要误将本仓库的示例脚本认定为已在当前环境复现的完整原始运行记录。

## 7. 归档与复现说明

- `results/V1_experiment_results.json`：机器可读取的指标原始数值及训练配置。
- `docs/V1_experiment_report.md`：V1 实验报告、指标和已知限制。
- 测试预测与原始测试样本位于独立的 **V1 实验档案 ZIP**；本代码包为了保持轻量不重复附带。
- 提交 GitHub 时，不建议上传模型权重、原始客服数据、未经审核的敏感信息或巨大的训练缓存。

本 README 的“已完成训练与评测”均指先前 AutoDL 的实际 V1 运行结果，并非当前机器重新训练得到的结果。
