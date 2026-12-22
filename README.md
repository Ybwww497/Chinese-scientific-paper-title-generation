# 中文科技论文标题生成（Chinese-scientific-paper-title-generation）

2026《机器学习》团队作业二。输入一篇中文科技论文的摘要，生成这篇论文的标题。

- **评测指标**：字符级 ROUGE-L F1。先全角转半角，删除空白和标点，再按字符计算最长公共子序列；预测为空记 0 分
- **比赛平台**：Kaggle（课程私有比赛），最终成绩以 Private 榜为准
- **团队**：3 人，分工见 [AGENT.md](AGENT.md)
- **时间**：团队内部目标是 2026-12-23 完成全部实验和最终提交。各阶段日期和当前进度见 [AGENT.md](AGENT.md)

## 方法概览

| 阶段 | 方法 | 角色 |
| --- | --- | --- |
| 基线 | 抽取式：首句 / TextRank / TF-IDF 选句，截到 8–40 字 | 不用训练；用来跑通提交流程，也给空输出兜底 |
| 对照组 | `fnlp/bart-base-chinese` 微调 | 和主力方法做对比 |
| 主力 | `Qwen2.5-3B-Instruct` + LoRA 微调（bf16） | 主力提交 |
| 增强 | 在 LoRA 模型上做 DPO 偏好优化，偏好对用 ROUGE-L 自动构造 | 验证集上有提升就用于提交 |
| 解码 | greedy / beam search / 长度惩罚 / no_repeat_ngram 对比 | 找出最优的生成设置 |

规模对比做 Qwen2.5-1.5B 和 3B。MBR 解码暂不做，时间有富余再加。

最终提交用**验证集 ROUGE-L 最高**的那一版。

### 作业规则（必须遵守）

- 允许：抽取式方法、中文 BART / T5 微调、0.5B–3B 开源大模型推理或 LoRA / QLoRA 微调
- 禁止：全参数微调大模型；调用在线大模型 API；使用超过 3B 的大模型

## 目录结构

A 已完成 v1 训练，B 已完成全量基线，C 的 BART 和偏好数据复核步骤见[实验记录](results/decoding_comparison.md)。

```
title-generation/
├── README.md              # 项目说明（本文件）
├── AGENT.md               # 进度交接：当前状态、分工、待办
├── requirements.txt       # ✅ 依赖
├── .gitignore             # ✅ 数据、模型、输出不入库
├── data/README.md         # ✅ 数据放置方式和接口约定（数据本身不入库）
├── configs/
│   ├── qwen_lora.yaml         # ✅ LoRA 训练配置
│   ├── dpo.yaml               # ✅ DPO 训练配置
│   ├── infer_val.yaml         # ✅ 验证集推理 + 评分
│   └── infer_test.yaml        # ✅ 测试集推理 -> 提交文件
├── src/
│   ├── common.py              # ✅ 配置读取、日志（写到 logs/）、随机种子、资源统计
│   ├── prompts.py             # ✅ 提示模板（训练和推理共用，改了要重新训练）
│   ├── train_qwen_lora.py     # ✅ Qwen LoRA 微调（A）
│   ├── train_dpo.py           # ✅ DPO 训练（A）
│   ├── infer_vllm.py          # ✅ 批量推理：vLLM / HF 两种后端（A）
│   ├── data_split.py          # ✅ 划分训练集 / 验证集，seed=42（B）
│   ├── metric.py              # ✅ 本地 ROUGE-L，规则与官方一致（B）
│   ├── postprocess.py         # ✅ 去掉“标题：”前缀、引号、换行等（B）
│   ├── baseline_extractive.py # ✅ 抽取式基线（B）
│   ├── check_submission.py    # ✅ 提交前自检（B）
│   ├── analyze_errors.py      # 验证集错误案例和事实复核（B）
│   ├── train_bart.py          # BART 对照组（C）
│   └── build_pref_data.py     # 生成候选 + ROUGE 打分，构造 DPO 偏好对（C）
├── logs/                  # 训练 / 推理日志，脚本自动写入（作业要求提交）
├── outputs/               # 模型适配器、预测结果（不入库）
├── results/               # 实验结果表、错误案例
└── submissions/           # 每次提交 Kaggle 的 csv
```

## 数据

数据不放进仓库。获取方式（两种来源内容相同）：

- 北航云盘 `group_task2_title_course`（链接见课程作业说明，2027-02-01 失效）
- 智算平台共享目录 `/share/data/group/group_task2`

下载后放到 `data/raw/`：

```
data/raw/
├── train.jsonl            # {"id", "abstract", "title"}
├── test.jsonl             # {"id", "abstract"}
├── sample_submission.csv
└── README.md
```

## 环境

- Python 3.10+，PyTorch（CUDA 版）
- 主要依赖：`transformers>=5.23`、`peft`、`trl>=1.0`、`datasets`、`vllm`（只支持 Linux）
- 正式实验用实验室 RTX 4090 48GB（K8S 容器）；调试和 BART 可以用个人显卡或 Kaggle Notebook
- 国内下载模型可设 `HF_ENDPOINT=https://hf-mirror.com`，或从 ModelScope 下载

```bash
pip install -r requirements.txt
pip freeze > requirements.lock.txt   # 记录实际安装的精确版本，写报告用
```

## 运行流程

所有脚本从仓库根目录运行。B 的脚本只需 Python 3.10+ 标准库。模型训练和推理用 `--config` 指定配置，用 `--set 键=值` 临时覆盖配置（可重复）。配置里的相对路径都相对于仓库根目录。每次运行会自动在 `logs/` 写一份带时间戳的日志，记录配置、显卡、库版本、耗时和显存峰值。

```bash
# 1. 划分验证集（B，种子固定为 42）
python src/data_split.py --input data/raw/train.jsonl --output data/processed/ --seed 42

# 2. 比较抽取式基线并生成验证集案例，再用本次得分最高的 TextRank 生成测试提交
python src/baseline_extractive.py --input data/processed/val.jsonl --method all
python src/analyze_errors.py --preds outputs/preds/baseline_textrank/preds.jsonl
python src/baseline_extractive.py --input data/raw/test.jsonl --output submissions/ --method textrank
python src/check_submission.py --sub submissions/baseline_textrank.csv --test data/raw/test.jsonl

# 3. Qwen 零样本 / 少样本（验证集评分）
python src/infer_vllm.py --config configs/infer_val.yaml --set run_name=val_zeroshot
python src/infer_vllm.py --config configs/infer_val.yaml --set few_shot_k=3 --set run_name=val_fewshot3

# 4. LoRA 微调 -> outputs/qwen3b_lora_r16/adapter，然后在验证集上评分
python src/train_qwen_lora.py --config configs/qwen_lora.yaml
python src/infer_vllm.py --config configs/infer_val.yaml \
    --set adapter=outputs/qwen3b_lora_r16/adapter --set run_name=val_lora_r16

# 5. DPO（默认使用 v1 adapter、pref_pool_clean.jsonl 及重建后的 pref_pairs.jsonl，见实验记录）-> outputs/qwen3b_dpo/merged
python src/train_dpo.py --config configs/dpo.yaml
python src/infer_vllm.py --config configs/infer_val.yaml \
    --set base_model=outputs/qwen3b_dpo/merged --set run_name=val_dpo

# 6. 测试集 -> 提交文件（用验证集上最好的那个模型）
python src/infer_vllm.py --config configs/infer_test.yaml --set adapter=outputs/qwen3b_lora_r16/adapter
python src/check_submission.py --sub submissions/submission_lora_r16.csv --test data/raw/test.jsonl

# BART 对照组、偏好对构造（C，使用 v1 划分）
python src/train_bart.py --config configs/bart.yaml
python src/build_pref_data.py --config configs/pref.yaml
```

调试技巧：
- 先用小数据跑通：`--set max_train_samples=200`、`--set max_samples=50`
- Windows / 没有 vLLM 时用 HF 后端：`--set backend=hf`；beam search 也只能用 HF 后端（`--set num_beams=4`）
- 显存不够时：训练加 `--set activation_checkpointing=true`；推理默认固定 1 GiB KV 缓存，若按比例分配请同时传入 `--set kv_cache_memory_bytes=null --set gpu_memory_utilization=0.3`
- 推理结果在 `outputs/preds/<run_name>/`：`preds.jsonl`（每条的预测、候选和模型原始输出 `raw_candidates`）、`metrics.json`（验证集 ROUGE-L）

## 提交格式

`submission.csv`，UTF-8 编码，包含 `id,title` 两列：

- `id` 必须完整覆盖 `test.jsonl`，不能缺行、重复或多出编号
- `title` 只占一行，建议 8–40 个汉字；逗号、引号按标准 CSV 规则转义（用 pandas `to_csv` 会自动处理）

## 约定

- 数据、模型权重、checkpoint、密钥都**不入库**
- 每次训练 / 推理的日志存到 `logs/`，文件名带日期和实验名，例如 `20261218_qwen3b_lora_r16.log`；日志里记录显卡、耗时、显存峰值和随机种子
- 提交 Kaggle 前必须先通过 `check_submission.py`，并在群里说一声

## 4090 服务器 v1 实验复现

在仓库根目录使用独立 Python 3.11 环境，安装 `pip install -r requirements.lock.txt`，将 Qwen2.5-3B-Instruct 放在 `models/Qwen2.5-3B-Instruct/`。脚本使用本地权重和当前环境的 Python。运行前检查 GPU 是否空闲。

```bash
python src/data_split.py
python src/prepare_v1.py
bash scripts/v1.sh train
# 中断后可用 bash scripts/v1.sh resume outputs/qwen3b_lora_v1/checkpoints/checkpoint-1000
bash scripts/v1.sh val
```

训练集按 seed=42 打乱，前 280,905 条用于 SFT，后 20,000 条留作候选池。按 metric.normalize 排除与 SFT 或验证集重复的摘要后，候选池剩 19,988 条。候选生成步骤见 AGENT.md。

原始训练单卡批量 8、梯度累积 2，显存不足后从第 1,000 步以批量 4、累积 4 恢复。复现脚本从头使用后一组设置，等效批量 16，不保证逐条输出完全相同。正式日志的脱敏副本见 `logs/v1/`，原始日志可能包含课程数据，请勿直接上传。
