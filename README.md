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

下面是计划中的结构，代码还在编写中：

```
title-generation/
├── README.md              # 项目说明（本文件）
├── AGENT.md               # 进度交接：当前状态、分工、待办
├── requirements.txt       # 依赖版本
├── data/                  # 数据不入库，只放 README 说明数据来源
├── src/
│   ├── data_split.py          # 划分训练集 / 验证集（固定随机种子）
│   ├── metric.py              # 本地 ROUGE-L，规则与官方评测一致
│   ├── postprocess.py         # 去掉“标题：”前缀、引号、换行，截断过长输出
│   ├── baseline_extractive.py # 抽取式基线
│   ├── train_bart.py          # BART 对照组微调
│   ├── train_qwen_lora.py     # Qwen LoRA 微调
│   ├── build_pref_data.py     # 生成候选 + ROUGE 打分，构造 DPO 偏好对
│   ├── train_dpo.py           # DPO 训练
│   ├── infer_vllm.py          # vLLM 批量推理
│   └── check_submission.py    # 提交前自检
├── configs/               # 实验超参配置
├── scripts/               # 一键运行脚本
├── logs/                  # 训练 / 推理日志（作业要求提交）
├── results/               # 实验结果表、错误案例
└── submissions/           # 每次提交 Kaggle 的 csv，按日期命名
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
- 主要依赖：`transformers`、`peft`、`trl`、`datasets`、`vllm`、`jieba`
- 正式实验用实验室 RTX 4090 48GB（K8S 容器）；调试和 BART 可以用个人显卡或 Kaggle Notebook
- 国内下载模型可设 `HF_ENDPOINT=https://hf-mirror.com`，或从 ModelScope 下载

```bash
pip install -r requirements.txt   # requirements.txt 待补充
```

## 运行流程

脚本还在编写中，下面是计划的命令，参数以最终脚本为准：

```bash
# 1. 划分验证集（种子固定为 42，保证每个人切出的验证集相同）
python src/data_split.py --input data/raw/train.jsonl --output data/processed/ --seed 42

# 2. 抽取式基线
python src/baseline_extractive.py --input data/raw/test.jsonl --output submissions/

# 3. 训练
python src/train_bart.py        --config configs/bart.yaml
python src/train_qwen_lora.py   --config configs/qwen_lora.yaml
python src/build_pref_data.py   --config configs/pref.yaml
python src/train_dpo.py         --config configs/dpo.yaml

# 4. 推理与提交
python src/infer_vllm.py        --config configs/infer.yaml
python src/check_submission.py  --sub submissions/xxx.csv --test data/raw/test.jsonl
```

## 提交格式

`submission.csv`，UTF-8 编码，包含 `id,title` 两列：

- `id` 必须完整覆盖 `test.jsonl`，不能缺行、重复或多出编号
- `title` 只占一行，建议 8–40 个汉字；逗号、引号按标准 CSV 规则转义（用 pandas `to_csv` 会自动处理）

## 约定

- 数据、模型权重、checkpoint、密钥都**不入库**
- 每次训练 / 推理的日志存到 `logs/`，文件名带日期和实验名，例如 `20261218_qwen3b_lora_r16.log`；日志里记录显卡、耗时、显存峰值和随机种子
- 提交 Kaggle 前必须先通过 `check_submission.py`，并在群里说一声
