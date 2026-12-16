# 进度交接

本文件记录项目**当前做到哪一步、谁在做什么、下一步是什么**。项目功能说明见 [README.md](README.md)。

接手的人（组员或 AI 助手）先读这个文件。每完成一项、或者做出新决定，都在这里更新。

- 最后更新：2026-12-13
- 当前阶段：A 已在 CPU 迷你模型上跑通，B 已完成全量抽取式基线和本地自检，C 待开始。

## 关键日期

**团队内部目标：2026-12-23 完成全部实验和 Kaggle 最终提交，报告和 PPT 同步定稿。**

| 日期 | 事项 |
| --- | --- |
| 2026-12-13 | 三人完成 Kaggle 组队；B 提交第一版抽取式基线 |
| 2026-12-16 | **交接点 1**：A 把第一版 LoRA 模型交给 C |
| 2026-12-19 | **交接点 2**：C 把 DPO 偏好对数据交给 A |
| 2026-12-21 | DPO 训练完成，和纯 LoRA 在验证集上对比 |
| 2026-12-22 | 选验证集最高分的版本，Kaggle 最终提交 |
| 2026-12-23 | 报告、PPT 定稿；代码、日志、requirements.txt 整理完毕 |
| 第十五周课上 | 答辩（具体日期待确认） |
| 2027-01-13 12:00 | Kaggle 比赛截止，之后截 Private 榜 |
| 2027-01-15 12:00 | 压缩包提交截止（只剩补截图和打包） |

为了赶时间，规模对比只做 1.5B 和 3B，MBR 暂不做。

## 分工

| 成员 | 技术部分 | 交付物 |
| --- | --- | --- |
| A（组长） | Qwen 提示词测试、LoRA 微调、DPO 训练、vLLM 推理；Kaggle 正式提交；管理 4090 服务器 | `train_qwen_lora.py`、`train_dpo.py`、`infer_vllm.py`、最终提交、Private 榜截图；报告统稿 |
| B | 数据清洗、划分验证集、本地 ROUGE-L 评测、抽取式基线、提交自检、错误案例与事实一致性分析 | `data_split.py`、`metric.py`、`postprocess.py`、`baseline_extractive.py`、`check_submission.py`、错误案例表 |
| C | BART 对照组微调；Qwen 解码参数对比；DPO 偏好数据构造（生成候选、ROUGE 打分、划分好/差配对） | `train_bart.py`、`build_pref_data.py`、偏好对数据及统计、解码对比结果表；答辩 PPT 主笔 |

依赖关系：B 的 `metric.py` 和验证集最先完成，A 和 C 都要用。DPO 的顺序是：A 的 LoRA 模型 → C 生成候选、构造偏好对 → A 做 DPO 训练。

## 模块接口约定（改动前先在群里说）

A 的脚本已经按下面的接口写好，B、C 按这个实现，合入后就能直接接上：

| 模块 / 文件 | 负责人 | 接口 |
| --- | --- | --- |
| `src/metric.py` | B | `rouge_l(pred: str, ref: str) -> float`；`corpus_rouge_l(preds: list[str], refs: list[str]) -> float`（平均值）。规则：全角转半角、删空白和标点、按字符算 LCS 的 F1，空预测记 0 |
| `src/postprocess.py` | B | `clean_title(text: str) -> str`：取第一行非空文本，去掉“标题：”前缀；仅当一对引号或书名号包住整个标题时才去掉，`《易经》的商业伦理` 保持不变 |
| `data/processed/{train,val}.jsonl` | B | 从 `data/raw/train.jsonl` 按 seed=42 随机切约 5% 作验证集，字段不变（id, abstract, title） |
| `data/pref/pref_pairs.jsonl` | C | 每行 `{"id", "abstract", "chosen", "rejected"}`；只用训练集构造；chosen 的 ROUGE-L 高于 rejected，过滤分差太小的 |
| `src/prompts.py` | A | 提示模板，训练和推理共用。C 用 Qwen 生成候选、做解码对比时也要用它，不要另写模板 |

推理直接导入正式评测及后处理模块，空输出兜底已迁至 `postprocess.py`。A、C 先运行 `python src/data_split.py`，清洗后相同摘要分在同一集合，避免验证泄漏。训练集 300,905 条，验证集 15,837 条。

C 生成候选可以直接用 A 的推理脚本，不用重写生成代码：

```bash
python src/infer_vllm.py --config configs/infer_val.yaml \
    --set input_file=data/processed/train.jsonl --set adapter=outputs/qwen3b_lora_r16/adapter \
    --set n=8 --set temperature=0.8 --set top_p=0.95 --set run_name=pref_candidates \
    --set gpu_memory_utilization=0.3
# 结果：outputs/preds/pref_candidates/preds.jsonl，每行有 candidates（8 个已清洗的候选）、raw_candidates（模型原始输出）和 title（真实标题）
# build_pref_data.py 读这个文件，用 metric.rouge_l 打分，输出 data/pref/pref_pairs.jsonl
```

## 当前状态

### 已完成
- [x] 选题：团队作业二（中文科技论文标题生成）
- [x] 确定技术方案与分工（详见在线方案文档和 `团队作业二-方案与分工.docx`）
- [x] 确定算力：正式实验用实验室 4090 48GB（K8S 容器）
- [x] 建好 GitHub 仓库（公开），写好 README 和本文件
- [x] 【A】写好 `train_qwen_lora.py`、`train_dpo.py`、`infer_vllm.py` 及配置、`requirements.txt`、`.gitignore`
  - 已在 CPU 上用随机初始化的迷你 Qwen 模型 + 假数据跑通全流程：LoRA 训练 → 验证集推理评分 → 测试集生成提交文件 → DPO 训练 → 合并模型推理
  - 还没在 4090 上用真实数据跑过；vLLM 后端没有测过（测试环境无 GPU，只测了 HF 后端）

### 进行中 / 待办
- [ ] 【A】把 B、C 拉进 GitHub 仓库
- [ ] 【全员】Kaggle 组队完成；显示名称改为“学号-姓名”；团队名改为三人姓名
- [ ] 【A】确认组号已在“组队在线文档”登记；查清第十五周答辩日期
- [ ] 【A】实验室容器配环境（`pip install -r requirements.txt`），下载 Qwen2.5（1.5B / 3B）和 BART 权重
- [ ] 【A】在 4090 上先用小数据跑通：`--set max_train_samples=200`、`--set max_samples=50`，重点确认 vLLM 后端正常
- [ ] 【A】Qwen 零样本 / 少样本在验证集上评分（等 B 的验证集；之前可先用 raw 数据调试）
- [ ] 【A】在容器里给 C 开 SSH 用户（家目录放在持久卷上；建用户脚本存在持久卷上，容器重启后重跑）
- [x] 【B】完成清洗划分、评测、后处理、三种基线、提交自检和基线错误分析。仅用标准库。
- [ ] 【B】确认组队并在群内沟通后首次提交 Kaggle，主模型出结果后复跑错误分析。
- [ ] 【C】配 BART 训练环境，跑通小样本训练
- [ ] 【C】把自己用到的依赖补进 `requirements.txt`

## 已做的决定（及原因）

| 决定 | 原因 |
| --- | --- |
| 主力模型用 Qwen2.5-3B-Instruct + LoRA，bf16，不量化 | 3B 是规则允许的上限；4090 48GB 放得下 bf16 LoRA，效果比 4bit QLoRA 好 |
| BART 只作对照组，不作为最终提交 | 用来证明主力方法的效果；不过最终提交以验证集分数为准 |
| 加 DPO 偏好优化，偏好对用 ROUGE-L 和真实标题自动打分构造，不靠人工标注 | 直接优化评测指标；仍然只训练 LoRA 参数，不违反“禁止全参数微调” |
| 偏好对只用训练集构造 | 验证集要留给公平评估，测试集没有标签 |
| 验证集从 train 中按 seed=42 切出约 5% | 三条路线在同一个验证集上比，分数才可比 |
| 清洗和划分以脚本为准，大家各自运行；只有模型权重用网盘传 | 作业要求从原始数据可复现 |
| 数据、权重、checkpoint 不入库 | 体积大，课程数据不宜公开 |
| 组队完成前谁都不提交 Kaggle | 合并团队时提交次数会被合并计算 |
| 内部目标定为 12/23 全部完成；规模对比只做 1.5B / 3B，MBR 暂不做 | 组长决定提前完成；压缩排期后砍掉次要实验 |

## 待解决的问题

- 第十五周答辩的具体日期？如果早于 12/23，时间表要再提前
- 向量检索模型（如 bge-small-zh）用于检索增强提示，是否受“3B 以内”的限制？需要问助教
- MBR 解码和跨模型（BART + Qwen）融合：为赶 12/23 暂不做；如果时间有富余再加
- 答辩 PPT 主笔是否从 C 换成 B，以平衡工作量？

## 实验记录

统一使用 seed=42 验证集。基线见 [分析记录](results/baseline.md)。

| 日期 | 实验 | 模型 / 关键设置 | 验证集 ROUGE-L | Kaggle Public | 负责人 | 日志 |
| --- | --- | --- | --- | --- | --- | --- |
| 2026-12-13 | 抽取式 | TextRank | 0.357461 | 未提交 | B | logs/20261213_1514_baseline_val.log |
| 2026-12-13 | 抽取式 | TF-IDF | 0.313188 | 未提交 | B | 同上 |
| 2026-12-13 | 抽取式 | 首个有效分句 | 0.342534 | 未提交 | B | 同上 |

## 分支与提交流程

**不要直接往 main 推代码。** 每个功能在自己的分支上开发，通过 Pull Request 合并到 main。

```bash
# 1. 第一次：克隆仓库
git clone https://github.com/Ybwww497/Chinese-scientific-paper-title-generation.git

# 2. 每次开始一个新功能：从最新的 main 拉分支
git checkout main
git pull
git checkout -b b/metric        # 命名：成员字母/功能，如 b/metric、c/bart、a/qwen-lora

# 3. 写代码、提交、推送自己的分支
git add .
git commit -m "新增 ROUGE-L 评测脚本"
git push -u origin b/metric

# 4. 在 GitHub 上开 Pull Request 合并到 main，并在群里说一声
```

规则：
- 一个功能一个分支，做完尽快合并，不要攒一大堆改动
- 合并后删掉该分支；下一个功能从最新的 main 重新拉分支
- 开始工作前先 `git pull`，减少冲突
- 改了本文件的进度，和代码放在同一个 PR 里提交
- 提交前确认没有误加数据、模型权重或密钥（`git status` 看一眼）
- 在 Windows 上不要用 PowerShell 的 `echo ... >> 文件` 改文本文件：它会以 UTF-16 写入，把 UTF-8 文件弄乱，直接用编辑器修改

## 更新本文件的约定

- 完成待办就打勾，并在“实验记录”里补结果
- 新的决定写进“已做的决定”，并写明原因
- 修改“最后更新”日期
- 和其他代码改动一起提交，commit 信息里写清改了什么
