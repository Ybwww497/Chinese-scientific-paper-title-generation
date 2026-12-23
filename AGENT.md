# 进度交接

本文件记录项目**当前做到哪一步、谁在做什么、下一步是什么**。项目功能说明见 [README.md](README.md)。

接手的人（组员或 AI 助手）先读这个文件。每完成一项、或者做出新决定，都在这里更新。

- 最后更新：2026-12-22
- 当前阶段：C 的技术交付已复核，A 已完成 v1 DPO 和全量验证，待确认最终模型。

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

推理直接导入正式评测及后处理模块，空输出兜底已迁至 `postprocess.py`。A、C 先运行 `python src/data_split.py`，按 data_split.py 的既定规则划分。按 metric.normalize 复核，9 条验证摘要与 SFT 重合，排除后原版 v1 分数为 0.624126，正式对照沿用完整验证集。训练集 300,905 条，验证集 15,837 条。

C 获授权后，使用 README 中的 v1 环境和适配器。先运行 `python src/prepare_v1.py` 生成去重候选池，确认前 200 条输出正常后再跑全量。

```bash
bash scripts/v1.sh smoke
bash scripts/v1.sh full
# 结果：outputs/preds/pref_candidates/preds.jsonl，每行有 candidates（8 个已清洗的候选）、raw_candidates（模型原始输出）和 title（真实标题）
# build_pref_data.py 读这个文件，用 metric.rouge_l 打分，输出 data/pref/pref_pairs.jsonl
```

## 当前状态

### 已完成
- [x] 【A】v1 全量 LoRA 训练、验证和错误分析完成。审核材料保存在本地 outputs/v1_review.csv，C 已使用相同适配器构建偏好对。
- [x] 【A】完成 Qwen 三组完整验证集对照（15,837 条）。迁移前的 3B 零样本推理中断，已从头重跑。
- [x] 【A】4090 小样本 LoRA、双后端验证、测试 CSV 和 DPO 合并加载通过。
- [x] 【A】独立环境配置完成，Qwen 3B 和 1.5B 权重 SHA-256 校验通过，BART 已下载。
- [x] 【A】4090 服务器复核划分与基线，seed=42 打乱训练集，SFT 280,905 条，偏好池 20,000 条，与验证集 ID 无交集。
- [x] 选题：团队作业二（中文科技论文标题生成）
- [x] 确定技术方案与分工（详见在线方案文档和 `团队作业二-方案与分工.docx`）
- [x] 确定算力：正式实验用实验室 4090 48GB（K8S 容器）
- [x] 建好 GitHub 仓库（公开），写好 README 和本文件
- [x] 【A】写好 `train_qwen_lora.py`、`train_dpo.py`、`infer_vllm.py` 及配置、`requirements.txt`、`.gitignore`
  - 已在 CPU 上用随机初始化的迷你 Qwen 模型 + 假数据跑通全流程：LoRA 训练 → 验证集推理评分 → 测试集生成提交文件 → DPO 训练 → 合并模型推理
  - 还没在 4090 上用真实数据跑过；vLLM 后端没有测过（测试环境无 GPU，只测了 HF 后端）

### 进行中 / 待办
- 【A】小样本测试曾暂停。首次训练远程内核信任检查失败，USE_HUB_KERNELS=NO 后训练成功。vLLM 加载 LoRA 推理连续三次 CUDA OOM（显存比例 0.85、0.45、0.4，第三次启用 eager、16 序列、2048 tokens）。固定 KV cache 为 1 GiB 后成功。日志见 outputs/debug_val_oom.log、outputs/debug_val_045.log、outputs/debug_val.log。
- [ ] 【A】把 B、C 拉进 GitHub 仓库
- [ ] 【全员】Kaggle 组队完成；显示名称改为“学号-姓名”；团队名改为三人姓名
- [ ] 【A】确认组号已在“组队在线文档”登记；查清第十五周答辩日期
- [ ] 【A】在容器里给 C 开 SSH 用户（家目录放在持久卷上；建用户脚本存在持久卷上，容器重启后重跑）
- [x] 【B】完成清洗划分、评测、后处理、三种基线、提交自检和基线错误分析。仅用标准库。
- [ ] 【B】确认组队并在群内沟通后首次提交 Kaggle，主模型出结果后复跑错误分析。
- [x] 【C】BART 20k、解码对比和偏好对构造已复核。详见 [交接记录](results/dpo_v1.md)。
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
| 2026-12-22 | Qwen 3B DPO v1 | 19697 对，1 轮，贪心验证 15837 条 | 0.636169 | 未提交 | A | results/dpo_v1.md |
| 2026-12-22 | BART 原始标签复评 | 20k 训练，15837 条验证 | 0.567816 | 未提交 | C / A | results/dpo_v1.md |
| 2026-12-16 | v1 清洗更新复测 | 280905 条 1 轮，贪心，验证 15837 条，20.6 分钟，整卡峰值 8243 MiB。同批原始输出新旧清洗差异 422 条，逐条分数一致 | 0.623874 | 未提交 | A | logs/v1/20261216_1542_val_v1_clean.log |
| 2026-12-16 | 偏好池试跑 | 200 条，每条采样 8 个，温度 0.8，top_p 0.95，199 条存在严格分差，4.3 分钟 | 非验证集 | 未提交 | A | logs/v1/20261216_1604_pref_v1_smoke.log |
| 2026-12-16 | Qwen 3B LoRA v1 首次训练 | batch 8×2，第 1300 步后 OOM，26.3 分钟，峰值 43.9 GB | 未评分 | 未提交 | A | logs/v1/20261216_0600_qwen3b_lora_v1.log，outputs/v1_oom.log |
| 2026-12-16 | Qwen 3B LoRA v1 | 280905 条 1 轮，r=16，从第 1000 步以 batch 4×4 恢复，368.6 分钟，峰值 25.2 GB，贪心生成 19.5 分钟，整卡峰值 8435 MiB，验证 15837 条 | 0.624194 | 未提交 | A | logs/v1/20261216_0634_qwen3b_lora_v1.log，logs/v1/20261216_1250_val_3b_lora_v1.log |
| 2026-12-16 | Qwen 3b_zeroshot | 无训练，贪心，生成 7.5 分钟，整卡峰值 8059 MiB | 0.555890 | 未提交 | A | logs/v1/20261216_0536_val_3b_zeroshot.log |
| 2026-12-16 | Qwen 3b_fewshot3 | 无训练，贪心，生成 8.1 分钟，整卡峰值 8059 MiB | 0.575439 | 未提交 | A | logs/v1/20261216_0544_val_3b_fewshot3.log |
| 2026-12-16 | Qwen 1.5b_zeroshot | 无训练，贪心，生成 6.3 分钟，整卡峰值 5093 MiB | 0.573298 | 未提交 | A | logs/v1/20261216_0553_val_1.5b_zeroshot.log |
| 2026-12-16 | 断点恢复与测速 | 5 步中断后恢复至 10 步。3000 条 1 轮，batch 8×2，21.05 条/秒，142.5 秒，峰值 42.9 GB。预计全量 280905 条每轮 3.71 小时，v1 选 1 轮，v2 待审核后计划 2 轮 | 未评分 | 未提交 | A | outputs/resume.log，outputs/speed.log |
| 2026-12-16 | 小样本验证（50 条） | 200 条 LoRA 2 轮，vLLM / HF 贪心，42 条一致 | 0.602360 / 0.607451 | 未提交 | A | outputs/debug_kv.log，outputs/debug_val_hf.log |
| 2026-12-16 | DPO 测试（50 条） | 100 对，1 轮，合并后贪心 | 0.602579 | 未提交 | A | outputs/debug_dpo.log，outputs/debug_dpo_val.log |
| 2026-12-15 | 基线复核 | 首句 / TF-IDF / TextRank，验证集 15,837 条 | 0.342534 / 0.313188 / 0.357461 | 未提交 | A | logs/v1/20261215_1924_baseline_val.log |
| 2026-12-15 | 环境检查 | RTX 4090，torch 2.14.0，CUDA 13.0，bf16 可用，vLLM 0.35.0 | 未评分 | 未提交 | A | outputs/cuda.log，outputs/hash.log |
| 2026-12-15 | LoRA 测试 | Qwen 3B，200 条，2 轮，30.05 秒，峰值 35.4 GB，train_loss 1.138，贪心推理失败 | 未评分 | 未提交 | A | outputs/debug2.log |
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
