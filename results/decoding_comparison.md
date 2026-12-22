# C 阶段实验记录

Qwen 完整验证集结果使用 `data/processed/val.jsonl` 和项目统一的字符级 ROUGE-L F1。Qwen 推理使用 `outputs/qwen3b_lora_v1/adapter`，随机种子为 42。

## Qwen 解码与模型对比

| 实验 | 后端 | 关键设置 | 样本数 | ROUGE-L F1 | 平均预测标题长度 |
| --- | --- | --- | ---: | ---: | ---: |
| Qwen 3B 零样本 | vLLM | greedy | 15,837 | 0.5559 | 16.32 |
| Qwen 3B 少样本 | vLLM | 3-shot、greedy | 15,837 | 0.5754 | 18.09 |
| Qwen 3B LoRA | vLLM | greedy | 15,837 | 0.6242 | 17.62 |
| Qwen 3B LoRA | vLLM | temperature=0.8、top_p=0.95 | 15,837 | 0.5814 | 17.96 |
| Qwen 3B LoRA | HF | beam=4、length_penalty=1.0、no_repeat_ngram_size=3 | 200 | 0.4991 | 17.85 |

beam4 的评估范围为 200 条 smoke 样本，用于确认 HF 解码接口和参数可用。完整验证集横向比较采用前四项结果，其中 LoRA greedy 得分最高，DPO 后续推理可优先以 greedy 作为基线。

## BART 对照组

使用 `fnlp/bart-base-chinese`，在 `data/processed/train_sft.jsonl` 的前 20,000 条上训练 1 个 epoch，摘要截断到 256 tokens，验证集使用 beam=4 生成。

| 实验 | 训练样本数 | 验证样本数 | ROUGE-L F1 | 平均预测标题长度 |
| --- | ---: | ---: | ---: | ---: |
| BART 20k | 20,000 | 15,837 | 0.5678（旧标签，待重算） | 31.97 |

旧分数使用分词后重新解码的标签。正式比较须按 ID 用原始验证标题重算。配置已对齐训练集、样本量、轮数和输入长度，其他运行参数以当时日志为准。

## DPO 偏好数据（旧池统计，待重建）

候选生成使用 Qwen3B LoRA、temperature=0.8、top_p=0.95，每篇摘要生成 8 个候选。候选来自 `data/processed/train_pref_pool.jsonl`，该数据池与 Qwen SFT 训练集分开。

- 候选样本数为 20,000
- 保留偏好对为 19,709
- 因分差过小过滤 209 条
- 因有效候选不足过滤 82 条
- 平均 chosen ROUGE-L 为 0.7286
- 平均 rejected ROUGE-L 为 0.4172
- 平均分差为 0.3115
- 所有输出行都满足 `ROUGE-L(chosen) > ROUGE-L(rejected)`

偏好文件为 `data/pref/pref_pairs.jsonl`，统计文件为 `data/pref/pref_pairs.stats.json`。两者按仓库 `.gitignore` 作为本地数据产物保存。

## 复核与交接

在仓库根目录运行。先确认本地有原始划分、v1 适配器及预测文件。prepare_v1 会重建三个派生数据集，构造脚本会替换旧配对和统计，请先保留需要的旧版本。

```bash
python src/rescore_bart.py outputs/bart_v1_20k_retry/preds.jsonl
python src/prepare_v1.py
python src/build_pref_data.py --config configs/pref.yaml --set candidate_file=outputs/preds/pref_candidates_v1/preds.jsonl
```

旧候选来自同一轮划分时可复用。核对清洗池为 19,988 条、未覆盖数为 0，记录新统计。缺少旧候选时运行 `bash scripts/v1.sh full` 后用默认 pref.yaml 构造。A 需同步清洗池和新配对，使用 v1 适配器。先运行小样本联调，再开始正式训练。

```bash
python src/train_dpo.py --config configs/dpo.yaml --set max_train_samples=32 --set run_name=dpo_smoke_clean
```
