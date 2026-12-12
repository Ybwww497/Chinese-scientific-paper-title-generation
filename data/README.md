# 数据（不入库）

课程数据不提交到仓库。获取方式见根目录 README 的“数据”一节，下载后按下面放置：

```
data/
├── raw/          # 原始数据：train.jsonl、test.jsonl、sample_submission.csv
├── processed/    # B 的 data_split.py 输出：train.jsonl、val.jsonl（seed=42）
└── pref/         # C 的 build_pref_data.py 输出：pref_pairs.jsonl
```

接口约定：
- `processed/train.jsonl`、`processed/val.jsonl`：字段同原始数据（id, abstract, title）
- `pref/pref_pairs.jsonl`：每行 `{"id", "abstract", "chosen", "rejected"}`，chosen 的 ROUGE-L 高于 rejected
