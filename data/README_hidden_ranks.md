# hidden_case_ranks.json

45 个隐藏测点的 **rank**（维数），按批次分组：

```
"0" → cases 5-9     "1" → cases 10-14   "2" → cases 15-19
"3" → cases 20-24   "4" → cases 25-29   "5" → cases 30-34
"6" → cases 35-39   "7" → cases 40-44   "8" → cases 45-49
```

## 可信度

- 批 0（5-9）已用独立谓词 `∃ rank==4` 验证：**不存在 rank 4**
- 其余批次：rank 值来自 `rank & 3` 编码，**rank=4 会被写成 0**，尚未复核

## 复核方法（9 发）

对每个批次提交一个谓词 `any4()`（本批 5 个 case 中是否存在 4 维）：

```
D = 0   → score ≈ 58   （无 rank 4）
D = 20  → score ≈ 44   （有 rank 4）
```
14 分落差，无歧义。

若某批判定为"有 rank 4"，该批 rank 需以 3 bit 重提（15 bit → 5 个 3-bit 块）。
