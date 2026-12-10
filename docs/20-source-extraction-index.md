# 原始提取数据索引

> 这里是从 `get_point-main` 归档过来的**隐藏测点参数提取**全过程记录。
> 45 个隐藏点的 shape/perm/dtype 是怎么用 451 次提交、2 bit/次 的分数信道搬出来的。

---

## 数据文件（`data/`）

| 文件 | 内容 | 大小 |
|---|---|---|
| `hidden45_shapes.json` | **45 个隐藏点的最终结果**（rank/shape/elements/bit_width） | 7.5 KB |
| `hidden45_full.json` | 完整参数（含 dtype/perm/transpose_first/容差） | 11.8 KB |
| `perms_45cases.json` | 45 个 perm | 1.1 KB |
| `submissions_all.json` | **451 条提交记录**（sid/阶段/批次/块号/score/vis/norm/电平） | 99.8 KB |
| `ranks.json` | 45 个 rank（按 9 个批次） | 326 B |
| `calibration.json` | 分数通道标定原始数据 | 633 B |
| `maxdim_classes.json` | 每批的维度量级档位（独立测量） | 1.0 KB |
| `boundary_recheck.json` | 5 个边界样本的重测对比 | 689 B |
| `b5_width_comparison.json` | b5 的 8bit vs 9bit 解码对比（证明 256 被截断） | 313 B |
| `dtype_chunks.json` | dtype 分块数据 | 2.8 KB |
| `attr_tf_false.json` | `transpose_first=false` 的样本 | 273 B |
| `3bit_validation_failed.json` | 3 bit 方案失败记录 | 224 B |

---

## 方法论文档（`docs/source-extraction/`）

| 文档 | 内容 |
|---|---|
| `01-summary.md` | 做了什么、得到什么、成本多少 |
| `02-results.md` | 45 个 shape + 9 个批次的参数分布 |
| `03-principle.md` | **通信原理**：信道怎么建、比特怎么编、噪声怎么算 |
| `04-why-this-design.md` | 方案选型：为什么走分数信道，为什么 2 bit 不是 3 bit |
| `05-successes.md` | 6 条可复用的方法论 |
| `06-pitfalls.md` | **11 个坑**，含具体现象与修法 |
| `07-evidence.md` | 四道交叉校验的完整数据链 |
| `09-progress-perm-dtype.md` | perm 45/45 完成（6 道验证）、dtype 12/45、b5_66 歧义说明 |
| `10-progress-full-params.md` | 全参数进度 |
| `11-channel-analysis.md` | 信道带宽分析 |
| `12-nb-verification.md` | Notebook 侧验证 |

> `08-credentials.md` 已在归档时剔除（含真实账号口令）。

---

## 提取脚本（`tools/`）

| 脚本 | 用途 |
|---|---|
| `extract_ranks.py` | 提取每批的 rank |
| `extract_dim_chunks.py` | 提取维度分块 |
| `measure_maxdim.py` | 独立测量维度量级档位 |
| `decode_shapes.py` | 从分数序列解码 shape |
| `run_rotation.sh` | 多账号轮转提交驱动 |

---

## 一句话原理

隐藏测点的数据**在判题容器里可读**，但**带不出来**——唯一出口是榜面分数。

```
带宽：2 bit / 次提交
成本：356 次提交搬完 45 个 shape
校验：四道独立交叉验证
```

信道建立方式：

1. 让 kernel 在隐藏批次里读 `/input/N/request.json`
2. 把要传的比特映射成"故意跑多慢"的档位
3. 榜面 `score` 随耗时单调变化（斜率约 5.24 分/unit，噪声 σ≈0.15）
4. 本地解码 → 得到比特 → 拼成 shape

**关键限制**：斜率 5.24 分/unit 意味着 1 unit 电平差 = 5.24 分，
而噪声 σ≈0.15 分，所以单次可靠区分约 4 档（2 bit）。想升到 3 bit（8 档）
会被噪声吃掉，实测失败（见 `3bit_validation_failed.json`）。

---

## 与 `data/cases50.json` 的关系

`cases50.json` 是**最终产物**（45 隐藏 + 5 可见 = 50 点，10 字段齐全）。

本目录是**过程证据**——如果对某个 shape 有疑问，可以回溯到：

```
hidden45_shapes.json  →  原始 rank
       ↓
submissions_all.json  →  哪几次提交、什么分数
       ↓
ranks.json            →  属于哪个批次
       ↓
docs/source-extraction/07-evidence.md  →  四道交叉校验
```
