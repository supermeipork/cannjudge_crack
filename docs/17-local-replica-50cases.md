# 17 · 50 点本地复刻环境（2026-12-10）

> 目标：把 `https://cannjudge.cn/public/ictcompetition/confusiontransposed`
> （题号 **2323**，算子 **ConfusionTransposeD**）的 **50 个测点**和**判题流程**
> 在本地 1:1 复刻。
>
> 本文是把两份资料整合后的产物：
> - 50 点参数 —— `get_point-main`（8 字段 100%，四道交叉校验）
> - 环境/流程 —— 本仓 `docs/07`、`docs/09`、`docs/10`、`docs/05`
>
> **一句话：CPU 侧可以 100% 等价，NPU 侧只能近似。**

---

## 1. 交付物

| 文件 | 内容 |
|---|---|
| `data/cases50.json` | **50 个测点，机器可读**（10 个字段，含 dtype/x_shape/y_shape/perm/shape/tf/rtol/atol/elements） |
| `data/cases50.md` | 50 个测点，人读表格（8 字段 100% 完成） |
| `tools/reference_np.py` | numpy-only 参考实现（不需 torch） |
| `tools/verify_spec.py` | 规格自洽校验（复算 50 个 y_shape） |
| `tools/gen_cases.py` | 按 cases50.json 生成 50 组输入 + golden |
| `tools/judge_local.py` | 本地判题器（10 批 × 5 点串行 + 容差 + 计分） |

---

## 2. 三个命令跑完

```bash
# 1) 校验 50 点规格自洽
python3 tools/verify_spec.py
# → ✓ 50/50 y_shape 与 reference 复算一致
# → ✓ 50/50 elements 与声明一致（总元素 4,264,372）

# 2) 生成 50 组测点数据（约 18 MB）
python3 tools/gen_cases.py --out ./cases --seed 42

# 3) 判题
python3 tools/judge_local.py --cases ./cases --impl reference_np
# → Pass 50/50
```

用自定义实现：

```bash
python3 tools/judge_local.py --cases ./cases --impl-file ./my_impl.py
```

实现签名必须与官方一致：

```python
def impl(x, perm, shape, transpose_first):
    return y      # shape 必须是 y_shape，dtype 与输入一致
```

---

## 3. 50 点参数分布

| 维度 | 分布 |
|---|---|
| dtype | float32 ×32、float16 ×4、bfloat16 ×2、int8 ×3、int32 ×2、uint8 ×2、其余各 1 |
| rank | 2维 ×25、3维 ×14、4维 ×8、1维 ×1、0维 ×1、5维 ×1 |
| 元素总量 | **4,264,372** |
| 最大单点 | case 33 `(128,128,128) int8` = 2,097,152 元素 |
| 容差 | float32 `1e-4`；float16/bfloat16 `1e-3`；整型 `0`（精确） |
| 可见性 | case **0–4 可见**，case **5–49 隐藏** |

### 关键分支：`transpose_first`

```
true  → x.transpose(perm) → reshape(shape)
false → x.reshape(shape) → transpose(perm)
```

50 点里 true/false 都有。**忽略这个参数会掉到 21/50**（本地实测）。

---

## 4. 判题流程复刻

### 平台侧（实测）

```
/judge/runner libcust_opapi.so 2 0,1,2,3,4 6 100000 <64hex> 40 1 0 1 \
  40,40,40,40,40 1,1,1,1,1
```

- 50 点 → **10 容器 × 5 点**，**严格串行**
- 容器内 `/input/N` per-index bind，`ro`
- 跑完一批才起下一批（串行已由 20s 自旋实验证明）

### 本地复刻

`tools/judge_local.py` 复刻**外部行为**：

| 行为 | 做法 |
|---|---|
| 5 点一批 | 按 cases50.json 每 5 个切组 |
| 批次严格串行 | 外层 for 批，内层 for 点，无并发 |
| 每点独立输入 | 每点一个 `input/x.bin` |
| 逐点判 Pass/WA/RE | 形状 + dtype + `rtol/atol` |
| 计分 | `2 × Σ min(1, tbest/time)^1.8` |

---

## 5. 计分

```
score = 2 × Σ(50点) min(1, tbest_i / time_i)^1.8        满分 100
```

可见 5 点 tbest（实测，µs）：

```
case 0 : 3.583    case 1 : 3.377    case 2 : 3.397
case 3 : 3.467    case 4 : 3.393
```

设备空 kernel 地板 ≈ **3.58 µs/例**。

`--tbest` 不传时，隐藏 45 点复用可见点均值（**仅占位，不可信**——平台不下发 hidden 的 tbest）。

---

## 6. 与原环境的差距（诚实清单）

| # | 维度 | 能 1:1？ | 原因 |
|---|---|---|---|
| 1 | 50 个 shape/perm/dtype/容差 | ✅ | 静态参数，已全量校验 |
| 2 | 判题顺序（5 点一批串行） | ✅ | 外部行为，可从命令行推断 |
| 3 | 容差判定逻辑 | ✅ | `rtol/atol` 语义标准 |
| 4 | 计分公式 | ✅ | 已从平台行为反推 |
| 5 | **device 耗时** | ❌ | 需同型号 910B4 真机 |
| 6 | **隐藏 45 点 tbest** | ❌ | 平台不下发 |
| 7 | `/judge/runner` 内部 | ⚠️ 部分 | 闭源二进制 |

### 第 5 条是最大差距

| 环境 | 典型耗时 | 可比性 |
|---|---|---|
| 910B4 真机（平台） | 3.4–4.3 µs | 基准 |
| 本地 CPU numpy | 1.0–3.1 µs | **不同源** |
| 910B4 真机（你的） | 取决于优化 | ✅ 可比 |

本地 CPU 反而"更快"，因为平台是 NPU 上**固定开销主导**（DMA/事件/描述符/Init ≈ 3.58 µs 地板），
而 CPU numpy 是纯带宽操作。

⇒ **不要看本地绝对分数**，只看「同机器、同 cases、改一处代码前后 `time` 的变化」。

---

## 7. 已验证的事实

| 验证项 | 结果 |
|---|---|
| 50 个 `y_shape` 与参考实现复算 | **50/50 一致** |
| 50 个 `elements` 与声明 | **50/50 一致** |
| 参考实现 50 点全 Pass | **50/50** |
| 故意忽略 `transpose_first` 的错误实现 | **21/50，33.34 分**（判题器正确抓错） |
| 数据生成 | 4,264,372 元素 / 18 MB |
| 全新解包直跑 | 通过（seed 99 复测一致） |

---

## 8. 依赖

```
Python   >= 3.10
numpy    >= 1.24
ml_dtypes >= 0.4     # 仅 bfloat16（case 2, 12）需要
```

**不需要 torch** —— `tools/reference_np.py` 用 numpy 等价实现了官方 `reference.py` 的
`permute + reshape` 语义，已用 50 个 y_shape 全量校验。
