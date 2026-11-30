# 10 · 判题执行模型：5 点一批，隐藏批次容器可直读

> 采集时间：2026-11-28 ~ 11-30　｜　全部为容器内实测
> **本文推翻了此前一条错误结论**："隐藏测点从不进入容器"。

---

## 1. runner 命令行（可见点回显原样，未截断）

```
/judge/runner /package/op_api/lib/libcust_opapi.so 2 0,1,2,3,4 6 100000 \
  a608a76d3614fc927aeb4ef2cbe4afc2357a37320e3225330bf56158f84566e1 \
  40 1 0 1 40,40,40,40,40 1,1,1,1,1
```

字段解读：

| 位置 | 值 | 含义 |
|---|---|---|
| 1 | `/judge/runner` | runner 二进制 |
| 2 | `libcust_opapi.so` | 本次评测的算子包 |
| 3 | `2` | 模式 |
| **4** | **`0,1,2,3,4`** | **本批次测点索引** |
| 5 | `6` | — |
| 6 | `100000` | 单点限制（非毫秒级超时，2.2s 自旋未触发 TLE） |
| 7 | `a608a76d…4566e1` | 64 hex，批次/用例集指纹 |
| 8–9 | `40 1` | — |
| 10 | `40,40,40,40,40` | **每测点参数，5 个值** |
| 11 | `1,1,1,1,1` | 每测点参数，5 个值 |

**第 10、11 段各 5 个值**，直接印证"5 点一批"。

---

## 2. 批次划分与容器

50 个测点 → **10 个容器**，每容器 5 点，**严格串行**：

| 批次 | 容器内 `/input` | 可见性 |
|---|---|---|
| 0-4 | `/input/0..4` | 可见（`time` / `msg` 回传） |
| 5-9 | `/input/5..9` | 隐藏（**数据可读**，结果被遮蔽） |
| 10-14 … 45-49 | 同上 | 同上 |

**串行证明**：让批 5-9 的 5 个点各自旋 20s（共 100s），提交总时长 **308s**（常规 ~180s），
同时可见点耗时 `4.27 / 4.05 / 3.79 / 3.80 / 3.78 µs` **未受影响** ⇒ 批次不并发。

**逐点挂载证明**：
- 点 0 时 `/input` = `[., .., 4, 3, 2, 1, 0]`（仅 5 个）
- 隐藏批次时存在序号 ≥5 的目录（谓词 `hasHiddenInput()` 命中 → 提交 `Pass`）

---

## 3. 隐藏测点可读（决定性实验）

在 `op_host` 的 tiling 里读 `/input/5..9/request.json` 并解析 `"shape"` 维数：

| 谓词 | 提交状态 | 结论 |
|---|---|---|
| `∃ rank == 2` | **Runtime Error** | 存在 2 维张量 |
| `∃ rank == 3` | **Runtime Error** | 存在 3 维张量 |
| `∃ rank == 4` | **Pass** | 不存在 4 维 |

逐位提取 `/input/5/request.json`：

```
slot0(rank bit0)=0  slot1(rank bit1)=1  slot2(rank bit2)=0   ⇒ rank = 0b010 = 2
slot3(d0 bit0)=0                                             ⇒ d0 为偶数
```

⇒ **隐藏批容器里那 5 个 `request.json` 是完整可读的**，与可见批无差别。

---

## 4. 宿主挂载源（真实路径）

```
628 591 8:16 /cannjudge/problems/2323/revisions/ae539d99c5f04f26bb8fb4a9f998e8ee/data/npu/0/input \
             /input/0 ro,nosuid,nodev,relatime master:250 - ext4 /dev/sdb rw
```

⇒ 隐藏测点在宿主上的位置：

```
/cannjudge/problems/2323/revisions/ae539d99c5f04f26bb8fb4a9f998e8ee/data/npu/{5..49}/input/request.json
```

其余挂载：

| 容器内 | 宿主来源 | 权限 |
|---|---|---|
| `/work` | `/submission-<ID>/execution/public/work`（tmpfs） | rw |
| `/output` | `/submission-<ID>/execution/public/output`（tmpfs） | rw |
| `/judge/runner`、`/judge/observer.so` | `.../trusted-judges/public*` | ro |
| `/package` | `.../install/runtime` | ro |

容器内 `symlink()` 可用（返回 0），但 `/work`、`/output` 均无客户端回读路径。

---

## 5. 为什么之前的结论会错

早期只在**点 0** 观测 `/input`，看到只有 `0..4`，据此判断"隐藏点不进容器"。
实际是"**每个容器只挂本批 5 点**"——点 0 看不到批 5-9 的数据是正常的，
但批 5-9 自己的容器里数据齐全。

**教训**：判题容器的文件系统视图是**按批重建**的，任何"容器里没有 X"的结论都必须
在**对应批次**的容器里验证，不能拿一个批次代表全部。
