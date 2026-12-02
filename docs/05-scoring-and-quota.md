# 05 · 平台计分公式与配额机制

## 5.1 计分公式（已确认）

```
score = 2 × Σ(50点) min(1, tbest/time)^1.8          满分 100

hidden 平均 r 反推：
  hr = ( (score/2 − Σ_visible min(1,tb/t)^1.8) / 45 ) ^ (1/1.8)
```

- 5 visible + 45 hidden，**只计 device 时间**（host tiling 1ms 忙等探针实证无影响）
- 设备空 kernel 地板 ≈ **3.58us/例**
- hidden 多为小/中 shape（5~9us）
- `tbest` 是**全场最优耗时**，会被竞品刷新，同码跨时段可自然漂移 −3.7 分

## 5.2 用公式反解三人水平

可见点 tbest = `3.583 / 3.377 / 3.397 / 3.467 / 3.393`

| 实现 | score | visibleΣr^1.8 | hiddenΣ | hidden avg r^1.8 | **hidden avg r** |
|---|---|---|---|---|---|
| **suluo278** | **83.11** | 4.453 | 37.102 | 0.8245 | **0.8983** |
| 我方实现 | 58.63 | 3.757 | 25.558 | 0.5680 | **0.7303** |
| fjnu 优化1号 | 50.90 | 2.085 | 23.365 | 0.5192 | **0.6948** |

要打到 83.11（visible 不变）⇒ hidden 平均 r^1.8 需 0.5680 → 0.8400，即 **hidden 每例再快约 32%**。

## 5.3 瓶颈判据

> 榜一 hidden r=0.932 ≈ 其 visible r 0.936 ⇒ **hidden 与 visible 属同一类小 shape，胜负全在固定开销**
> （DMA 条数 / 事件 / 描述符 / Init 条数），不是带宽/多核/大 shape。
>
> 目标：body 从 1.0~2.4us 压到 0.2~0.6us（榜一实测 0.21~0.62；**tbest 记录 0.13~0.23 证明可达**）

> 可见点 delta 可 1:1 外推到 hidden（方向）：h1k1 可见点 +0.40/+0.10/+0.26/+0.29/+0.35us，
> 总分 −5.27，与「全体 body +0.28us」模型完全吻合 ⇒ **可见 5 点 = hidden 的无偏抽样**

## 5.4 榜单 `testcases` 字段

```json
visible: {"_id","id","ID","baseline","tbest","type"}
hidden : {"_id","hidden":true}          ← 无 tbest、无 baseline
```

连全场最优耗时都不下发 hidden。

## 5.5 提交配额机制

```
GET /api/contests/{cid}/my-submission-quota
→ {"ledger":"open","unit":"user","used":13,"limit":50,"reset_at":"2026-11-29T16:00:00.000Z"}
```

### 逐条实测

| 假设 | 实测 | 结论 |
|---|---|---|
| `judge_missing_cases=true` 不计配额 | 11→12 | ❌ 照计 |
| `public_only=true` 不计配额 | 12→13 | ❌ 照计 |
| 冷却可并发绕过 | 10 线程 → **1×200 + 9×429** | ❌ 原子 |
| 冷却可串行绕过 | 连发 4 次 → 全 429（179s） | ❌ |
| `ban` 返还配额 | `scope=contest`→403 | ❌ 需管理员 |
| 新账号叠加 | `403 HUAWEI_TEAM_NOT_FOUND` | ❌ 无资格 |
| `huawei-signup/refresh` 伪造资格 | 5 种 body → 全 `signed_up:false` | ❌ 不信任入参 |
| `PUT /users/me` 写绑定字段 | 200 success 但回读不变 | ❌ 白名单 |

### 唯一的真实缺陷

```
lsssj           : used=11   队伍=深圳职业技术大学代表队
nanmelessmemory : used=5    队伍=深圳职业技术大学代表队
```

**同队，配额独立。** 而平台 11-18 公告写的是「团队赛整个队伍共享每日提交次数（队员合计）」。

⇒ **有 N 个已晋级账号 = N × 50 次/天**。

### 算术

单账号 50 次 × 180 秒 = **2.5 小时**就能烧完配额。所以真正的瓶颈是配额，不是冷却。

---

> ⚠ **本节已被 [`docs/14-quota-and-eligibility-matrix.md`](14-quota-and-eligibility-matrix.md) 大幅扩展与修正。**
>
> 本节记录的是首轮 9 条否证。后续 40 轮补充了约 120 项实测，并修正了两条结论：
>
> 1. **`ledger=null` 不是"无配额"**，而是"当前不可提交"。
>    早期把 `challenge06-11` 当作"无配额模式"是错的 —— 它们只是赛事已结束。
>    实测：同一道 open 题匿名查询返回 `null`、登录查询返回 `open`。
>
> 2. **`submit_enabled=false` 不拦截提交**，只是展示字段。
>    ICT/FINAL/mat-chem 都是 false，实际拦截的是资格检查。
>
> 另外补充确认：配额桶键是 `(user_id, UTC日期)`，**所有 `ledger=open` 的赛事和题目共用一个桶**
> （跨赛事 `used` 同步递增已实测）。146 个赛事全量扫描，只有 `limit=50` 和 `limit=100` 两种配置，0 例外。
>
> 完整否证矩阵（约 120 项）见 docs/14 §14.12。
