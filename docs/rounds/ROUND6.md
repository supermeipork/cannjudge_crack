# 第6轮：从 CANN 社区仓回捞同题实现

## 突破：找到 ICT 决赛队伍的完整工程仓

`gcw_HM0BjTBl/ict_fjnu`（GitCode，public，描述"ict昇腾算子"）
- README：「本仓库存放第十一届华为 ICT 大赛昇腾 AI 算子开发赛道（决赛）10 道 Ascend C 算子题的进度与交接资料」
- 目录：`初版1..6` / `优化1号..7号` / `提交1号` / `_transfer`
- `优化1号` 状态：**10/10 通过，514.18 分**（该队 2026-11-03 快照）

### 已落盘的完整实现（`src_hunt/fjnu_confusiontransposed/`）
与平台 2323 模板的 7 个可编辑文件**一一对应**：
| 文件 | 大小 |
|---|---|
| op_host/confusion_transpose_d_def.cpp | 2,979B |
| op_host/confusion_transpose_d_infershape.cpp | 5,619B |
| op_host/confusion_transpose_d_tiling.cpp | 21,127B |
| op_kernel/confusion_transpose_d.cpp | 1,968B |
| op_kernel/confusion_transpose_d.h | 27,170B |
| op_kernel/confusion_transpose_d_tiling_data.h | 1,364B |
| op_kernel/confusion_transpose_d_tiling_key.h | 673B |

### 该实现的平台成绩（`src_hunt/fjnu_meta/评测反馈.md`）
- ConfusionTransposeD：**50.90 分，rank 26/141**（2026-11-03）
- 可见 5 点耗时：7.10/6.55/4.48/6.27/4.79 us
- 同期**榜首 93.18 分**（望_Wang / 来三斤蒜子）
- 该队 10 题合计 512.59，队伍 rank 11/308，总分 1181.89

### 实现要点（`交接文档.md` 原文摘要）
> tiling 把任意 permute 折叠成 innerLen/innerStep + levelLen[1..]/levelStep[1..]；innerStep==1 走 DataCopyPad GM→UB→GM，否则标量 gather 重排。性能 v2：按字节摊核、小规模锁 1 核；ProcessSmall 整张量 1 次 DMA in→MTE2_S→UB 标量重排→S_V+Adds(0)→1 次 DMA out（814/1316 例走快路）

> 禁止对 GM 做标量 SetValue（丢写/不确定性）：统一 UB 中转 + DataCopyPad 写回（confusiontransposed、padv3grad 因此由 WA 转 Pass）

> CASE11/17-19 标量下限≈14/34/107/405us 属 hidden 不计分

> 排行榜分数取最近一次提交，TLE 会清零历史分数

## 其它仓库排查
| 仓库 | 结果 |
|---|---|
| `cann/ops-math` | 官方实现（`op_kernel/confusion_transpose_d_apt.cpp` 转发 `transpose_impl.h`）+ **100 条测试 CSV**（已落盘 `src_hunt/official_ops_math/`） |
| `cann/cann-ops-competitions` | 3 分支（master/championship-final/feat…），含 jiangshan、ops-test 等赛事提交，**无 ICT** |
| `cann/cann-outreach` | 7100 个 PR 全扫，无 confusiontransposed |
| `xinzhi2025/ict-ascend-op` | 只有 README |
| `zhangtr__/CANNJudge-Aug` | 只有 Conv2D/HardSwish 模板 |
| `byxlzhu/CANN-ConfusionTransposeD` | 已有；自述「待真机验证的候选解答」，非平台通过版 |

## 对照结论
| 实现 | 平台分 | 可见点耗时 | 备注 |
|---|---|---|---|
| suluo278 | **83.11** | 3.90/3.55/3.58/3.68/3.66 | 目标，未公开 |
| 望_Wang（来三斤蒜子） | 93.18（11-03） | - | 未公开 |
| 我方当前实现 | 58.63 | 4.20/4.12/3.95/3.95/3.97 | SWAR + 策略分派 |
| fjnu 优化1号 | 50.90 | 7.10/6.55/4.48/6.27/4.79 | 标量 gather 为主 |
| byxlzhu | 未验证 | - | 候选解答 |

## 结论
suluo278 的代码在任何公开仓都不存在；但本轮拿到了**同题通过版完整实现 + 逐项优化笔记 + 官方 100 例测试集**，足以作为攻 83+ 的基线材料。
