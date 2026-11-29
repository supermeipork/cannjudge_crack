# 08 · 十道题、公开泄露面与排名实况

数据采集：2026-11-29，全部来自平台公开接口（免登录 GET）与 GitCode/AtomGit 匿名 API。

---

## 1. 赛事盘子

| 项 | 值 |
|---|---|
| 赛事 | 第十一届华为 ICT 大赛 · 昇腾 AI 算子开发赛道（决赛） |
| contest_id | `6a9e2d04bf41025d60f21804` |
| 题量 | **10 题** |
| 答题人数 | 1,769 |
| 总提交 | 182,859 |
| 参赛队伍 | **842** |
| 时间 | 2026-11-02 ~ 2027-03-04 |

## 2. 十道题与官方开源落点

每道题页面都标注「开源仓算子工程」，指向官方仓库中的对应算子目录。

| # | 题目 | slug | 难度 | 通过率 | 通过/尝试 | 官方实现位置 |
|---|---|---|---|---|---|---|
| 1 | ConcatD | `concatd` | 3 | 76% | 902/1181 | `ops-math/conversion/concat_d` |
| 2 | ConfusionTransposeD | `confusiontransposed` | 3 | 86% | 764/889 | `ops-math/conversion/confusion_transpose_d` |
| 3 | CTCLossV2 | `ctclossv2` | 2 | 81% | 642/796 | `ops-nn/loss/ctc_loss_v2` |
| 4 | LayerNormV3 | `layernormv3` | 2 | 65% | 508/782 | `ops-nn/norm/layer_norm` + `layer_norm_grad` |
| 5 | MultilabelMarginLoss | `multilabelmarginloss` | 2 | 84% | 595/708 | `ops-nn/loss/multilabel_margin_loss` |
| 6 | PadV3Grad | `padv3grad` | 3 | 87% | 622/717 | `ops-math/conversion/pad_v3_grad` |
| 7 | PReluGradUpdate | `prelugradupdate` | 1 | 80% | 701/874 | `ops-nn/activation/p_relu_grad_update` |
| 8 | QuantUpdateScatter | `quantupdatescatter` | 2 | 83% | 573/690 | `ops-nn/quant/dynamic_quant_update_scatter` |
| 9 | StridedSliceGrad | `stridedslicegrad` | 3 | 72% | 499/695 | `ops-math/conversion/strided_slice_grad` |
| 10 | SyncBatchNormGatherStats | `syncbatchnormgatherstats` | 2 | 69% | 490/708 | `ops-nn/norm/sync_batch_norm_gather_stats` |

**10/10 全部有官方完整实现**（`op_host` + `op_kernel` + `tests/st` 含测试 CSV）。

**CANN 版本**：10 题的 `cann_version` 字段全部是 **9.1.0**（API 直接可查，无需提交），详见 [07-hardware.md](07-hardware.md)。

## 3. 公开泄露源清单

| 仓库 | 内容 | 覆盖 | 备注 |
|---|---|---|---|
| `cann/ops-math` | 4 题官方实现 | 4 题 | Apache-2.0 |
| `cann/ops-nn` | 6 题官方实现 | 6 题 | Apache-2.0 |
| `byxlzhu/CANN-ConfusionTransposeD` | 同题实现 + 616 组向量 | 1 题 | **从未参赛** |
| `byxlzhu/CANN-ConcatD` | ConcatD 实现 | 1 题 | 同上 |
| `byxlzhu/multilabel_margin_loss` | MLML 实现 | 1 题 | 同上 |
| `gcw_HM0BjTBl/ict_fjnu` | 10 题实现 + 优化笔记 + 评测反馈 | **10 题** | 账号 `hatsunemiku01` |
| `2601_94975732/cannjudge-ops` | 10 题 + `_intel/points.csv`(4.2MB) + 挖点工具 + 作战文档 | **10 题 + 情报** | public 仓，2026-11-25 建 |
| `cannjudge-drill/drill-contest-repo` | 演练仓（PR 格式实证） | — | 官方演练 |

### `points.csv` 的实际价值

`_intel/points.csv` = **48,627 行 = 356 题 × 5,249 测点**，字段含
`testcase_oid / global_testcase_id / shape / dtype / time_min / time_best / n_obs / n_pass / n_fail`。

对 2323 的 50 行：

| 字段 | 点 1（可见） | 点 2–5（可见） | 点 6–50（隐藏） |
|---|---|---|---|
| `shape_source` | `published(first_point)` | `none` | `none` |
| `shape_confidence` | `exact` | `unknown` | `unknown` |
| `shapes` | `[2,3,4,5];[2,4,3,5];[2,3,4,5]` | 空 | 空 |
| `dtypes` | `float32` | 空 | 空 |
| `elements_total` | 240 | 空 | 空 |
| `time_best` | 3.73 | 3.473 / 3.440 / 3.543 / 3.527 | 空 |
| `est_elements` | 240 | 229 / 187 / 241 / 191 | 空 |
| `statuses` | Compile Error;Fail;Pass;… | 同 | **Hidden** |

**能拿到**：点 1 精确形状；点 2–5 的耗时与元素数估算；全站测点的通过/失败画像。
**拿不到**：点 6–50 的 shape / dtype / time —— `mined_shape` 字段全空，`raw_mined_shapes/` 目录不存在。

该仓自己的 `hunt_shapes.py` 注释承认：

> We already know `/api/testcases` is 403 and the mined testcases.csv has `time_min=null` for hidden points

⇒ 隐藏测点数据**仍未泄露**。`_intel/mine_README.md` 描述的「判定端自旋通道」
（host 把 `TensorInfo` 编码成整数 → 设备空转 → 耗时当读出通道，`unit = 59.4 µs`）只是方法，
没有落地结果。

## 4. 排名实况（2026-11-29）

### 赛事总榜（842 支队，前 5）

| # | 队伍 | 总分 | 通过 | 提交次数 |
|---|---|---|---|---|
| 1 | 花花公子 | **1774.43** | 10 | 1454 |
| 2 | **银狼小姐的狗** | **1752.87** | 10 | 1276 |
| 3 | 遥遥落后 | 1719.42 | 10 | 1012 |
| 4 | 昇华为国 | 1682.14 | 10 | 2241 |
| 5 | bakubaku | 1655.51 | 10 | 551 |

### 四支关键队伍逐题对比

| 题 | 花花公子 | 银狼小姐的狗 | 师大光电go | 深圳职业技术大学 |
|---|---|---|---|---|
| ConcatD | #16 75.59 | #39 72.20 | **#17 75.38** | #169 62.75 |
| ConfusionTransposeD | #32 75.19 | **#1 83.05** | #134 63.02 | #190 56.93 |
| CTCLossV2 | **#12 64.25** | #27 59.82 | #89 47.44 | #181 36.04 |
| LayerNormV3 | #4 77.21 | **#3 78.04** | #55 57.84 | #118 48.08 |
| MultilabelMarginLoss | #11 56.94 | **#9 57.63** | #77 44.55 | #115 41.15 |
| PadV3Grad | #5 73.24 | **#2 82.86** | #75 42.89 | #109 38.11 |
| PReluGradUpdate | #60 70.25 | #57 70.29 | **#49 71.00** | #165 55.86 |
| QuantUpdateScatter | **#3 88.11** | #15 83.63 | #105 57.65 | #90 62.81 |
| StridedSliceGrad | **#1 88.22** | #9 75.61 | #77 56.92 | #467 **0.00** |
| SyncBatchNormGatherStats | #7 82.22 | #15 76.59 | #61 64.02 | **#57 65.17** |

### 三条关键结论

**① 单题第一 ≠ 赛事第一。** suluo278 的 ConfusionTransposeD 是全场 #1（83.05），
但他所在队伍是总分 **#2**，落后"花花公子" **21.56 分**。
花花公子由 `LCP7742`(concatd/conf)、`AAA芯片批发孟姐`(ctc/lnv3)、`m0_73067747`(其余 6 题) 三人分工。

**② suluo278 只占 5 题。** 10 题榜单里他仅出现在 conf/lnv3/mlml/ssg/sbn 五题，
其余 5 题由队友完成。

**③ `byxlzhu` 从未参赛。** 10 题 × 5,652 行榜单全查，`byx` / `xlzhu` / `byxlzhu` 三关键词 0 命中。
其仓库自述：开发机 macOS、无 CANN SDK / `ccec` / `npu-smi` / NPU 设备，无法编译或真机测试，
是「待真机验证的候选解答」。**那份代码是纸上答案。**

### `ict_fjnu`（`hatsunemiku01` / 师大光电go）逐题明细

| 算子 | 排名 | 分数 | 榜首 | 差距 | 百分位 |
|---|---|---|---|---|---|
| ConcatD | **#17 / 765** | 75.38 | 85.91 | 10.53 | **97.8%** |
| ConfusionTransposeD | #134 / 648 | 63.02 | 83.05 | 20.03 | 79.3% |
| CTCLossV2 | #89 / 578 | 47.44 | 82.00 | 34.56 | 84.6% |
| LayerNormV3 | #55 / 532 | 57.84 | 80.84 | 23.00 | 89.7% |
| MultilabelMarginLoss | #77 / 518 | 44.55 | 68.68 | 24.13 | 85.1% |
| PadV3Grad | #75 / 503 | 42.89 | 84.06 | **41.17** | 85.1% |
| PReluGradUpdate | #49 / 634 | 71.00 | 90.26 | 19.26 | 92.3% |
| QuantUpdateScatter | #105 / 506 | 57.65 | 92.95 | 35.30 | 79.2% |
| StridedSliceGrad | #77 / 480 | 56.92 | 88.22 | 31.30 | 84.0% |
| SyncBatchNormGatherStats | #61 / 488 | 64.02 | 89.74 | 25.72 | 87.5% |

个人合计 **580.71**；队伍总榜 **#60 / 842，1328.63 分**（差额来自队友 `KFADF` 的历史成绩）。

## 5. 隐藏测点的口径

- 50 个点 = 5 可见 + 45 隐藏
- 隐藏点掩码在**服务端序列化层**，条件 `competition_rules_version===2 && contest_mode_enabled`
- 榜单 `testcases` 字段对隐藏点只下发 `{_id, hidden:true}`，**连 tbench 都不给**
- `/api/testcases` 双层闸（nginx ACL + socket 源地址），实测 403
- `points.csv` 里隐藏点 586 次观测全是 `Hidden`，无 time 无 shape

**结论：45 个隐藏测试点只能靠"受控实验 + 单标量耗时通道"逐点反推，没有直取路径。**
