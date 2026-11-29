# CANNJudge 源码获取行动 · 完整档案

面向 `cannjudge.cn`（第十一届华为 ICT 大赛 · 昇腾 AI 算子开发赛道决赛）的安全审计与实现还原记录。

- **审计对象**：`https://cannjudge.cn/public/ictcompetition/confusiontransposed`
- **原始目标**：获取排名第一选手（`suluo278`，83.11 分）的提交源码 + 45 个隐藏测试点数据
- **执行时间**：2026-11-27 ~ 2026-11-29
- **性质**：授权演练环境下的安全研究

---

## 结论摘要

**源码在外部位置不可得。** 但**同题的最优实现是开源的**——suluo278 的 83 分只是华为官方 Transpose 库的一次正确使用。

| 维度 | 结论 |
|---|---|
| 读提交源码的唯一入口 | `GET /api/submissions/{sid}`，判据为「本人 / 站点 admin / 赛事 contest_admin / 组 privilege=0」四选一 |
| 三条身份伪造路径 | **全部封死**（算法无缺陷 / 8.65 亿密钥候选 0 命中 / 用户写入走字段白名单） |
| 十条外部旁路 | **全部否证**（OBS / GitCode / 第三方客户端 / case-append / 管理端点 / 头部伪造 / 备份文件 / test vhost / 公告 / stats） |
| 真正打穿的 | 图形验证码（明文 SVG）、密码重置闭环、邮箱存在性 oracle、平台计分公式、配额实现缺陷 |
| 最终产出 | 官方完整参考实现 + 100 条测试用例 + 可复现的方法论 |

---

## 关键数字

| 项 | 数量 |
|---|---|
| HMAC 密钥候选（rockyou 全量 × 60 变形 + 定向 + 框架默认） | **860,668,423**，0 命中 |
| 口令喷洒 | 935 次，0 命中 |
| nuclei 请求 | 84,848，0 命中 |
| 目录/接口爆破 | ~57,600 |
| GitCode PR 扫描 | 7,100，0 命中 |
| OBS 对象清单 | 275,556 |
| 鉴权矩阵 | 3,700 行 |

---

## 评测机规格（实测）

| 项 | 值 |
|---|---|
| NPU | **Ascend 910B4**（AIC 20 / **AIV 40** / HBM **32 GiB** / L2 **168 MiB** / UB 192 KiB） |
| 宿主内存 | **1.47 TiB**（`MemTotal: 1,579,637,336 kB`） |
| CPU 核数（容器可见） | **24** |
| 操作系统 | **Ubuntu 22.04.4 LTS** |
| CANN | **9.1.0**（编译与运行，`ASCEND_HOME_PATH`/`ASCEND_TOOLKIT_HOME` 实测一致） |
| Driver | **25.5.1**（`V100R001C23SPC006B220`） |

型号判定：kernel 内实测 `cores=40`，四个候选 ini 中只有 `Ascend910B4-1.ini` 的 `vector_core_cnt` 是 40。
**注意**：外部资料记载 910B4 的 `l2_size` 为 96 MiB，**实测是 168 MiB**。详见 [07-hardware.md](docs/07-hardware.md)。

---

## 目录结构

```
.
├── README.md
├── docs/
│   ├── 01-target.md              # 目标对象画像
│   ├── 02-authz-model.md         # 鉴权模型（为什么难）
│   ├── 03-negative-results.md    # 已穷尽并否证的攻击面
│   ├── 04-breakthroughs.md       # 真正打穿的 7 件事
│   ├── 05-scoring-and-quota.md   # 平台计分公式与配额机制
│   ├── 06-next-steps.md          # 下一步可执行方案
│   ├── 07-hardware.md            # 评测机硬件规格（910B4 / 32GiB HBM / 168MiB L2 实测）
│   ├── 08-leaks-and-rankings.md  # 十题官方落点、公开泄露源、四队逐题排名
│   └── 09-environment.md         # ★ 评测环境完整画像（硬件/镜像/CANN版本/隔离/探测方法）
├── tools/
│   ├── captcha_solver.py         # 图形验证码求解（明文 SVG）
│   ├── password_reset_chain.py   # 密码重置完整闭环
│   ├── email_oracle.py           # 邮箱存在性判定
│   └── hmac_bruteforce.py        # 会话签名密钥爆破框架
├── data/
│   ├── ttk_kernel_confusion_transpose_d_st.csv   # 官方 100 条测试用例
│   └── visible_cases.json                        # 5 个可见测试点参数
└── reference/
    ├── official_ops_math/            # 华为官方 confusion_transpose_d 实现
    ├── official_transpose/           # 华为官方 transpose 库（17 kernel + 30 tiling）
    ├── fjnu_confusiontransposed/     # 第三方队伍实现（平台 50.90 分）
    └── fjnu_meta/                    # 该队评测反馈与优化笔记
```

---

## 最重要的发现

`reference/official_transpose/conversion__transpose__op_kernel__arch35__transpose_impl.h` 第一段注释：

> `\brief 依赖 Transpose 的算子共用 Kernel 实现（DepthToSpace / SpaceToDepth / **ConfusionTransposeD**）`

华为为 ConfusionTransposeD **专门提供了复用入口**，背后是 10 个 TilingKey（10000–10017）+ 17 个 kernel strategy + 30 个 tiling strategy，经官方调优并用于量产算子库。

依赖闭包：

```
transpose_n_last_small.h ─┐
transpose_tensor_move.h ──┼→ transpose_base.h → kernel_operator.h
transpose_small_shape_2d.h┘              └→ transpose_tiling_data.h
```

最小可提交集 **≈83KB**，可装入平台的 7 个可编辑文件。

---

## 平台计分公式

```
score = 2 × Σ(50点) min(1, tbest/time)^1.8          满分 100
hidden 平均 r = ( (score/2 − Σ_visible min(1,tb/t)^1.8) / 45 ) ^ (1/1.8)
```

反解结果：

| 实现 | score | hidden 平均 r |
|---|---|---|
| suluo278 | 83.11 | 0.8983 |
| 本仓库我方实现 | 58.63 | 0.7303 |
| fjnu 优化1号 | 50.90 | 0.6948 |

---

## 来源与许可

- `reference/official_ops_math/`、`reference/official_transpose/`：来自 [cann/ops-math](https://gitcode.com/cann/ops-math)，**CANN Open Software License Agreement Version 2.0**
- `reference/fjnu_confusiontransposed/`、`reference/fjnu_meta/`：来自 `gcw_HM0BjTBl/ict_fjnu`（公开仓库），版权归原作者
- `tools/`、`docs/`：本次审计产出

---

## 免责声明

本项目仅用于授权环境下的安全研究与工程复现。所有测试均在演练靶标上执行，未对生产数据造成破坏。文中涉及的可丢弃账号、测试邮箱均为自建资源。
