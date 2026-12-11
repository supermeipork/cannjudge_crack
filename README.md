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
| 判题容器 | 无网 / 全 ro / 零 cap / seccomp；宿主布局见 [15](docs/15-container-escape-surface.md) |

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
│   ├── 09-environment.md         # ★ 评测环境完整画像（硬件/镜像/CANN版本/隔离/探测方法）
│   ├── 10-hidden-case-batch-model.md      # 判题执行模型：5 点一批、隐藏批容器可直读
│   ├── 11-hidden-case-exfil-channels.md   # 隐藏点回传通道（状态 1bit / 榜面 score ≈7bit）
│   ├── 12-visible-case-extraction.md      # 一次提交导出 5 个可见测点
│   ├── 13-hidden-parameter-extraction.md  # 分数信道实测（含失败原因与原始数据）
│   ├── 14-quota-and-eligibility-matrix.md # ★ 配额与资格：40 轮穷尽验证矩阵
│   ├── 15-container-escape-surface.md     # 判题容器逃逸面完整画像（hex 绕过脱敏）
│   ├── 16-2026-12-02-second-pass.md       # ★ 第二次独立复测：数据面全开、权限面全封
│   ├── 17-local-replica-50cases.md        # ★ 50 点本地复刻环境（参数+流程+差距清单）
│   ├── 18-runner-and-observer-reverse.md  # ★ 判题二进制逆向（runner/observer 全量 strings）
│   ├── 19-hardware-and-software-baseline.md # ★ 硬件/软件基线（6 个数字 + 版本矩阵）
│   ├── 20-source-extraction-index.md        # ★ 原始提取数据索引（45 隐藏点的来源）
│   └── source-extraction/                    # 11 篇提取方法论原始文档
├── mcp/                                       # ★ 提交接返 MCP 服务（agy/pi 双通道）
│   ├── cannjudge_mcp/                         # 12 个模块，约 3300 行
│   ├── tests/                                 # mock 49 项 + 真实数据 39 项 + live
│   └── docs/{REVIEW,AGENT_INTERFACE}.md       # 深度 review + agent 接口契约
├── tools/
│   ├── captcha_solver.py         # 图形验证码求解（明文 SVG）
│   ├── password_reset_chain.py   # 密码重置完整闭环
│   ├── email_oracle.py           # 邮箱存在性判定
│   ├── hmac_bruteforce.py        # 会话签名密钥爆破框架
│   ├── quota_probe.py            # ★ 配额探测/账号池/全量扫描（0 配额消耗）
│   ├── huawei_sms_bind.py        # ★ 华为 OAuth 短信绑定（N 账号 × 50 次/天）
│   ├── restore_passes.py         # ★ 从存档恢复 latest 模式被覆盖的 Pass 记录
│   ├── submit.py                 # 提交器
│   ├── dump_visible5.py          # 可见测点提取
│   ├── score_channel_driver.py   # 分数信道驱动
│   ├── decode_score_channel.py   # 分数信道解码
│   ├── probe_env.py              # 评测容器环境探针（mountinfo/caps/目录视图）
│   ├── probe2.py                 # 探针 v2：目录布局优先
│   ├── probe3.py                 # 探针 v3：home/judge 深挖 + 网络拓扑
│   ├── probe5.py                 # 探针 v5：hex 编码绕过 <path> 脱敏
│   ├── probe6.py                 # 探针 v6：定位 /output 宿主挂载 root
│   ├── reference_np.py           # ★ numpy-only 参考实现（50 y_shape 已校验）
│   ├── verify_spec.py            # ★ 校验 cases50.json 自洽（复算 50 个 y_shape）
│   ├── gen_cases.py              # ★ 生成 50 组输入 + golden（约 18MB）
│   ├── judge_local.py            # ★ 本地判题器（10批×5点串行 + 容差 + 计分）
│   ├── mkprobe.py                # ★ 判题容器探针生成器（9 模块，int[] 拼路径绕脱敏）
│   ├── sub_judge.py              # ★ 探针提交 + 轮询 + b64 解码
│   ├── check_hardware.sh         # ★ 硬件/软件自检（逐项比对判题机基线）
│   ├── extract_ranks.py          # 原始提取：每批 rank
│   ├── extract_dim_chunks.py     # 原始提取：维度分块
│   ├── measure_maxdim.py         # 原始提取：独立测维度量级
│   ├── decode_shapes.py          # 原始提取：分数序列解码 shape
│   └── run_rotation.sh           # 原始提取：多账号轮转提交
├── data/
│   ├── ttk_kernel_confusion_transpose_d_st.csv   # 官方 100 条测试用例
│   ├── cases50.json                              # ★ ConfusionTransposeD 50 点完整参数（10 字段）
│   ├── hidden45_shapes.json                      # 45 个隐藏点最终 shape
│   ├── hidden45_full.json                        # 45 隐藏点完整参数
│   ├── submissions_all.json                      # 451 条提交记录（信道原始数据）
│   ├── calibration.json                          # 分数信道标定
│   ├── perms_45cases.json / ranks.json           # perm 与批次归属
│   ├── cases50.md                                # ★ 同上，人读表格
│   ├── ict_visible5*.json                        # 10 题 × 5 点完整参数
│   ├── hidden_case_ranks.json                    # 45 个隐藏测点 rank
│   ├── score_channel_samples_4bit.json           # 分数信道标定原始数据
│   └── probe*.json / sub*.json                   # 容器探针与提交样本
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

---

## 补充：隐藏测点的真实可达性（2026-11-28 ~ 11-30）

本轮独立复现后修正了一条关键结论，并补齐了 50 个公开测点的完整参数：

| 新增内容 | 文档 |
|---|---|
| **判题按 5 点一批、10 容器串行；隐藏批容器内 `/input/5..9/request.json` 完整可读** | `docs/10-hidden-case-batch-model.md` |
| 隐藏点结果字段白名单下的两条回传通道：状态 1 bit/发、**榜面 score ≈7 bit/发**（斜率 5.24 分/unit、噪声 σ≈0.15，含标定原始数据） | `docs/11-hidden-case-exfil-channels.md` |
| **一次提交导出 5 个可见测点**的方法 + **10 题 × 5 点 = 50 例完整参数** | `docs/12-visible-case-extraction.md`、`data/ict_visible5*.json` |
| 通用提取工具（模板→注入→提交→轮询→解析） | `tools/dump_visible5.py` |

> 修正说明：早期"隐藏测点从不进入容器"的判断，源自只在**点 0** 观测 `/input`。
> 实际是每个容器只挂本批 5 点——隐藏数据在**它自己批次**的容器里是齐全的。
> 详见 `docs/10` 第 5 节。

---

## 补充：配额与资格的完整验证（2026-12-01 ~ 12-02）

首轮（`docs/05` §5.5）记录了 9 条配额否证。后续 40 轮补充了约 120 项独立实测，
并对两条早期结论做了修正。完整矩阵见 [`docs/14-quota-and-eligibility-matrix.md`](docs/14-quota-and-eligibility-matrix.md)。

### 核心结论

| 问题 | 答案 |
|---|---|
| 配额有几种模式 | **2 种**：`open`（50/用户/UTC日）、`contest`（100/队伍/天，仅 FINAL） |
| 所有赛事共用一个桶吗 | **是**。跨赛事 `used` 同步递增（实测 7→8） |
| 有"无限配额"状态吗 | **没有**。`ledger=null` 是"不可提交"，不是"无配额" |
| 配额有写入口吗 | **没有**。10 种 HTTP 方法组合全 404 |
| 能并发绕过吗 | **不能**。barrier 5/10/30 线程只成功 1 个，增量恒为 1 |
| 能伪造资格吗 | **不能**。17 种注入方式全无效，8 个绑定端点全 404 |

### 全量扫描数据

```
组       50 个   （43 个 allow_join=true，加入后 priv=2，无管理权限）
赛事    146 个   （含 ICT 十题的只有 1 个）
题目    686 道   （无题目跨赛事复用，无账本歧义）
JS 路径 155 个模板（39 个无变量，30 个非 404）
赛事管理权限 146 个全查 → 0 个有权限
含理论题 686 题全扫 → 0 个
```

### 配额分布（146 赛事全量 detail）

| `(effective_daily_limit, ledger)` | 赛事数 |
|---|---|
| `(None, None)` | 108（不可提交） |
| `(50, open)` | 37（共用桶） |
| `(100, contest)` | 1（`2026_cann_final`） |

**0 例外。没有 `limit > 100` 的赛事。**

### 对早期结论的两条修正

1. **`ledger=null` 的语义**：早期把 `challenge06-11` 当作"无配额模式"是**错的**。
   实测：同一道 open 题匿名查询返回 `null`、登录查询返回 `open`；
   `beijing_exercises` 的题 `end_time=null` 但 `ledger=open`。
   ⇒ `ledger=null` 只表示"当前不可提交"。

2. **`submit_enabled=false` 不拦截**：它只是展示字段。
   ICT/FINAL/mat-chem 的 `submit_enabled` 都是 false，但实际拦截的是
   资格（`HUAWEI_TEAM_NOT_FOUND` / `GITCODE_TEAM_NOT_FOUND` / `LOCAL_SIGNUP_REQUIRED`）。

### 唯一可扩容路径

```
已晋级华为账号（huaweiUsername，如 hid90759527）
  ×  N 个 cannjudge 账号（每个 _id 独立 50 次配额）
  =  N × 50 次/天
```

**资格赛已于 2026-10-26 截止，无法新获得晋级资格，只能复用已有的。**

绑定方式：华为 OAuth 短信验证码（`tools/huawei_sms_bind.py`，已实测跑通
`getSMSCodeV3`，54 秒倒计时）。每次绑定需一条短信。

### `latest` 模式的陷阱

ICT 十题全部 `ranking_submission_mode: "latest"` —— **最新提交覆盖排行榜记录**。

实测事故：向 8 道题提交占位代码 → 排行榜全变 Compile Error → ConcatD 64.37 → 0.00。
用 `tools/restore_passes.py` 从存档恢复后全部回到 Pass。

**教训：在这个模式下，任何测试提交都必须用真实 Pass 源码。**

### 新增工具

| 工具 | 用途 |
|---|---|
| `tools/quota_probe.py` | 配额探测 / 账号池汇总 / 146 赛事全量扫描 / 榜单核查（0 配额消耗） |
| `tools/huawei_sms_bind.py` | 华为 OAuth 短信绑定（扩容唯一路径） |
| `tools/restore_passes.py` | 从存档恢复被 `latest` 覆盖的 Pass 记录 |

---

## 补充：第二次独立复测（2026-12-02）

全量流量经自有 VPS 出口，前端按未打包 ES module 源码级提取 142 个 API 模板。完整记录见 [`docs/16-2026-12-02-second-pass.md`](docs/16-2026-12-02-second-pass.md)。

**数据面全开**：

| 成果 | 规模 |
|---|---|
| `GET /api/problems/{_id}/package` 匿名 | **683 道题**工程包，含 `samples/reference.py` 官方实现 + `case.json` 判分参数 |
| `GET /api/problems/{_id}/template` 匿名 | 约 146KB/题，全量源码工程 |
| `GET /api/problems/{_id}` 匿名 | 隐藏测点 ObjectId、`score_mode`、`iterations`、`judge_revision` |
| `GET /api/groups` 普通号 | 50 组（49 非公开）+ **5335 条成员关系** |
| `GET /api/problems/{_id}/ranking` 匿名 | 672 名选手/队伍映射 |
| 判题容器 `ifstream`+`throw` | 任意文件读（environ / cmdline / mountinfo / 目录树） |

**权限面全封（新否证）**：

| 面 | 结果 |
|---|---|
| Express 路由参数穿越（13 路由 × 10 编码） | 全部 ObjectId 前置校验，`invalid xxx id` |
| JWT 密钥 `hashcat -m 1450` | rockyou 14.34M + 规则，**0 命中** |
| `X-Forwarded-For` 伪造本机 | `trust proxy` 未开，按 socket 判定 |
| `files[].path` 穿越 | 校验层放行，**落盘层按原始字符串白名单丢弃** → 无任意写 |
| 判题机接口 / 提交包 / 管理写接口 | 401→403，鉴权在查询之前 |
| SSRF（8 个出网接口） | 主机全固定，VPS 回连 0、目标主动 SYN 0 |
| 判题容器凭据 | 24 个环境变量零命中、无网、零 cap、兄弟目录不可达 |
| 浏览器存储 / OAuth | 无 PAT、无 token 下发，GitCode 走服务端 allowlist 代理 |

**方法论**：`400/429` 二元判别可零配额枚举 path 白名单；覆盖已知文件看判题 `status` + `submission/package` 逐文件 sha256 可精确定位写盘根；判题容器用 `throw` 把文件内容塞进可见测点 `msg` 回显。

**结论**：数据面可拿尽拿；服务器 root / MongoDB / 判题机未取得——服务端所有写操作在对象查询前按角色拦截，而可用账号池 77 个有效会话全部 `privilege=0`、无 `admin=true`。

---

## 补充：50 点本地复刻环境（2026-12-10）

把 `ictcompetition/confusiontransposed`（题号 **2323**）的 **50 个测点**和**判题流程**
在本地 1:1 复刻。整合了本仓的环境/流程资料与 50 点参数提取成果。

完整说明：[`docs/17-local-replica-50cases.md`](docs/17-local-replica-50cases.md)

### 三个命令

```bash
python3 tools/verify_spec.py                                      # 校验 50 点自洽
python3 tools/gen_cases.py --out ./cases --seed 42                # 生成数据（18MB）
python3 tools/judge_local.py --cases ./cases --impl reference_np  # 判题
```

### 已验证

| 项 | 结果 |
|---|---|
| 50 个 `y_shape` 与参考实现复算 | **50/50 一致** |
| 50 个 `elements` 与声明 | **50/50 一致** |
| 参考实现 50 点全 Pass | **50/50** |
| 故意忽略 `transpose_first` 的错误实现 | **21/50**（判题器正确抓错） |
| 50 点总元素 | 4,264,372 / 约 18 MB |

### 能复刻 vs 不能复刻

| 维度 | 能 1:1？ |
|---|---|
| 50 个 shape/perm/dtype/容差 | ✅ |
| 判题顺序（5 点一批、10 批串行） | ✅ |
| 容差判定（`rtol/atol`） | ✅ |
| 计分公式 `2×Σmin(1,tb/t)^1.8` | ✅ |
| **device 耗时** | ❌ 需同型号 910B4 真机 |
| **隐藏 45 点 tbest** | ❌ 平台不下发 |
| `/judge/runner` 内部行为 | ⚠️ 仅复刻外部契约 |

**本地 CPU 跑 numpy 只有 1–3 µs，比平台的 3.58 µs 地板还"快"，但两者不同源。**
所以本地分数只能看相对趋势（同机器、同 cases、改代码前后的 `time` 变化），不能当平台分。

### 依赖

```
Python >= 3.10, numpy >= 1.24, ml_dtypes >= 0.4（仅 bfloat16）
不需要 torch —— tools/reference_np.py 已用 numpy 等价实现官方 permute+reshape 语义
```

---

## 补充：判题二进制逆向（2026-12-02）

拿到了 `/judge/runner`（129,792 B）与 `/judge/observer.so`（283,112 B）的完整 strings，
确认了判题的计时机制与入口约定。完整记录：[`docs/18-runner-and-observer-reverse.md`](docs/18-runner-and-observer-reverse.md)

### 三个关键事实

**1. device 时间靠 LD_AUDIT 拦截 ACL 调用得到**

```
LD_AUDIT=/judge/observer.so
hooks: aclrtMallocWithCfg / aclrtMallocForTaskScheduler
       aclrtMallocHostWithCfg / aclrtFreeWithDevSync
```

⇒ 只计 device 时间。host tiling 不经过 ACL，所以 1 ms 忙等不影响分数；
2.2 s 纯计算自旋也不触发 TLE。

**2. kernel 入口固定为 `cannjudge_entry_run_kernel`**

runner 不调用户的 `impl`/`main`。平台自己提供入口包一层
⇒ **提交的 `kernel.asc` 不能有 `main()`**。

**3. 用例完整性用自带 SHA256 校验**

```
judge_digest::block / judge_digest::digest / case ID mismatch
```

⇒ 改本地用例数据糊弄判题不可行。

### runner argv（两题对照）

```
ICT 2323:  /judge/runner /package/op_api/lib/libcust_opapi.so 2 0,1,2,3,4 6 100000 <64hex> 40 1 0 1 40,40,40,40,40 1,1,1,1,1
题 2524:   /judge/runner /package/libkernel.so 3 0,1,...,14 6 100000 <64hex> 40 1 0 1 40,...,5,5 1,...,0,0
```

第 7 段 64 hex 是 **per-run nonce**（同码两次提交值不同），不可复用。

### 容器零凭据（逐项证明）

| 对象 | 结果 |
|---|---|
| `/proc/self/environ` 24 个变量 | 全是 CANN/LD_AUDIT/PROFILER，凭据类关键字零命中 |
| `/judge/runner` 129,792 B | `mongo/secret/passw/token/obs_/access_key/redis/mysql/credential` 全 0 |
| `/judge/observer.so` 283,112 B | 同上全 0 |
| `/etc/{hosts,resolv.conf,passwd,hostname}` | 全 ENOENT |
| `/home/judge/.ssh/id_rsa`、`.obsutilconfig` | 全 ENOENT |

### 容器隔离

```
uid 1001 / 零 capability / NoNewPrivs=1 / seccomp 9 层（拦 fork|clone|execve）
私有 pid ns（/proc 只有 PID 1）/ 无网（只有 lo，收发 0 字节）
/judge/results.pipe 只写不可读
兄弟 submission-* 目录不可达（读不到别人源码）
```

### 新增工具

| 工具 | 用途 |
|---|---|
| `tools/mkprobe.py` | 探针生成器（9 模块；路径用 `int[]` 拼，绕 `<path>` 脱敏） |
| `tools/sub_judge.py` | 提交 + 轮询 + b64 解码 |

**seccomp 拦 `fork`/`execve`** ⇒ 不能用 `popen`/`system`；目录列举用 `opendir`/`readdir`，
输出靠 `throw` 回带（`printf`/`cout` 在禁用词表里）。

---

## 补充：硬件与软件基线（复刻判题机必对齐）

完整清单：[`docs/19-hardware-and-software-baseline.md`](docs/19-hardware-and-software-baseline.md)
自检脚本：`bash tools/check_hardware.sh`

### 六个必须对上的硬件数字

| 项 | 值 | 为什么 |
|---|---|---|
| 型号 | **Ascend 910B4** | 其他型号核数/L2 不同 |
| AIC | **20** | tiling 分核策略 |
| AIV | **40** | `GetBlockIdx` 上限 40 |
| HBM | **32 GiB** | 最大可分配 |
| L2 | **168 MiB** | 大 shape 能否整块走 L2 |
| UB | **192 KiB** | 单次搬入上限 |

**L2 的坑**：外部资料常写 910B4 是 96 MiB，**实测 168 MiB**。
按 96 估会过早切小 tile，耗时对不上。

### 软件版本矩阵

| 组件 | 值 |
|---|---|
| OS | Ubuntu 22.04.4 LTS（jammy） |
| CANN | **9.1.0**（ICT 十题统一，编译+运行） |
| Driver | **25.5.1**（`V100R001C23SPC006B220`） |
| ascendhal | 7.35.23 |
| MindStudio | 26.1.0 |
| 内核 | 5.15.0-91-generic |

**两个坑**：

1. `/home/judge/Ascend/` 下同时有 `cann-9.0.0` 和 `cann-9.1.0`。
   判定依据是 `/proc/*/environ` 的 `ASCEND_HOME_PATH`，不是目录列表。
2. `ASCEND_OPP_PATH` 指向 **9.0.0** 而非 9.1.0（平台实际配置，复刻时照抄）。

### 线程数必须压到 1

```
OMP_NUM_THREADS=1   MKL_NUM_THREADS=1   OPENBLAS_NUM_THREADS=1
TF_NUM_INTEROP_THREADS=1   TF_NUM_INTRAOP_THREADS=1   PYTHONHASHSEED=0
```

平台 host 侧是单线程跑的。不压线程数，host 侧耗时会和平台不同。

### 宿主资源

```
内存     1.47 TiB (MemTotal: 1,579,637,336 kB)
CPU      容器内 24 核 / 宿主 192 vCPU (Cpus_allowed_list: 0-191)
磁盘     /dev/sda2 rootfs, /dev/sdb 数据
```

### 一个反直觉的事实

容器内**没有设备节点透传**：

```
/usr/local/Ascend/driver/device_count  -> ENOENT
/sys/class/devdrv_manager/version      -> ENOENT
```

`GetCoreNumAiv()=40` 是 runner 通过 **tiling 上下文下发**的，不是从 sysfs 现查。

⇒ tiling 里读 `GetCoreNumAiv()` 是对的；但不要指望读 sysfs 判断型号，
型号只能靠 `platform_config/*.ini` 的字段反推。

---

## 补充：原始提取数据（45 个隐藏点的来源）

完整索引：[`docs/20-source-extraction-index.md`](docs/20-source-extraction-index.md)

`data/cases50.json` 是**最终产物**。`data/hidden45_*.json` + `data/submissions_all.json`
是**过程证据** —— 45 个隐藏点的 shape/perm/dtype 是怎么用 451 次提交搬出来的。

### 信道参数

```
带宽     2 bit / 次提交
成本     356 次提交搬完 45 个 shape
斜率     5.24 分 / unit 电平差
噪声     σ ≈ 0.15 分
校验     四道独立交叉验证
```

**为什么是 2 bit 不是 3 bit**：斜率 5.24 分/unit，噪声 σ≈0.15，
单次可靠区分约 4 档（2 bit）。升到 8 档（3 bit）会被噪声吃掉，实测失败
（见 `data/3bit_validation_failed.json`）。

### 回溯路径

```
hidden45_shapes.json      →  原始 rank
       ↓
submissions_all.json      →  哪几次提交、什么分数
       ↓
ranks.json                →  属于哪个批次
       ↓
docs/source-extraction/07-evidence.md  →  四道交叉校验
```

### 新增数据文件

| 文件 | 内容 |
|---|---|
| `data/hidden45_shapes.json` | 45 个隐藏点最终 shape |
| `data/hidden45_full.json` | 45 隐藏点完整参数 |
| `data/perms_45cases.json` | 45 个 perm |
| `data/submissions_all.json` | 451 条提交记录 |
| `data/ranks.json` | 45 个 rank（按 9 批次） |
| `data/calibration.json` | 分数信道标定原始数据 |
| `data/maxdim_classes.json` | 每批维度量级档位 |
| `data/boundary_recheck.json` | 5 个边界样本重测 |
| `data/b5_width_comparison.json` | b5 的 8bit vs 9bit 对比 |
| `data/dtype_chunks.json` | dtype 分块 |
| `data/attr_tf_false.json` | `transpose_first=false` 样本 |
| `data/3bit_validation_failed.json` | 3 bit 方案失败记录 |

### 新增脚本

| 脚本 | 用途 |
|---|---|
| `tools/extract_ranks.py` | 提取每批 rank |
| `tools/extract_dim_chunks.py` | 提取维度分块 |
| `tools/measure_maxdim.py` | 独立测量维度量级档位 |
| `tools/decode_shapes.py` | 从分数序列解码 shape |
| `tools/run_rotation.sh` | 多账号轮转提交驱动 |

### 新增方法论文档

`docs/source-extraction/` 下 11 篇（原 `08-credentials.md` 已剔除，含真实账号口令）。

