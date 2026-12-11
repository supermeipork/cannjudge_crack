# cannjudge-mcp

CANNJudge 平台的**提交**与**接返** MCP 服务。

面向 `agy` / `pi` 两个 agent 通道，做到三件事：

1. **稳定提交** —— 白名单本地拦截、冷却账本、配额双账、幂等键、榜分保护
2. **完整接返** —— 50 个测点的 `time` / `best_time` / `ratio` / `term` / `headroom` /
   `sensitivity` 等全部参数，外加隐藏 45 点的聚合反推
3. **双协议接入** —— 标准 MCP（stdio / streamable-http）+ JSON-RPC/REST 薄封装

---

## 一、快速开始

```bash
# 1. 依赖
pip install --break-system-packages mcp starlette uvicorn

# 2. 生成配置模板
python3 -m cannjudge_mcp.server --init-config
# → ~/.cannjudge_mcp/config.json

# 3. 填 lane 凭据（cookie 从浏览器 devtools 复制 cannjudge_auth 的值）
$EDITOR ~/.cannjudge_mcp/config.json

# 4a. stdio 模式（Claude Code / Cursor 等 MCP 客户端）
python3 -m cannjudge_mcp.server

# 4b. HTTP 模式（同时提供 /mcp + /rpc + /tools）
python3 -m cannjudge_mcp.httpapi --port 8766
```

### 客户端配置（stdio）

```json
{
  "mcpServers": {
    "cannjudge": {
      "command": "python3",
      "args": ["-m", "cannjudge_mcp.server"],
      "env": { "CJ_CONFIG": "/root/.cannjudge_mcp/config.json" }
    }
  }
}
```

### agy / pi 接 HTTP

```bash
# 标准 MCP over HTTP
http://127.0.0.1:8766/mcp

# JSON-RPC 2.0
curl -X POST http://127.0.0.1:8766/rpc -H 'Content-Type: application/json' -d '{
  "jsonrpc":"2.0","id":1,"method":"tools/call",
  "params":{"name":"cj_quota","arguments":{"lane":"agy"}}
}'

# 直接 REST
curl -X POST http://127.0.0.1:8766/tools/cj_quota \
  -H 'Content-Type: application/json' -d '{"lane":"agy"}'
```

---

## 二、Lane 设计：agy 与 pi 为什么必须分开

平台的**冷却**和**配额**都是按**账号**算的：

| 资源 | 粒度 | 值 |
|---|---|---|
| 冷却 | 账号 | 180s，全局（跨题目、跨提交） |
| 配额 | 账号 | 50 / 天，UTC 16:00 重置 |

两个 agent 共用一个账号 → 互相抢冷却，提交会莫名 429。
所以每个 agent 分配一个 lane：

```json
{
  "default_lane": "agy",
  "lanes": {
    "agy": { "problem_id": "...", "account": { "cookie": "...", "uid": "..." } },
    "pi":  { "problem_id": "...", "account": { "cookie": "...", "uid": "..." } }
  }
}
```

- **lane 内串行** —— 进程内 `threading.Lock`，同 lane 并发提交直接 `BUSY` 报错
- **lane 间独立** —— 各自的 cooldown / quota / inflight 互不影响
- **跨进程兜底** —— SQLite `cooldowns` 表存 `last_submit`，重启不丢

所有工具都接受 `lane` 参数，不传用 `default_lane`（也可用 `CJ_LANE` 环境变量）。

---

## 三、稳定提交的六层保障

提交前依次跑这六道，任何一道拦下都**不扣配额**：

| # | 检查 | 拦下时 | 是否扣配额 |
|---|---|---|---|
| 1 | 文件白名单 | `VALIDATION` | 否（本地） |
| 2 | `main()` 检测 | `VALIDATION` | 否（本地） |
| 3 | 大小 / 文件数 | `VALIDATION` | 否（本地） |
| 4 | 幂等键（payload sha256） | `BUSY` | 否（本地） |
| 5 | 配额预检（平台 GET） | `QUOTA` | 否 |
| 6 | 本地冷却账本 | `COOLDOWN` | 否（本地） |

再加一道**榜分保护**：

> 平台 `ranking_submission_mode = "latest"` —— 每次提交都会**覆盖**榜单记录。
> 一次失败的提交会把好分数清零（实测：`meipork` 榜分从 74 变 0，只因最后一次 Runtime Error）。
>
> 所以 `cj_submit` 在提交前会先查当前榜分，若有分则返回 `guard_warning`。

### 白名单（ICT 实测）

```
路径前缀   op_host/  op_kernel/  op_api/
扩展名     .h  .cpp
文件数     ≤ 20
单文件     ≤ 512 KB
禁止       int main(  ← kernel 由平台包入口 cannjudge_entry_run_kernel
```

### 错误分类与计费

```
VALIDATION   400  白名单/格式      不扣
ELIGIBILITY  403  无参赛资格       不扣
COOLDOWN     429  冷却中           不扣（retry_after 秒）
QUOTA        429  当日额度耗尽     不扣（等 reset_at）
THROTTLE     429  网关限流         不扣
AUTH         401  cookie 失效      不扣（自动续期）
SERVER       5xx  平台错误         可能已扣（重试 3 次）
NETWORK      超时  结果未知         可能已扣（重试 3 次）
BUSY         本地 幂等/lane 占用   不扣
```

**长冷却不静默等待**：`retry_after > 8s` 时立即抛 `CooldownError`，
把 `retry_after` 交给上层决定。避免 MCP 工具调用被 180s 睡眠拖死。

---

## 四、接返参数：优化需要的全部字段

计分公式（实测）：

```
score = 2 × Σ(50) min(1, tbest_i / time_i) ^ 1.8      满分 100
```

### 单测点字段

| 字段 | 含义 |
|---|---|
| `time` | 平台下发的 device 耗时（µs） |
| `best_time` | 平台侧 tbest（全场最优） |
| `precision_ratio` | 精度达标比（1 = 达标） |
| `ratio` | `time / best_time`，>1 就是落后 |
| `term` | `min(1, best/time)^1.8`，该点得分系数 |
| `contribution` | `2 × term`，该点已拿的分 |
| `headroom` | `2 - contribution`，该点还能拿的分 |
| `gap_pct` | `(time-best)/best × 100` |
| `us_to_max` | 还要快多少 µs 才能吃满该点 |
| `sensitivity_pt_per_us` | `d(score)/dt`，每慢 1µs 损失多少分 |
| `at_tbest` | 是否已达/超过 tbest |
| `verdict` | `pass@tbest` / `pass~tbest(≤5%)` / … |
| `hidden` | 是否隐藏测点 |

**关键钳位**：`time <= best_time` 时 `term` 恒为 1，**再快也不加分**。
所以优化目标是"每个点压到 tbest 以内"，不是无限提速。

朴素微分：`d(score_i)/dt = -3.6 × b^1.8 / t^2.8`，在 `t = b` 处约 **-1.0 分/µs** —— 极其陡。

### 提交级聚合

| 字段 | 含义 |
|---|---|
| `score` / `score_source` | 榜单总分 + 来源（`detail` / `ranking`） |
| `score_gap_to_max` | 距满分差多少 |
| `aggregate.visible_term_sum` | 5 个可见点的 Σterm |
| `aggregate.hidden_term_sum_derived` | **隐藏 45 点的 Σterm 反推值** |
| `aggregate.hidden_implied_ratio_derived` | 隐藏点平均 `time/tbest` 反解 |
| `counts` | 各状态计数 |
| `msg_summary` | 失败测点的原始报错（编译/运行时） |

### 隐藏 45 点怎么"看到"

平台对隐藏点只回 `{"testcase_status":"Hidden","time":null,"precision_ratio":null}`，
`msg` 也没有。**但总分含它们**，于是可以反推聚合：

```
score = 2 × (Σvisible term + Σhidden term)
=>  Σhidden term = score / 2 - Σvisible term
=>  隐藏点平均 term = Σhidden / 45
=>  隐藏点平均 time/tbest = term^(-1/1.8)
```

实测（榜首 85.77 分）：

```
Σvisible term = 4.6178
Σhidden term  = 38.2672     (45 点)
隐藏平均 term  = 0.8504
隐含 ratio    = 1.0942       ← 隐藏点平均比 tbest 慢 9.4%
```

这是**唯一能观测到隐藏点性能的通道**，用来判断"隐藏 shape 上是不是明显更差"。

### 客户端观测字段

`submit_at` / `result_at` / `wall_seconds` / `judge_seconds` /
`poll_rounds` / `http_attempts` / `cooldown_waited` /
`quota_used_before` / `payload_sha256` / `n_files` / `n_bytes`

---

## 五、工具清单（17 个）

### 诊断

| 工具 | 用途 |
|---|---|
| `cj_health` | 连通性、cookie、配额、冷却、RTT —— 上线前先跑 |
| `cj_whoami` | 账号身份 + cookie 剩余有效期 |
| `cj_lanes` | 所有 lane 的 inflight / 冷却 / 上次错误 |

### 账号

| 工具 | 用途 |
|---|---|
| `cj_login` | 邮箱+密码重新登录（自动解 SVG 验证码） |
| `cj_quota` | ledger / used / limit / remaining / reset_at |
| `cj_cooldown` | 本地冷却剩余（不发请求） |

### 提交

| 工具 | 用途 |
|---|---|
| `cj_submit` | 提交并等待，返回完整参数 |
| `cj_submit_async` | 提交不等待，立即返回 sid |
| `cj_poll` | 轮询 sid 到终态 |
| `cj_get` | 取 sid 结果（一次请求） |

### 分析

| 工具 | 用途 |
|---|---|
| `cj_analyze` | 瓶颈排序 + 隐藏反推 + 到目标分的两条路径 |
| `cj_compare` | 两次提交逐点 delta，预测分差 vs 实际分差 |
| `cj_stability` | 同 payload 多次提交的 `cv_pct` —— 噪声地板 |

### 榜单 / 历史 / 导出

| 工具 | 用途 |
|---|---|
| `cj_leaderboard` | 排行榜（score 的唯一来源） |
| `cj_my_rank` | 我的榜位与当前分（提交前看会不会覆盖） |
| `cj_history` | 本地提交历史 |
| `cj_export` | 导出 JSON / CSV 到磁盘 |

---

## 六、典型工作流

```
1. cj_health              确认通畅
2. cj_my_rank             看当前榜分（会不会被覆盖）
3. cj_submit              提交，拿回 50 点参数
4. cj_analyze             瓶颈排序 + 隐藏反推
5. 改代码
6. cj_submit              再提交
7. cj_compare             逐点 delta，预测 vs 实际
8. cj_stability           多次提交确认改进超噪声
```

### 关于"改进是否可信"

同一 payload 的耗时 `cv_pct` 通常 1–5%。
**改进幅度小于 1 个 `cv` 的，视为噪声**，不要当成真优化。

用 `cj_stability(sids=[...])` 量化，而不是靠感觉。

---

## 七、测试

```bash
# mock 服务端：验证提交/轮询/429/配额/幂等/持久化全链路（不碰真平台）
PYTHONPATH=. python3 tests/test_mock.py        # 49/49

# 真实数据：验证解析/分析/反推/导出（用平台抓下来的真实响应）
PYTHONPATH=. python3 tests/test_real_data.py   # 39/39
```

---

## 八、已知边界

| 项 | 说明 |
|---|---|
| 提交详情不含 `score` | 平台只在榜单接口给总分，`_post_process` 会从 `?q=<nickname>` 补 |
| `cj_poll` 的 `wall_seconds` | 从轮询开始算，不含此前等待；`judge_seconds` 用 `create_time` 才对 |
| 隐藏点 `tbest` | 平台不下发，只能用聚合反推均值 |
| `msg` 大小 | 可见点平台不遮蔽，实测可达 ~9.5KB；默认截断 1200 字符 |
| 跨 lane 查 sid | 用默认 lane 的 cookie 查，可能 403 |

---

## 九、安全

- 配置文件在 `~/.cannjudge_mcp/config.json`，**不进仓库**
- 密码仅用于自动续期，可留空只填 cookie
- 状态库 `~/.cannjudge_mcp/state.db` 记录提交历史，注意清理
