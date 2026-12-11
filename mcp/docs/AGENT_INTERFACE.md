# agy / pi 接口契约

两个 agent 通过**同一套工具**访问平台，靠 `lane` 参数区分身份。
本文件是**契约**：字段名、类型、语义、错误码，都以此为准。

---

## 一、为什么是 lane 而不是两套服务

平台的冷却与配额**按账号**算：

| 资源 | 粒度 | 值 |
|---|---|---|
| 冷却 | 账号 | 180s，全局（跨题目、跨提交） |
| 配额 | 账号 | 50 / 天，UTC 16:00 重置 |

如果 agy 和 pi 共用一个账号：一个提交后，另一个必然吃 429。

所以设计成：

```
一个 MCP 服务
├── lane "agy"  → 账号 A（cookie A，配额 A，冷却 A）
└── lane "pi"   → 账号 B（cookie B，配额 B，冷却 B）
```

**agy 和 pi 各自拿一个 lane，互不干扰。**

---

## 二、三种接入方式（任选）

### 方式 1：标准 MCP（推荐）

```bash
python3 -m cannjudge_mcp.httpapi --port 8766
```

端点 `http://127.0.0.1:8766/mcp`（streamable-http）。

或者在客户端配置里起 stdio：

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

### 方式 2：JSON-RPC 2.0

```http
POST http://127.0.0.1:8766/rpc
Content-Type: application/json

{"jsonrpc":"2.0","id":1,"method":"tools/list"}
{"jsonrpc":"2.0","id":2,"method":"tools/call",
 "params":{"name":"cj_submit","arguments":{"files":[...],"lane":"agy"}}}
```

支持的 method：`tools/list` / `tools/call` / `ping`。支持批量（数组）。

### 方式 3：直接 REST

```http
POST http://127.0.0.1:8766/tools/cj_submit
Content-Type: application/json

{"files":[...], "lane":"agy"}
```

---

## 三、lane 的确定顺序

1. 工具参数里的 `lane`（最高优先）
2. 配置文件 `default_lane`
3. 环境变量 `CJ_LANE`
4. 只有一个 lane 时自动选它

**建议 agy 和 pi 都显式传 `lane`**，别依赖 default。

---

## 四、核心工具契约

### `cj_submit`

提交并等待。**这是主入口。**

**入参**

| 名 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `files` | `[{path, content}]` | ✓ | — | `path` 必须在 `op_host/` `op_kernel/` `op_api/` 下，`.h`/`.cpp` |
| `problem_id` | string | | lane 配置 | 题目 ObjectId |
| `lane` | string | | default | `agy` / `pi` |
| `force` | bool | | `false` | 绕过幂等键（相同 payload 重发） |
| `wait_cooldown` | bool | | `true` | 冷却期内是否自动等；`false` 则直接报 `COOLDOWN` |
| `guard_score` | bool | | `true` | 提交前查榜分，有分则给 `guard_warning` |
| `deadline` | number | | 600 | 轮询上限秒数。**建议传 240**（多数客户端 60s 超时） |

**返回（成功）**

```json
{
  "ok": true,
  "sid": "6b1bff0585ad43bbe08ba4ef",
  "status": "Pass",
  "terminal": true,
  "lane": "agy",

  "score": 74.32,
  "score_source": "ranking",
  "score_max": 100,
  "score_gap_to_max": 25.68,

  "counts": {"Pass": 5, "Hidden": 45},
  "total_testcase_count": 50,

  "aggregate": {
    "n_total": 50, "n_pass": 5, "n_fail": 0, "n_hidden": 45,
    "visible_term_sum": 4.6178,
    "visible_mean_ratio": 1.0942,
    "hidden_term_sum_derived": 38.2672,
    "hidden_mean_term_derived": 0.8504,
    "hidden_implied_ratio_derived": 1.0942
  },

  "cases": [ { ...50 项... } ],
  "bottlenecks": [ { ...前 10... } ],

  "client": {
    "submit_at": 1765...,
    "result_at": 1765...,
    "wall_seconds": 48.3,
    "judge_seconds": 46.1,
    "poll_rounds": 6,
    "http_attempts": 1,
    "cooldown_waited": 0.0,
    "quota_used_before": 12,
    "quota_limit": 50,
    "payload_sha256": "d90eabde...",
    "n_files": 3,
    "n_bytes": 41203
  },

  "guard_warning": "当前榜单分 74.32（status=Pass）…"
}
```

**单个测点（`cases[i]`）**

```json
{
  "i": 0,
  "status": "Pass",
  "verdict": "pass+20%内",
  "time": 4.3267,
  "best_time": 3.5833,
  "precision_ratio": 1.0,
  "ratio": 1.2074,
  "term": 0.7123,
  "contribution": 1.425,
  "headroom": 0.575,
  "gap_pct": 20.74,
  "us_to_max": 0.7433,
  "sensitivity_pt_per_us": -0.5926,
  "at_tbest": false,
  "hidden": false,
  "testcase_id": "6ad9878b3ff2fef7e8fe31c6",
  "type": "default",
  "platform_score": 0
}
```

隐藏点长这样（`time`/`best_time`/`term` 全 null，这是平台行为，不是解析失败）：

```json
{"i": 5, "status": "Hidden", "verdict": "hidden(未下发)",
 "time": null, "best_time": null, "ratio": null, "term": null,
 "contribution": null, "headroom": null, "hidden": true}
```

**返回（失败）**

```json
{"ok": false, "error": {
  "code": "VALIDATION",
  "message": "op_kernel/x.cpp 含入口函数 'int main(' —— kernel 由平台包入口，禁止自带 main",
  "billable": false,
  "retryable": false,
  "http_status": null,
  "detail": {"errors": ["..."], "warnings": ["..."]}
}}
```

---

## 五、错误码表（agent 必须按这个分支）

| `code` | `billable` | `retryable` | agent 该做什么 |
|---|---|---|---|
| `VALIDATION` | 否 | 否 | 改代码/路径，**不要重试** |
| `ELIGIBILITY` | 否 | 否 | 该账号无资格，**不要重试**，换 lane |
| `QUOTA` | 否 | 否 | 等 `reset_at`（返回体里有），或换 lane |
| `COOLDOWN` | 否 | **是** | 等 `retry_after` 秒后重试，或传 `wait_cooldown=true` |
| `THROTTLE` | 否 | 是 | 几秒后重试 |
| `AUTH` | 否 | 是 | cookie 失效 → `cj_set_cookie` |
| `BUSY` | 否 | 是 | 幂等命中或 lane 被占，等一下或 `force=true` |
| `SERVER` | **可能** | 是 | 已重试 3 次；先 `cj_quota` 确认是否扣了 |
| `NETWORK` | **可能** | 是 | 结果未知；先 `cj_quota`，再用 `cj_history` 找 |
| `NOT_FOUND` | 否 | 否 | sid 错 |
| `CONFIG` | 否 | 否 | 配置问题 |

**关键**：`billable=false` 的错误**没有消耗配额**，可以放心重试逻辑。

---

## 六、`cj_submit` 的时序（agent 超时怎么处理）

```
t=0     校验（本地，~1ms）
        ↓
t≈0     GET  配额          ~200ms
        ↓
t≈0     GET  榜分（guard） ~200ms
        ↓
t≈0     POST 提交          ~500ms
        ↓
t=0..   GET  轮询 ×N       2s → 2.8s → 3.9s → 5.5s → 7.7s → 10.8s → 15s（封顶）
        ↓
        GET  榜分（补分）   ~200ms
        ↓
t≈30-90s  返回
```

**如果你的客户端工具超时 < 90s**，有两套方案：

```json
// 方案 A：给 deadline 设小，超时后用 cj_poll 续
cj_submit(files, deadline: 45)       // 可能返回 status="TIMEOUT" + sid
cj_poll(sid)                          // 接着拿

// 方案 B：干脆异步
{cj_submit_async(files)} → {"sid": "...", "next": "cj_poll(sid='...')"}
cj_poll(sid)
```

---

## 七、最小工作流（照着抄）

```
# 1. 确认通畅
cj_health(lane="agy")
# → 看 lanes.agy.ok == true, quota.can_submit == true

# 2. 看会不会覆盖好分
cj_my_rank(lane="agy")
# → score > 0 时小心，失败的提交会清零

# 3. 提交
cj_submit(files=[...], lane="agy", deadline=240)
# → ok=true, status="Pass", score=74.32

# 4. 找瓶颈
cj_analyze(sid="<上一步的 sid>", lane="agy")
# → bottlenecks_by_headroom[0] 就是最该改的点
# → aggregate.hidden_implied_ratio_derived 看隐藏面表现

# 5. 改代码 → 再提交 → 对比
cj_submit(files=[...改过的...], lane="agy")
cj_compare(sid_a="<旧>", sid_b="<新>", lane="agy")
# → summary.delta_score_predicted vs delta_score_observed

# 6. 确认改进超噪声
cj_stability(sids=["a","b","c"], lane="agy")
# → mean_cv_pct 是噪声地板；改进小于它就不可信
```

---

## 八、agy 与 pi 的职责划分建议

两个 lane 是**独立账号**，配额各自 50/天。合理分工：

| | agy | pi |
|---|---|---|
| 定位 | 主力优化 | 试验/探索 |
| 用途 | 验证过的改动，冲分 | 试探性改动、A/B 对比 |
| 提交节奏 | 少而准 | 可以浪费配额试 |
| 榜分保护 | 开（`guard_score=true`） | 关（`guard_score=false`） |

**注意**：两个 lane 如果提交同一题，会**互相覆盖榜单记录**（`latest` 模式）。
想保留好分，就让一个 lane 专注冲分，另一个用别的题目做实验。

---

## 九、并发约束（重要）

- **同一 lane 不允许并发提交**。第二次调用直接返回 `BUSY`（非阻塞）
- **lane 之间可以并发**（不同账号，不同配额/冷却）
- **服务必须单进程运行**。lane 锁是进程内 `threading.Lock`；
  `uvicorn --workers > 1` 会让隔离失效

---

## 十、不做什么（明确边界）

- 不做自动登录续期 —— 平台登录接口不签发 cookie（实测），靠 `cj_set_cookie` 注入
- 不做配额"优化" —— 只如实报告 `used/limit`，不改不绕
- 不猜隐藏点 `tbest` —— 只给聚合反推，不给单点伪造值
- 不做本地计时冒充平台时间 —— `time` 永远是平台下发的 device 耗时
