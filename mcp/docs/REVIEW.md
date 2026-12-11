# 深度 Review：cannjudge-mcp v1.0.0

写给后来看这份代码的人（以及我自己）。不是功能说明书 —— 是**判断记录**：
哪些地方凭什么这么写、哪些地方我验证过、哪些地方还没验证、哪些是设计缺陷。

---

## 一、先说我改了三次设计的地方

### 1. 429 冷却：从「自动等待」改成「短等待 + 长抛出」

**初版**：任何 429 都在 HTTP 层按下 `retry_after` 睡完再重试，最多 2 次。

**问题**：平台冷却实测 **180s**。MCP 工具调用在 HTTP 层睡 180s，客户端早就超时了，
而且这 180s 里调用方拿不到任何信息，只能干等或者强杀。

**现版**：`retry_after <= 8s` 才在 HTTP 层等；超过就抛 `CooldownError(retry_after=...)`，
把「等多久」的决策权交给上层 agent。

验证：`tests/test_mock.py [9]` —— 180s 冷却场景下 `dt=0.0s` 立即返回，
`retry_after=180.0`，只打 1 次请求。

**这条很重要**，因为它是「稳定提交」和「稳定调用」的冲突点：
平台要你等，但 agent 不能被阻塞。分开处理才对。

### 2. cookie 自动续期：从「密码登录」改成「cookie 注入」

**初版**：`cj_login(email, password)` 走 `/api/users/login`，解 SVG 验证码拿 cookie。

**实测否掉了这个假设**：

```
POST /api/users/login  {"email","password","captchaId","captchaCode"}
-> 200  {"_id":"...","ID":17990,"nickname":"cjgajjmdr",...}     ← 只回 user 对象
Set-Cookie: cannjudge_auth=; Path=/api/submissions; Expires=1970    ← 只有一条清空
```

试过带 `Origin`/`Referer`/`X-Requested-With`，结果一样。
也验证了不是「先登录再调 me 接口才有 session」—— `/api/me/overview` 不带 cookie 直接 401。

**结论**：这个部署的登录接口**不签发 `cannjudge_auth`**。
所以密码换 cookie 这条路走不通，自动化续期不可行。

**现版**：
- `cj_login` 保留，但会明确报「平台不签发 cookie」并提示替代方案
- 新增 `cj_set_cookie`：运行时注入，自动解析 `uid`/`exp`，**注入后立即验证，失败自动回滚**

验证：注入合法 cookie → `verified:true, nickname:meipork`；
注入签名篡改的 cookie → `rolled_back:true`，原 cookie 仍可用。

**这是本次 review 最有价值的发现** —— 它把一个「看起来能用但会静默失败」的功能，
变成了「明确不可用 + 有替代路径」。

### 3. 榜分保护：从「没有」加上去

**发现**：`ranking_submission_mode = "latest"`。

实测证据：`meipork` 在 2323 题上，最后一次提交是 `Runtime Error`（2026-12-11T13:47:49Z），
榜单分直接变成 **0**，rank 掉到 750。之前 Pass 的提交分被完全覆盖。

**后果**：如果 agent 在没本地验证的情况下提交一个必然编译失败的版本，
会把已有的好分数清掉 —— 这不是"少一次机会"，是**丢分**。

**现版**：`cj_submit(guard_score=True)` 提交前查 `cj_my_rank`，有分则返回 `guard_warning`。

**局限**：目前只是**警告**，没有强制拦截。
因为"当前分低、想赌一把"是合理需求，硬拦会挡路。
如果之后要硬拦，加一个 `min_score_to_keep` 参数即可，位置已经留好。

---

## 二、逐模块 review

### `errors.py` — 错误分类（217 行）

核心是一个 `billable` 标记。分类依据是平台实测：

| 错误 | 扣配额 | 依据 |
|---|---|---|
| 白名单 400 | 否 | 本地就能判，不发请求 |
| 资格 403 | 否 | 配额查询在资格检查之后 |
| 冷却 429 | 否 | 响应里 `retry_after_seconds` 说明还没执行 |
| 404 | 否 | |
| 5xx / 超时 | **可能** | 请求可能已进队列 |

**为什么"可能已扣"按 true 处理**：宁可多记一次配额（下次预检会自动纠正），
也不要少记导致超额提交被 429。预检每次从平台拉真实值，所以本地偏差会自愈。

**风险点**：`classify()` 靠字符串匹配 `"HUAWEI_TEAM"` / `"eligib"` / `"资格"` 来区分 403 类型。
平台改文案就会失效，退化成 `EligibilityError`（仍然不扣配额，方向安全）。
但会让 `AUTH` 误判 —— 401 那条是独立分支，不受影响。可接受。

### `http.py` — HTTP 层（195 行）

- 用 `urllib` 而不是 `requests`：少一个依赖，任何 agent 环境都能跑
- 4xx 不重试（429 除外），5xx 指数退避 `1.5^n + jitter`
- **坑**：`assert last_err is not None`，`python -O` 会禁掉 assert。
  不过走到那里 `last_err` 必定有值（`classify` 返回 None 时已经 early return），
  assert 只是给读代码的人看的。真出问题也是抛一个 `CJError`，不会静默。

**没做的**：没有连接池复用。每次 `urlopen` 新建连接。
一次提交大约 10-20 个请求（提交 + 轮询 + 配额 + 榜单），多花几十毫秒 TLS。
对这个场景可忽略，但如果以后要做批量提交，应该换 `http.client.HTTPConnection` 复用。

### `auth.py` — cookie 解析（186 行）

**这是设计上最优雅的地方**：cookie 是

```
base64url({"uid": "...", "exp": <ms>}) + "." + base64url(HMAC-SHA256)
```

payload **不加密**，所以不用请求就能读出 `uid` 和过期时间。
这让「提前 120s 预警」变成纯本地操作，零网络开销。

`_solve_captcha` 从 SVG 的 `<text>` 里抠字符 —— 平台把验证码明文写在 SVG 里，
不是图片。这条在历史踩坑记录里提过要用双正则，现在的正则 `<text[^>]*>([^<]*)</text>`
两种形态都能覆盖。

### `store.py` — 持久化（199 行）

SQLite + WAL。三张表：`submissions` / `cooldowns` / `quota`，加一张 `events` 审计。

**为什么用 SQLite 而不是 JSON 文件**：agy 和 pi 是两个**独立进程**，
共用一个状态库。JSON 文件在两个进程同时写的时候会互相覆盖。
SQLite 的 `busy_timeout=15000` 能扛住。

**没做的**：`result_json` 只存 `include_msg=False` 的版本，丢了原始 `msg`。
所以 `cj_analyze` 一个**存下来的** sid 时，`msg_summary` 是空的。
这是有意的 —— 完整 msg 可达 9.5KB/点，50 点就是 475KB，全存会让库迅速膨胀。
需要 msg 就重新 `cj_get` 一次。

### `models.py` — 结果模型（446 行）

**计分公式是这里的一切**：

```
score = 2 × Σ(50) min(1, tbest/time)^1.8
```

派生量全部由这个式子推出来，不是猜的：

```
ratio       = time / best_time
term        = min(1, best/time)^1.8
contribution = 2 × term
headroom     = 2 − contribution
sensitivity  = −3.6 × b^1.8 / t^2.8       (d score / d time)
```

**必须理解的钳位**：`min(1, ...)`。
`time <= best_time` 时 `term` 恒为 1 —— **再快也不加分**。
所以"把所有点压到 tbest 以内"是唯一目标，无脑提速是浪费。

`sensitivity` 在 `t = b` 处约 **−1.0 分/µs**。这个数字很吓人：
比 tbest 慢 1µs，就少 1 分。50 个点各慢 1µs，总分少 50 分。
这就是为什么榜首 85.77 分看起来很高，其实每个点平均只慢 9%。

**`derived_hidden_term_sum()`** 是这份代码里我最满意的一处：

```
score = 2 × (Σvisible term + Σhidden term)
=>  Σhidden term = score/2 − Σvisible term
```

平台把隐藏点的 `time` 全屏蔽了（`time:null`，`best_time:null`，连 `msg` 都没有），
**但总分含它们**。减去已知的可见部分，就得到隐藏部分的聚合值。

实测榜首：

```
Σvisible = 4.6178
Σhidden  = 38.2672  (45 点)
隐藏平均 term = 0.8504
隐含 ratio    = 1.0942
```

这是**目前唯一能观测隐藏点性能的通道**。

**局限**：只能得聚合，得不出单点。
而且依赖 `score` 可用 —— 如果榜单接口挂了，这个通道就断了。
另外 `len(cases) < total_testcase_count` 时（判题中途）不反推，防脏数据。

### `analysis.py` — 分析（295 行）

- `analyze()`：瓶颈排序（按 headroom 降序 = 最该优化的点）+ 到目标分的两条路径
- `compare()`：逐点 delta + **预测分差 vs 实际分差**（用来校验公式理解对不对）
- `stability()`：同 payload 多次提交的 `cv_pct`，量化噪声地板

**`compare` 里那个 `prediction_error` 字段是我特意加的**：
如果 `delta_score_predicted` 和 `delta_score_observed` 长期对不上，
说明计分公式理解错了（比如 1.8 这个指数、或者分母不是 tbest）。
这是一个自检仪表。

**没做的**：没有自动回归分析（哪些 shape 特征导致慢）。
数据（`cases50.json` 有 dtype/shape/rank/perm）和结果（time）都在，做得到，
但需要更多样本才能得出可信相关性。留给下一版。

### `client.py` — 提交主流程（616 行）

提交顺序：**校验 → 幂等 → cookie → 配额 → 冷却 → 榜分 → 发请求 → 轮询 → 补分 → 落库**

几个刻意的地方：

1. **配额预检在冷却之前**。配额耗尽时直接报错，不让 agent 白等 180s 冷却。
2. **榜单分要二次确认**：`_post_process` 只在 `row["submission_id"] == res.sid` 时才认分。
   否则可能是别的提交覆盖后的旧分，会误读。
3. **`_ranking_row` 用 `?q=<nickname>` 过滤**。实测 `total=1`，一次请求精确定位，
   不用翻 38 页。这个参数在 api 路径表里没有，是试出来的。
4. **`poll_interval` 从 2s 起，每次 ×1.4，上限 15s**。
   判题 50 点大约 30-90s，这样 6-8 轮就能拿到，不会把平台打爆。

**已知缺陷**：

- `poll_into()` 被 `cj_poll` 调用时 `submit_at` 设成轮询开始时间，
  所以 `wall_seconds` 只是轮询耗时，不是总耗时。`judge_seconds` 用 `create_time` 算才是对的。
- 跨 lane 查 sid：用默认 lane 的 cookie 去查别的 lane 的提交，可能 403。
- 没有处理"提交成功但轮询全部失败"的情况：结果是 `status` 保持 `Running` 或 `TIMEOUT`，
  但 `sid` 已经返回，可以事后 `cj_get`。

### `lanes.py` — 通道隔离（110 行）

进程内 `threading.Lock` + SQLite 时间戳双重保护。

**为什么必须隔离**：冷却和配额都是**按账号**算的。agy 和 pi 共用一个账号就互相抢。

**缺陷**：`threading.Lock` 是进程内的。如果 HTTP 服务开多 worker（uvicorn `--workers 4`），
每个 worker 有自己的锁，隔离就失效了。
**必须单 worker 运行**。这一点在 README 里没写清楚，是我的疏忽 —— 现补在这。

好在 SQLite 那层还在：`cooldowns.last_submit` 是跨进程的，
多 worker 下至少不会两个进程都以为自己在冷却期外（虽然仍有 race window）。

### `server.py` — MCP 工具层（448 行）

18 个工具。设计取舍：

- **所有工具都返回 dict，不抛异常**。异常转成 `{"ok": false, "error": {...}}`。
  因为 MCP 工具抛异常时，agent 拿到的信息比结构化错误少得多。
- **`cj_submit` 用 `try/finally` 释放 lane 锁**。初版只在成功/捕获 `CJError` 时释放，
  如果 `to_dict()` 抛了非 `CJError`，锁会永久泄漏。已修。
- **`deadline` 参数**：默认走 `cfg.poll_deadline=600s`。
  但很多 MCP 客户端有 60s 超时，所以实践中应该传小一点（比如 240），
  超时后用 `cj_poll` 续。这是 usage 层面的坑，不是代码能解决的。

### `httpapi.py` — HTTP 桥（217 行）

同时挂三个东西：`/rpc`（JSON-RPC）、`/tools/{name}`（REST）、`/mcp`（标准 MCP）。

**踩了两个坑**：

1. `Mount("/mcp", app=streamable_http_app())` → 307 重定向到 `/mcp/` → 404。
   因为 Mount 会剥掉前缀，内层 app 收到 `/` 但它的路由是 `/mcp`。
   **解法**：把 MCP app 挂在 `/` 放在路由表最后，前面精确路由先匹配。
2. `RuntimeError: Task group is not initialized`。
   MCP 的 session_manager 需要 lifespan 跑起来，被 Mount 的子 app 不会自动跑。
   **解法**：在主 app 的 lifespan 里手动 `async with mcp_app.router.lifespan_context(mcp_app)`。

这两条都是不看源码就想不到的，记在这里省下次的时间。

---

## 三、验证覆盖

### 已用真实平台数据验证（39 项）

`tests/test_real_data.py`，数据源是平台真实响应（`runs/**/*.res.json`）：

- 真实 ICT 2323 响应：50 点、5 可见 45 隐藏、`total_testcase_count=50` ✓
- `best_time` 与人工核对值完全一致：`[3.5833, 3.3767, 3.3967, 3.4667, 3.3933]` ✓
- 隐藏点 `time/best_time/term` 全为 `None` ✓
- 公式自洽：`term == min(1, best/time)**1.8` ✓
- 榜首数据反推：`Σhidden=38.2672`，`(Σvis+Σhid)×2 == 85.77` 精确 ✓
- 白名单：真实模板通过；21 文件拒；513KB 拒 ✓

### 已用 mock 服务端验证（49 项）

`tests/test_mock.py`，本地 HTTP 服务模拟真实 API 形状：

- 正常提交 → 3 轮轮询 → 50 点解析 → 榜单补分 ✓
- 幂等拒绝 / `force` 绕过 ✓
- 白名单本地拦截（**并断言未发请求**）✓
- 配额耗尽（断言未发请求）✓
- 429 短冷却自动重试 ✓
- 429 长冷却立即抛出（不阻塞）✓
- 5xx 重试 3 次后上报 ✓
- 持久化 / 历史 / 冷却记账 ✓
- Compile Error 的 msg 回传 ✓

### 未验证（重要）

| 项 | 为什么没验 | 怎么验 |
|---|---|---|
| **真实提交一次** | 配额耗尽（`used=50/50`，reset `2026-12-11T16:00Z`） | reset 后跑 `tests/test_live.py` |
| 真实 403 资格错误 | 探针账号密码已失效，farm 账号无法登录 | 用有资格的账号提交到无权限题目 |
| `pi` lane 端到端 | 探针密码 401 | 用户提供有效 cookie |
| 并发多 worker | 有意只支持单 worker | — |

**这是这份 review 最该强调的一句**：
提交主流程（`submit()` 里的 6 道检查 + 发请求 + 轮询 + 补分）只在 mock 上验过，
**没在真实平台上跑过一次完整提交**。所有真实数据验证的都是**接收侧**（解析/分析）。
第一次真实提交建议人工盯着看。

---

## 四、我认为还能改进的（按价值排序）

1. **硬拦榜分覆盖** —— 加 `min_score_to_keep`，低于它拒绝提交。现在只有警告。
2. **shape 特征回归** —— 用 `cases50.json` 的 dtype/rank/shape 和实测 time 做回归，
   回答"哪类 shape 慢"。数据都有，缺样本量。
3. **隐藏点反推的置信区间** —— 现在只给均值。加上"如果可见点测量噪声是 σ，那隐藏均值的不确定度是多少"。
4. **`msg` 压缩存储** —— 现在存库时丢了 msg，导致历史提交的报错不可回溯。可以 gzip 存。
5. **多 worker 支持** —— 把 lane 锁换成分布式（SQLite `BEGIN IMMEDIATE` 事务锁）就能开多 worker。

---

## 五、一句话结论

**接收侧（解析、派生指标、隐藏反推、分析）在真实数据上验证充分，可以用。
提交侧的防护逻辑在 mock 上验证充分，但真实提交一次都还没跑过 —— 配额 reset 后第一件事就是验它。**
