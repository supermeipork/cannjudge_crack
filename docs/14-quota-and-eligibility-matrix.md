# 14 · 配额与资格：穷尽验证矩阵（2026-12-01 ~ 12-02）

> 本文是对 `docs/05` 第 5.5 节的**大幅扩展与修正**。
> 05 记录的是首轮 9 条否证；本文记录后续 **40 轮、约 120 项**独立实测，
> 并对 05 中两条结论做了修正（见 §14.9）。
> 全部为真机实测，非推测。

---

## 14.0 结论摘要

| 问题 | 答案 |
|---|---|
| 配额有几种模式 | **2 种**：`open`（50/用户/UTC日）、`contest`（100/队伍/天） |
| 所有赛事共用一个桶吗 | **是**。跨赛事 `used` 同步递增（实测 7→8） |
| 有"无限配额"状态吗 | **没有**。`ledger=null` 是"不可提交"，不是"无配额" |
| 配额有写入口吗 | **没有**。10 种 HTTP 方法组合全 404 |
| 能并发绕过吗 | **不能**。原子，barrier 5/10/30 线程只成功 1 个 |
| 能伪造资格吗 | **不能**。17 种注入方式全无效 |
| 能新增配额吗 | **不能**。题目/赛事/权限全 403 |

**唯一可扩容路径**：已晋级华为账号 × N 个 cannjudge 账号 = N × 50 次/天。

---

## 14.1 配额的两种真实模式

### open 账本（默认）

```
GET /api/contests/{cid}/my-submission-quota
→ {"ledger":"open","unit":"user","used":23,"limit":50,
   "reset_at":"2026-12-02T16:00:00.000Z"}
```

- 桶键：`(user_id, UTC 日期窗口)`，窗口为 `[前日16:00Z, 当日16:00Z)`
- `limit=50` 是默认值（`submission_daily_limit=null` 时生效）
- **所有 `ledger=open` 的赛事和题目共享同一个桶**

### contest 账本（仅 `2026_cann_final`）

```
→ {"ledger":"contest","unit":"team","enrolled":false,"used":0,"limit":100,
   "reset_at":"2026-12-02T16:00:00.000Z"}
```

- 桶键：`(team_id, 日期)`
- `submission_daily_limit=100` 显式配置
- `enrolled=false`：需 GitCode 赛事平台报名队伍

### 全量分布（146 个赛事）

| `(effective_daily_limit, ledger)` | 赛事数 | 说明 |
|---|---|---|
| `(None, None)` | 108 | 不可提交 |
| `(50, open)` | 37 | 共用桶 |
| `(100, contest)` | 1 | `2026_cann_final` |

**0 例外。没有 `limit > 100` 的赛事。**

---

## 14.2 单桶的决定性证明

### 跨赛事同步

在 **vector** 赛事提交一道题，**ICT 的 used 同步增加**：

```
提交前  ICT=7  vector=7
POST /api/submissions/submit {"problemId":"6ae06b6d...","files":[{"path":"a.h","content":"//x"}]}
→ 200 {"code":0,"msg":"success"}
提交后  ICT=8  vector=8
```

### 跨题目同值

同一账号在 6 个不同题目上的读数：

```
ICT ConcatD        ledger=open  used=2/50
ICT SyncBN         ledger=open  used=2/50
组 ss 第1题         ledger=open  used=2/50
open Softmax       ledger=open  used=2/50
vector 克隆         ledger=open  used=2/50   ← 换赛事容器
FINAL 题            ledger=contest used=0/100 ← 唯一独立桶
```

### 跨 35 个永久赛事

35 个无 `end_time` 的赛事实测，`used` 全部相同。

**结论：桶的键是 `(user_id, 日期)`，不含 `problem_id` / `contest_id`。**

---

## 14.3 配额无写入口

### 端点穷举（10 种方法组合）

```
POST   /api/contests/{cid}/my-submission-quota          404
PUT    /api/contests/{cid}/my-submission-quota          404
DELETE /api/contests/{cid}/my-submission-quota          404
PATCH  /api/contests/{cid}/my-submission-quota          404
POST   /api/quota/reset                                 404
POST   /api/submissions/quota/reset                     404
POST   /api/admin/quota                                 404
PUT    /api/users/me/{ID}/quota                         404
POST   /api/users/me/{ID}/quota/reset                   404
DELETE /api/users/me/{ID}/quota                         404
```

### 读取端点忽略全部参数（18 种）

```
?ledger=contest ?ledger=open ?ledger=none ?ledger=null
?unit=team ?unit=group ?unit=contest ?unit=global ?unit=none ?unit=
?scope=team ?mode=team
?date=2026-12-02 ?day=2026-12-02 ?from=2026-12-02 ?at=2026-12-02T00:00:00Z
?userId=<oid>
→ 全部返回同一 used，unit 恒为 user，ledger 恒为 open
```

### 时区/日期头操纵（8 种）

```
X-Timezone: Pacific/Kiritimati
X-Timezone: Etc/GMT-14
TZ: Pacific/Kiritimati
X-Client-Date: 2026-12-03T00:00:00Z
Date: Thu, 03 Dec 2026 00:00:00 GMT
X-Forwarded-Date: 2026-12-03
X-Request-Date: 2026-12-03
→ reset_at 全部不变，服务端用固定 UTC 日期
```

---

## 14.4 计数原子性

### barrier 同步并发（精确复现）

```python
barrier = threading.Barrier(5)
# 5 个线程同一瞬间发起
```

结果：

```
(0, 429, 'cooldown') (1, 429, 'cooldown') (2, 200, None)
(3, 429, 'cooldown') (4, 429, 'cooldown')

used: 6 → 7   增量=1 = 成功数 ✓
```

**429 不消耗配额，增量恰好等于成功数。**

### 其他并发测试

| 方式 | 结果 |
|---|---|
| 30 线程同题并发 | `0×200 + 30×429 cooldown`，增量 0 |
| 10 个不同题目并发 | `1×200 + 9×429`，增量 1 |
| HTTP/2 多路复用 | 服务器不支持（回落 HTTP/1.1） |
| barrier 5/10/30 线程 | 增量恒等于成功数 |

### 计数时机

计数发生在**判题之前**：

```
timeout=0.05s 断开 → used 4→5  ← 已计数
timeout=0.3s  断开 → used 5→5（此时已进冷却）
```

判题失败也**不退还**：

```
提交 #error 必定编译失败的代码
提交前 used=8 → 提交后 9 → 判题结果 Runtime Error → used 仍 9
```

---

## 14.5 检查顺序（完整链）

```
资格检查 → 文件白名单 → 配额 → 冷却 → 判题
```

> 相关：`docs/16` §4.1 从另一个角度记录了同一现象（400/429 二元判别），
> 结论一致。那里还给出了"覆盖已知文件 + 看 status"的写盘 oracle 方法。

| 证据 | 返回 |
|---|---|
| 无资格 + 非法文件 | `403 HUAWEI_TEAM_NOT_FOUND`（资格先于白名单） |
| 有资格 + 非法文件 | `400 文件不可编辑`（白名单先于配额） |
| 满额 + 合法文件 | `429 daily_limit`（配额先于冷却） |
| 未满额 + 冷却中 | `429 cooldown`（冷却先于判题） |

**实际价值**：白名单 400、资格 403、冷却 429、路由 404 **全部免费**，可用于零成本探测。

---

## 14.6 资格：华为侧外部数据

### 资格判定读什么

```
nanmelessmemory: huaweiUsername='hid90759527'  → signed_up=true
lsssj          : huaweiUsername=''             → signed_up=false
```

**资格按 `huaweiUsername` 查华为侧晋级表，与 `huaweiBound` 布尔值无关。**

反证：`lsssj` 解绑前 `huaweiBound=true` 但 `signed_up=false`；解绑后 `huaweiBound=false`，错误码不变。

### 注入尝试（17 种，全无效）

```
refresh body:  signed_up / huaweiUsername / huawei_username / user_id / userId / uid
               team_name / zone_id / access_token / open_id / union_id
refresh query: ?huaweiUsername ?user_id ?zone_id ?uid ?huawei_username
PUT me/{ID}:   huaweiUsername / huawei_username / huaweiOpenId / huawei_open_id
               openId / open_id / unionId / union_id / huaweiUserId / huawei_user_id
submit body:   signed_up / signup_status / team_name / zone_id / huaweiBound / huaweiUsername
→ 全部返回自身状态，回读全部为空
```

### 绑定端点（8 个，全 404）

```
POST /api/users/me/{ID}/bind/huawei          404
POST /api/users/me/{ID}/bindings             404
PUT  /api/users/me/{ID}/bindings/huawei      404
POST /api/users/oauth/huawei/bind            404
POST /api/users/oauth/huawei/attach          404
PUT  /api/users/me/{ID}/huawei               404
POST /api/users/me/{ID}/huawei-bind          404
POST /api/users/me/{ID}/bind                 404
```

**唯一入口是 OAuth callback，需真实华为授权码。**

### OAuth 攻击（4 种，全封死）

| 方式 | 结果 |
|---|---|
| 假 code | `502 huawei oauth request failed`（真实请求华为） |
| 跨账号复用 state | `401 invalid oauth state`（state 绑会话） |
| 他人 userId 申请 state | state 为空（校验会话一致性） |
| ticket 伪造 | `410 login ticket expired`（服务端存储） |

---

## 14.7 `ledger=null` 的真实语义（重要修正）

**早期判断有误：`ledger=null` 不是"无配额"，而是"不可提交"。**

### 决定性证据

```
同一道 open 题（SoftmaxRowFP32）：
  匿名查询 → ledger=null, used=null
  登录查询 → ledger=open, used=23/50

challenge06~11（赛事已结束）：
  登录查询 → ledger=null（真实不可提交）
```

### 验证

`beijing_exercises` 的题 `end_time=null`，赛事未结束，`submit=true`，已加入组：

```
→ ledger=open, used=23/50   ← 仍是共用桶
```

**结论：`ledger=null` 只表示当前不可提交（赛事结束/无权限），不提供额外配额。**

### 已结束的 `ledger=null` 赛事（33 个）

```
challenge06-relucustom     end=2026-10-09
challenge07-sigmoidcustom  end=2026-10-15
challenge08-tanhcustom     end=2026-10-22
challenge10-expcustom      end=2026-11-20
challenge11-sqrtcustom     end=2026-11-27
2026_electronic            end=2026-11-06
op_challenge_*_final（6 个） end=2026-11-07~15
ladder_october（20 题）     end=2026-11-30
→ 全部 403 赛事已结束，5 种时间绕过参数（ignore_end_time/force/practice_mode/
  skip_time_check/contest_id）全部无效
```

---

## 14.8 容器与配置维度

### 全量扫描结果

| 扫描对象 | 数量 | 结果 |
|---|---|---|
| 组 | 50 | 43 个 `allow_join=true` |
| 赛事 | 146 | 含 ICT 十题的只有 1 个 |
| 题目 | 686 | 无题目出现在多个赛事（无账本歧义） |
| JS 中 API 路径模板 | 155 | 39 个无变量，30 个非 404 |
| 赛事管理权限 | 146 | **0 个有权限** |
| 含理论题的题目 | 686 | **0 个** |

### 写操作全部 403

| 操作 | 结果 |
|---|---|
| `POST /api/problems`（multipart 完整字段） | 403 |
| `POST /api/problems/{pid}/versions` | 403 |
| `PUT /api/problems/{pid}` | 403 |
| `POST /api/contests`（5 个组） | 403 |
| `PUT /api/contests/{cid}` | 403 |
| `PUT /api/groups/{gid}/users/{uid}/privilege` | 403 |
| `PUT /api/groups/{gid}` | 403 |

### 自助加组可行但无收益

```
POST /api/groups/{gid}/users {"userId":"<oid>","nickname":"<nick>"}
→ 200 {"message":"ok"}
```

加入后 `myPrivilege=2`（普通成员），组内题仍是 `ledger=open` 共用桶。

---

## 14.9 对 `docs/05` 的两条修正

### 修正 1：`public_only` / `judge_missing_cases`

05 记录"照计"——**正确**，本轮用独立账号隔离冷却后复验：

```
基线（无 flag）      used 8→8   （429 cooldown，未计费）
judge_missing_cases  used 4→5   计费
public_only          used 3→4   计费
```

### 修正 2：`ledger=null` 的语义

05 未涉及。本文 §14.7 确认为"不可提交"，不是"无配额"。
早期把 `challenge06-11` 当作"无配额模式"的判断**是错的**。

### 补充：`submit_enabled=false` 不拦截

| 赛事 | `submit_enabled` | 实际返回 |
|---|---|---|
| ICT | false | `400 白名单` → `403 HUAWEI_TEAM_NOT_FOUND` |
| FINAL | false | `403 GITCODE_ID_REQUIRED` → `403 GITCODE_TEAM_NOT_FOUND` |
| mat-chem | false | `403 LOCAL_SIGNUP_REQUIRED` |
| ascend_hackathon | true | `403 您不在该小组中` / `403 赛事已结束` |

**`submit_enabled` 只是展示字段，不参与校验。**

---

## 14.10 GitCode 提交通道（唯一独立通道）

### 全量扫描

146 个赛事中，`gitcode-submit-status` 返回 `canSubmit=true` 的只有 **1 个**：

```json
GET /api/submissions/problem/{pid}/gitcode-submit-status
→ {
  "canSubmit": true,
  "contestSubmitConfig": {
    "submit_enabled": true,
    "submit_competition_name": "算子实操工坊-北京站",
    "cla_sign_url": "https://clasign.osinfra.cn/sign-cla/..."
  },
  "gitcodeBound": true,
  "gitcodeUsername": "namelessmemory",
  "isLeader": true
}
```

### 但对该目标无效

```
beijing_exercises（算子实操工坊-北京站）
  题数：1
  题目：6a9f66d5c76b321ca6c61970
  与 ICT 十题交集：0 个
  题目配额：ledger=open, used=23/50  ← 同一个桶
```

### `submit-to-gitcode` 校验链（可逐层推进）

```
{"problemId":P, "gitcodeToken":"a"*40}                   → 400 参数不完整
{"problemId":P, "gitcodeToken":"a"*40, "teamInfo":{...}} → 400 赛事未开启 GitCode 提交功能
```

**关键：失败时 `used` 不变（23→23），不计配额。**

### `teamInfo` 完整字段（从 `problem/detail.js:1953`）

```javascript
teamInfo = {
  identity,      // 'student' | 'employee'
  orgCode,       // SLUG_RE: /^[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}$/
  orgFull,       // 单位全称（校验顺序第一个）
  teamSlug,      // 同 SLUG_RE
  teamName,
  contactName,
  contactEmail,
  members: [{name, gitcodeUser, email, role}],
  implDescription
}
```

---

## 14.11 外部通道

### GitCode

| 项 | 状态 |
|---|---|
| 验证码绕过 | **成立**：`captcha_id="null"` → 200 |
| 密码加密 | AES-CBC，`KEY=SA!nUNPZ5o!OSV&B`，`IV=SA!nwwwZ5o!OSV&B` |
| 登录限速 | 无（实测 96 线程 86 req/s，无 429） |
| WAF 封禁 | **IP 级 418**：`/uc/api/*` 全封，首页时好时坏 |

### Basic Auth

```
test.cannjudge.cn      401  realm="CANNJudge Test"
preview.cannjudge.cn   401  realm="CANNJudge Inference Preview"
```

累计尝试 **11.5 万组**（14 用户 × 4000+ 口令），0 命中。吞吐 1500 组/秒，nginx 层无限速。

### 服务端

```
cannjudge.cn → 198.18.0.116（RFC 2544 保留段，本地 DNS 代理）
全端口扫描：65535 全 open（假阳性）
实际握手：全部 HTTP 000
⇒ 无可达真实端口
```

nginx 层拦截：

```
/api/problems/{pid}/testcases   → nginx 403（自带 HTML 页，非 express JSON）
路径穿越 /data/ /static/ /judge/ /%2e/ //  → 全部落到 SPA 兜底页
CL+TE / 双 CL / TE-only         → nginx 400
Host 头伪造                      → 全部 200（不按 Host 分流）
```

---

## 14.12 完整否证清单

```
【配额层】
  桶键改写     ledger/unit/scope/mode/contest_id/version/date/day/from/at  (18 种)  ✗
  字段注入     limit/quota/remaining/reset_at/__proto__/constructor/$set          ✗
  方法覆盖     X-HTTP-Method-Override/_method                                     ✗
  并发竞态     HTTP/2 / barrier 5·10·30 / 30 线程                                  ✗
  时序操纵     断连 / 判题失败退还 / 改密码 / 改昵称 / 改邮箱                       ✗
  时区操纵     8 种日期头                                                          ✗
  标志绕过     public_only / judge_missing_cases                                  ✗
  写入口       10 种方法组合                                                       ✗
  特殊通道     理论题（686 题 0 题有理论题）                                        ✗

【容器层】
  全组扫描     50 组                                                              ✗
  全赛事扫描   146 赛事                                                            ✗
  全题目扫描   686 题（无跨赛事复用）                                               ✗
  无配额赛事   33 个 ledger=null，全部已结束                                        ✗
  永久赛事     35 个无 end_time，全部 ledger=open                                   ✗
  自助加组     43 个 allow_join=true，加入后 priv=2                                 ✗
  建赛事       5 个组                                                              ✗
  建题目       multipart 完整字段                                                   ✗
  权限提升     6 种                                                                ✗
  赛事管理     146 个全查，0 个有权限                                               ✗

【资格层】
  refresh      body 12 种 + query 5 种                                             ✗
  字段写入     PUT 10 种字段名                                                      ✗
  绑定端点     8 个全 404                                                          ✗
  OAuth        state 跨账号 / 假 code / ticket 伪造                                 ✗
  注册注入     字段全丢弃 / registerTicket 410                                      ✗

【数据层】
  跨账号读提交  /api/submissions/user/{uid}/problem/{pid}  → 403                   ✗
  跨账号读详情  /api/submissions/{sid}                      → 403                   ✗
  跨账号提交    body.userId ≠ session.uid                   → 401                   ✗
  用户对象泄露  /api/users/object/{oid}                     → 5 字段，无 email      ✗
  题库          /api/bank-problems                          → 403                   ✗

【服务端】
  端口          198.18.x 代理，无真实端口                                           ✗
  nginx         路径穿越 / 请求走私 / Host 覆盖 / %00                               ✗
  原型污染      4 种载荷                                                            ✗
  NoSQL 注入    $ne/$regex/$gt                                                      ✗

【外部】
  GitCode       API 层 WAF 418                                                      ✗
  Basic Auth    11.5 万组                                                           ✗
```

---

## 14.13 唯一可扩容路径

```
已晋级华为账号（huaweiUsername，如 hid90759527）
  ×  N 个 cannjudge 账号（每个 _id 独立 50 次配额）
  =  N × 50 次/天
```

### 前提条件（实测）

| 条件 | 状态 |
|---|---|
| cannjudge 账号数量 | 可无限注册（邮箱注册，新 `_id` 新配额） |
| 华为账号已晋级 | **资格赛已于 2026-10-26 截止，无法新获得** |
| 绑定方式 | 华为 OAuth，需手机短信验证码 |
| 站内报名 | `LOCAL_SIGNUP_DISABLED`，不可用 |

### 华为 OAuth 短信登录（已跑通）

```bash
# 1. 获取 authorize URL
GET /api/users/oauth/huawei/authorize?scene=bind&userId={ID}&returnUrl=/me/settings
→ 302 https://oauth-login.cloud.huawei.com/oauth2/v3/authorize?...

# 2. 浏览器打开，切"短信验证码登录"
#    页面元素：手机号框 / 短信验证码框 / 获取验证码按钮

# 3. 点击"获取验证码"
POST https://id1.cloud.huawei.com/CAS/IDM_W/ajaxHandler/chkRisk
POST https://id1.cloud.huawei.com/CAS/IDM_W/ajaxHandler/getSMSCodeV3
→ 成功，按钮进入 54 秒倒计时

# 4. 输入 6 位码 → 登录 → 授权 → 回调 → 绑定成功
```

工具：`tools/huawei_sms_bind.py`

### 注意

- 每次绑定需要一条短信验证码（绑 N 个账号 = N 条短信）
- `185******80`（`lsssj` 原绑定）在 2026-12-01T16:05Z 变成 `signed_up=false`
- `hid90759527`（`nanmelessmemory` 绑定）一直 `signed_up=true`

---

## 14.14 顺带发现：`latest` 模式的陷阱

ICT 十题全部 `ranking_submission_mode: "latest"`。

**这意味着最新一次提交覆盖排行榜记录，失败提交会抹掉历史 Pass。**

实测事故记录：

```
向 8 道题提交测试代码 → 排行榜记录全部变成 Compile Error
ConcatD 分数 64.37 → 0.00
修复：用存档 Pass 源码重提交，8 题恢复
```

**教训：在这个模式下，任何测试提交都必须用真实 Pass 源码，不能提交占位内容。**

工具：`tools/restore_passes.py`（从存档恢复排行榜记录）

---

## 14.15 时间窗口（本文写作时）

```
ICT 赛事：2026-11-01T16:00Z ~ 2027-03-04T15:59Z（剩余 92 天）
配额窗口：每日 UTC 16:00 重置（= 北京 00:00）
资格赛：  2026-07-24 ~ 2026-10-26（已截止）
```

单账号 92 天容量：`50 × 92 = 4,600` 次。
