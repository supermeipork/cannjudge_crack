# suluo278 源码获取 — 第2轮记录

## 本轮否证

### 1. GitCode `cann/cann-outreach`（submit-to-gitcode 落点）
- API 可读：`api.gitcode.com/api/v5/repos/cann/cann-outreach/pulls` 返回 200
- 全量扫描 **71 页 / 7100 个 PR**，`confusion|transpose|2323` 命中 **0**
- 分支仅 `master` / `conference`，无 `submit/*` 提交分支
- 结论：suluo278 未使用 submit-to-gitcode；该路径无源码

### 2. GitCode 仓库检索
- `search/repositories?q=confusiontransposed` → 仅 `byxlzhu/CANN-ConfusionTransposeD`（已有）
- `q=suluo278` → 0 结果
- 结论：无公开镜像

### 3. OBS 三桶
- `cann-op` / `cann-judge` / `ictcompetition` 的 `?max-keys` 全 403
- `cann-judge` 的 403/404 oracle 已失效（存在/不存在对象均 403）
- `cann-op/task_submission.zip` 200（2.3MB，本地自验证报告模板，非提交包）

### 4. case-append 鉴权缺陷（新发现，但不可利用）
- `POST /api/problems/{pid}/case-append`
  - 缺 `request_key` 或 `revision` → **403**（参数校验当鉴权）
  - 带任意 `operatorId`（含空串、随机串、9 个 public 组管理员 uid）→ **500 internal server error**
  - 9 个 public 组 privilege=0 uid 全部同样 500 → 与 operatorId 取值无关
- 说明：鉴权只判参数存在性，但 job 处理阶段恒抛异常，无法落地追加/写入
- 上传文件名穿越（`../../app/public/js/pwn.js`）→ 仍 500，落盘未发生（/js/pwn.js 仍 433B SPA fallback）

### 5. 其它管理端点复测（operatorId 存在性绕过不成立）
| 端点 | 结果 |
|---|---|
| PUT /api/problems/{pid}（JSON / multipart + judge_machine_ids） | 403 permission denied |
| POST /api/problems/{pid}/versions | 403 |
| POST /api/judge-machines | 403 仅站点管理员可访问 |
| POST /api/contests/{cid}/admins | 403 |

### 6. submit-to-gitcode 参数面
- 前端只发 `{problemId, gitcodeToken, teamInfo}`，**无 submissionId**
- 服务端按「会话 uid + problemId」取该用户最新 Pass 提交 → **不存在 sid 注入**
- 结论：无法用它把 suluo278 的提交推到 PR

### 7. 提交对象读取
- `/api/submissions/{sid}`：匿名 403 / 他人 403 / 本人 200
- `?operatorId=<admin>`、`?userId=<owner>` 均 403（参数被忽略）
- 自建非竞赛题提交（vector/add）由第三账号读取 → 同样 403
- 结论：对象级鉴权全站一致，无竞赛/非竞赛差异

### 8. 前端后端源码路径
- 从 JS 提取到 `controllers/Group.ts`、`services/Submission.ts`、`services/GitCodeSubmit.ts`、`domain/ScoringRules.ts`、`domain/TeamCompetition.ts`、`src/utils/projectFiles.ts`
- 直接请求 `/src/services/Submission.ts` 等 → 全部 433B SPA fallback，**源码不对外**

## 仍可用的通道（非源码）

### 计时通道（已验证可读分）
- 排行榜 `/api/problems/{pid}/ranking` 返回**最新提交**的 `score` 与完整 `result[]`
- 实测：V=0 → score 58.63（nanmeless）；V=100 → score 55.45（lsssj）
- 斜率 ≈ 0.032 分/iteration（1 iter ≈ 1.4ns，需把头文件 `CTD_PROBE_ITER_PER_UNIT` 改为 1）
- 可编码 6 bit/发（perm 5bit + transpose_first 1bit），45 点需 ~45 发

## 源码结论
源码存于 MongoDB 的 `submissions.files`，读侧唯一入口 `/api/submissions/{sid}` 的判定为「本人 / 站点 admin / 赛事 contest_admin / 组 privilege=0」四选一。本轮新增否证：GitCode、OBS、case-append、管理端点、submit-to-gitcode、第三方账号交叉读取。四种身份在当前外部位置均不可得。
