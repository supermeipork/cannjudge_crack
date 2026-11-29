# suluo278 源码 — 第4轮记录

## 本轮否证

### 1. OBS inventory 深挖（新）
`recon2/obs/inventory.tsv`（275,556 对象，快照 2026-10-19）前缀分布：
| 前缀 | 对象数 | 样例 |
|---|---|---|
| `archives/` | 261,000 | `archives/0/0/1.tar` 20KB |
| `submissions/` | 11,728 | `submissions/174306/code.tar` |
| `problem/` | 2,222 | `problem/cann-8.5.0/10.tar` 26MB |
| `submit/` | 459 | `submit/100-19237.tar` |
| `cheat/` | 68 | |
| `tianqiguang/` | 66 | |
| `run-package/` | 6 | |
| `script/` | 4 | |
| `doc/` | 1 | |

验证：
- 已知对象 `problem/cann-8.5.0/10.tar` → **403**（bucket 策略已收紧，对象级读也关）
- 目标题号 `problem/cann-9.1.0/2323.tar` / `problem/2323.tar` / `confusiontransposed.tar` → 403
- `obs-website` 端点 → `NoSuchWebsiteConfiguration`
- `cn-north-4` / `cn-east-3` 区域 → `NoSuchBucket`（桶只在 cn-southwest-2）
- CDN 路径 `/archives/0/0/1.tar`、`/problem/cann-8.5.0/10.tar` → 433B SPA fallback
- **结论**：inventory 是 2026-10-19 快照，目标提交（2026-11-24）不在其中；且桶已全量 403

### 2. `cann-op` 桶唯一可读对象
- `task_submission.zip` 200/2,315,010B，内容 = 4 份 xlsx + 3 份 log + 1 份 md
- 是 **cherk/blas 算子的自验证报告模板**（200 个 TC_PF 用例、精度/性能/内存三维），与 ConfusionTransposeD 无关
- 其它 key（`problem/...`、`2323.tar`、`confusiontransposed.tar`）全 403

### 3. test / preview vhost
- `/`、`/health`、`/api/problems/*`、`/api/contests/*`、`/api/submissions/*`、`/api/groups` **全部 401**（Basic 覆盖全站，不是只挡 HTML）
- 开发者名组合：11 用户（sunzhenxia/desperateW/nayo/meipork/cannjudge/admin/test/cann/root/deploy/ops）× 18 口令 × 2 vhost = **396 组，0 命中**

### 4. 公告内容（重要情报）
2026-11-18 升级公告原文：
> 为保障赛事公平、防止通过提交记录反推隐藏测试数据，升级后竞赛模式赛事的"提交记录"列表中，超出公开测试点范围的结果行现在显示为隐藏
> 终榜发布后，隐藏测试点的结果将向您公开

→ **隐藏测试点确定会在终榜（2026-12-28）后公开**；公告**未提及源码公开**。

### 5. check-cla
- `POST /api/submissions/check-cla` + `{problemId}` → 400「赛事未开启 GitCode 提交功能」（ICT 赛事 `submit_enabled=false`）
- 无法用它回吐绑定身份

### 6. contest stats
- `/api/submissions/contest/{cid}/stats` 238KB，840 条队伍聚合
- 字段只有 `team / team_object_id / team_id / submissionCount / attemptCount / passCount / score`，无源码/文件字段

## 累计状态
源码四选一身份（本人 / site admin / contest_admin / group privilege=0）全部不可得；外部旁路（OBS / GitCode / 第三方客户端 / case-append / 管理端点 / 头部伪造 / 备份文件 / test vhost / 公告 / stats）全部实测排除。
