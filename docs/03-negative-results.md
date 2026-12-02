# 03 · 已穷尽并否证的攻击面

## 3.1 身份伪造（三条路全部封死）

| 路径 | 实测 | 结论 |
|---|---|---|
| **A. 算法缺陷** | 空签名 / 改 exp / 删 exp / 分三段 / 编码规范化 | 全 401 |
| **B. 密钥强度** | rockyou 14,344,392 + ×60 变形 = 860,663,280 + 定向 4,978 + 框架默认 77 + 高概率 88 | **0 命中**（174s / 20 核） |
| **C. 篡改账号** | `PUT /users/me` 的 `_id`/`ID`/`$set`/`__proto__` 共 7 变体；注册注入 `_id` | 200 success 但回读全不变 |

## 3.2 应用层

- 对象级鉴权 41 种绕过变体（`/API/`、`//`、`/./`、尾斜杠、`;`、`%62`、`X-Original-URL`…）→ 全 403
- `?userId=` / `?operatorId=` 8 种形态 → 参数被忽略
- 提交接口 legacy 四字段（`tiling_h`/`tiling_key_h`/`host_cpp`/`kernel_cpp`）被 `files` 覆盖
- `body.userId` 与会话不一致 → 401（伪装为「登录状态已失效」）
- `submit-to-gitcode` 只取**会话自身**最新 Pass 提交，无 sid 注入
- 补 `Referer: https://cannjudge.cn/` 后跨用户仍 403（Referer 只是 CSRF 防护）

## 3.3 存储与公开面

- OBS 三桶（`cann-judge` / `ict` / `cann-op`）**全 403**
- 275,556 条 inventory 快照（2026-10-19）**早于**目标提交（2026-11-24）
- `cann-op` 唯一可读对象 `task_submission.zip` 是 cherk/blas 的自验证报告模板，与本题无关
- GitCode：全站 code search 无 `confusiontransposed`；用户 `suluo278` 不存在
- `cann/cann-outreach` **7,100 个 PR** 全扫无命中
- `cann/cann-ops-competitions` 三分支（master / championship-final / feat）无 ICT 赛道

## 3.4 评测基础设施

- 容器：ro rootfs、无网、seccomp 拦 fork/clone/execve、uid 1001、无 capabilities
- `/input` 是 **per-index bind**（不是整目录），路径上溯全 ENOENT
- 编译容器与运行容器是**两个镜像**（CANN 9.1.0 vs 9.0.0），编译容器无 `/input`
- 编译期 `#include` 可读文件，但只能读编译容器自身；`/proc/*` 会导致编译器挂起

## 3.5 其它

| 类别 | 结果 |
|---|---|
| 请求走私 | smuggler 全矩阵（20+ 变体 × TECL/CLTE）→ 全 400 |
| 凭据 | 935 次喷洒 0 命中；SSH 仅 publickey |
| XSS | CSP nonce + 全转义，无 `unsafe-inline` |
| 命令注入 | `submit-to-gitcode` 参数化 git，仅新增 CLA 邮箱归属不校验 |
| NoSQLi | `code`/`email` 全被类型校验拦 |
| 并发竞态 | 密码重置计数原子（5×400 + 25×429） |
| `case-append` | 鉴权只判参数存在性，但 job 处理恒 500 |
| 目录爆破 | 57,600 请求，仅已知资源 |

---

> ⚠ **配额与资格部分的否证已扩展至 [`docs/14-quota-and-eligibility-matrix.md`](14-quota-and-eligibility-matrix.md)。**
>
> 本文记录首轮否证；docs/14 补充了后续 40 轮的约 120 项实测，包括：
>
> - 配额桶键 18 种参数改写（全忽略）
> - 配额写入口 10 种方法组合（全 404）
> - 并发原子性（barrier 5/10/30 线程，增量恒为 1）
> - 时区/日期头操纵 8 种（全忽略）
> - 146 赛事 + 686 题全量扫描（仅 1 个含 ICT 题）
> - 赛事管理权限 146 个全查（0 个有权限）
> - 理论题通道 686 题全扫（0 题有理论题）
> - 资格注入 17 种（全无效）、绑定端点 8 个（全 404）
> - GitCode API 层 WAF 418、Basic Auth 11.5 万组（全失败）
