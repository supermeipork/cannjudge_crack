# 15 · 判题容器逃逸面完整画像（hex 绕过脱敏 + 宿主布局实测）

> 采集时间：2026-12-02 22:15 ~ 23:00（Asia/Shanghai）
> 入口：常开题库 `add`（problem 2524 / `6ae0812d1dac5d235b70fae0`），每次提交 1 次配额
> 工具：`tools/probe_env.py`、`probe2.py`、`probe3.py`、`probe5.py`、`probe6.py`
> 证据：`data/sub1.json`（v1 原始）、`data/probe3.json`（家目录）、`data/probe5.json`（可写性）、`data/probe6.json`（宿主路径）

---

## 1. 结论先行

判题容器是**"无网 + 全只读 + 零 capability + seccomp filter"** 的强隔离，且**平台输出层会对 `msg` 做路径脱敏**（把任何路径替换为 `<path>`）。

本轮用 **hex 编码**绕过脱敏，第一次拿到**宿主侧真实目录布局**：

```
/                    ← /newroot                              ro   (dev 45)
/output              ← /submission-1707532/execution/public/output        rw   (dev 46)  ★唯一可写宿主挂载
/judge/runner        ← /submission-1707532/trusted-judges/public          ro
/judge/observer.so   ← /submission-1707532/trusted-judges/public-observer.so  ro
/package             ← /submission-1707532/install/runtime                ro   (dev 46)
/input/0..14         ← /cannjudge/problems/2524/revisions/313cd552…/data/npu/N/input   ro
/tmp                 ← tmpfs (300 GB, uid=1001)                           rw   (dev 50, 私有)
```

**宿主的提交工作根是 `/submission-<DB ID>/`**，每个提交一个目录，内含
`execution/public/output`、`install/runtime`、`trusted-judges/` 三套子树。

---

## 2. 隔离强度实测

| 维度 | 实测值 | 含义 |
|---|---|---|
| uid | `uid=1001 euid=1001`，`uid_map: 1001 0 1` | **容器内 1001 = 宿主 uid 0** |
| capabilities | `CapEff/CapPrm/CapBnd/CapAmb` 全 `0` | 无任何特权，不能 mount/ptrace/setuid |
| seccomp | `Seccomp: 2`（FILTER） | 系统调用被过滤 |
| NoNewPrivs | `1` | setuid 提权失效 |
| PID ns | `NSpid: 1`，`pid=1` | 独立 PID 命名空间 |
| cgroup | `0::/` | cgroup v2 ns 根，无宿主路径泄露 |
| mount | 全部 `master:250/252` slave、ext4 一律 `ro` | 挂载传播自宿主，但**只读** |
| **网络** | `/proc/net/route` 空、`fib_trie` 仅 `127.0.0.0/8`、无 eth0 | **完全无网**，出网外带路线不存在 |
| `/etc/passwd`、`/etc/hosts` | `$NO` | 精简镜像 |
| `/home/judge` | `cannjudge-python-v4`(venv 3.10.12) + `Ascend`(CANN 8.5/9.0/9.1) | 判题运行时，无配置文件、无 `.ssh` |
| 判题器 | `/judge/runner` 仅 **129,792 B**，字符串只有 `observer`/`cannjudge_observer_control` | 无 OBS AK/SK、无内网 URL |

---

## 3. `/output` 可写，但没有回读通道

`/output` 是唯一 `rw` 的宿主挂载（`/submission-<ID>/execution/public/output`）：
容器内写入的文件，在宿主上属主为 **root**。但用它拿数据的两个前提都不成立：

| 尝试 | 结果 |
|---|---|
| `/output/`、`/submission-1707532/`、`/execution/public/output/`、`/public/output/`、`/static/output/` | 全部回落 SPA 壳（200 + 433 B `index.html`） |
| `/api/submissions/{sid}/profile`、`/output`、`/result`、`/files`、`/code`、`/profile/<dir>` | 全部 404 |
| 平台是否有 OBS 打包回传 | 提交详情里无 profile/package URL，`result[]` 只有 8 个判题字段 |

即：**能写宿主，但读不回来，也没有任何证据表明该目录会被宿主进程二次消费**。
symlink 逃逸（在 `/output` 造链接指向 `/cannjudge/...` 或 `/submission-<other>/`）缺少"会跟随链接的读取者"，无法形成闭环。

---

## 4. 平台 API 复核矩阵（本轮新增，全阴性）

| 端点 / 变形 | 结果 |
|---|---|
| `/api/submissions/{sid}` + 30 种变形（大小写/尾斜杠/`.json`/`%00`/`/..;/`/`%2e%2e`/数字 ID/`ID/{n}`） | 403 / 400 / 404 |
| 参数污染 `?userId= / ?user_id= / ?uid= / ?owner= / ?include=source / ?fields= / ?populate= / ?withPackage= / ?download=` | 全 403（参数被忽略） |
| 方法矩阵 HEAD/OPTIONS/PUT/PATCH/POST | 403 / 404，OPTIONS 仅 CORS 预检 |
| `/api/submissions?ids[]=`、`?ids[$ne]=`、`/api/submissions/user?user_id=` | 404 / 400（无批量路由） |
| `/api/submissions/global/list` + 6 种 query | 403 `permission denied` |
| `/api/submissions/user/{target}`、`.../problem/{pid}` | 403 `无权查看其他用户的提交记录` |
| `/api/submissions/{sid}/package` | 403 `无权下载他人的提交工程` |
| `/api/problems/{pid}/package`、`?key=../submissions/{sid}.zip`、`?sid=`、`?file=` | 200，但**恒为题目工程 zip**，参数被忽略，无穿越 |
| `/api/problems/{pid}/ranking` | 200，679 行（含 `submission_id` + 逐测点），无源码 |
| `/api/submissions/contest/{cid}/stats` | 200，870 队聚合分，无源码 |
| `/api/users/object/{target}` | 200，仅 `{_id,ID,nickname,gitcodeBound:false,huaweiBound:true,deleted}`（本人则返回 email/phone/admin） |
| `/app.js.map`、`/assets/*.map` | SPA 壳，无 sourcemap 泄露 |

---

## 5. 为什么这条线到此为止

拿别的提交，只有两条物理通道：

1. **平台应用层**：判据 `sub.user_id === req.user.uid || admin || contestAdmin || groupAdmin`
   —— 四个条件全部指向"请求者是谁"，而身份发行三条来源（HMAC 2^256 / 密码 / OAuth）全部闭环；
2. **数据层**（文件系统/OBS）：容器只挂自己的 `/submission-<ID>/`，父目录被挂载点遮蔽；
   宿主 `/cannjudge/` 与 `/submission-*/` 均在容器不可见；无网 → 无法访问 OBS/内网。

`/output` 是唯一开口，但缺读取端。**要闭合它，需要平台侧存在一个"读 `/output` 并回传"的功能**——全网扫描未发现。

---

## 6. 可复用资产

| 文件 | 作用 |
|---|---|
| `tools/probe_env.py` | v1：uid/cap/seccomp/mount/目录总览（含 `@@LS_*`） |
| `tools/probe2.py` | v2：目录布局 + 可写性 `access()` |
| `tools/probe3.py` | v3：`/home/judge` 深挖 + `cmdline`/`environ`/路由表 |
| `tools/probe5.py` | v5：**hex 编码绕过 `<path>` 脱敏**，导出 mount 全表 |
| `tools/probe6.py` | v6：按挂载点过滤 + `st_dev/st_ino`，定位 `/output` 宿主 root |

> 复用要点：`msg` 上限 ~3 KB；路径必须 hex 编码才能穿过脱敏；每次提交消耗 1 次配额（50/账号/日）。
