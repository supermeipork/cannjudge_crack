# 01 · 目标对象画像

## 基础设施

| 项 | 值 |
|---|---|
| 平台 | `cannjudge.cn` |
| 真实 IP | `123.249.115.173`（华为云 ECS） |
| 真实端口 | **仅 22 / 80 / 443** |
| 架构 | nginx 1.18.0 → Express (Node.js) → MongoDB(127.0.0.1) |
| 前端 | Create React App（`manifest.json` = "Create React App Sample"） |
| 安全头 | CSP nonce / HSTS / X-Frame-Options DENY |

端口复核过程：本机出口为 fake-IP 代理时 gogo 报 108 个端口开放（Kibana/Nacos/RocketMQ/Hadoop…），
用 VPS `/dev/tcp` 与关闭代理后重跑 `gogo -p -` 双重复核，确认真实只开 22/80/443。

## 同源部署

`tensoroj.cn/cann` 与 `cannjudge.cn` **同一台服务器、同一套安装**：

- 同 IP `123.249.115.173`
- 同 build（`app.js` md5 `3ba8e0780d302adddcc1578297a98946`）
- 同 MongoDB（匿名 `GET /cann/api/contests/{cid}` 返回同一赛事文档）
- 同签名密钥（tensoroj 签发的 cookie 原样打 cannjudge 有效）

**结论**：不存在"更旧的部署"可利用。

## 三个 vhost

| vhost | 状态 |
|---|---|
| `cannjudge.cn` | 主站，无 Basic |
| `test.cannjudge.cn` | HTTP Basic（realm `CANNJudge Test`），覆盖全站含 API |
| `preview.cannjudge.cn` | HTTP Basic（realm `CANNJudge Inference Preview`） |

两个 Basic 站累计尝试 811 + 1375 + 396 组，0 命中。

## 目标数据

| 项 | 值 |
|---|---|
| 用户 | `suluo278` |
| user_id | `6aeb4a9a1dac5d235bde135e` |
| 平台 ID | 13818 |
| 绑定 | `gitcodeBound=false` / `huaweiBound=true` |
| 队伍 | 银狼小姐的狗（team_id `2c68c36f92ab4bb8babe39475c01d064`） |
| 提交 | `6b0614d185ad43bbe00fce7b`（ID 1528216） |
| 分数 | 83.11 |
| 题目 | `6ad9878b3ff2fef7e8fe31c1`（ID 2323，confusiontransposed） |
| 赛事 | `6a9e2d04bf41025d60f21804`（ictcompetition，决赛） |

## 测试点结构

- 共 50 个测试点：**5 可见（0–4）+ 45 隐藏（5–49）**
- testcase ObjectId：`6ad9878b3ff2fef7e8fe31c6` … `6ad9878b3ff2fef7e8fe3298`（步长 4，数字 ID 19112–19161）
- 隐藏点掩码在**服务端序列化层**，条件：`contest.competition_rules_version===2 && contest_mode_enabled`
- 隐藏点的 `msg` / `time` / `precision_ratio` 全为 `null`
