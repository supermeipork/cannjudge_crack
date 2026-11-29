# 02 · 鉴权模型：为什么难

## 核心事实

MongoDB 单库单用户连接，**不做行级权限**。因此"某个文档的某字段能不能读"完全由 Express 里一行判断决定。

```js
if (sub.user_id !== req.user.uid && !req.user.admin && !isContestAdmin(...) && !isGroupAdmin(...))
  return 403
```

**关键**：四个条件全部指向「请求者是谁」，**没有任何一个是「请求里带了什么」**。

所以问题不是"访问控制"，而是**身份发行**。

## 身份的唯一来源

```
cookie = base64url({"uid","exp"}) + "." + base64url(HMAC-SHA256(payload))
```

服务端认身份只有三类来源，全部是服务端生成、服务端验证的闭环：

| 来源 | 载体 | 可达性 |
|---|---|---|
| cookie | 服务端密钥（32 字节） | 2^256 |
| 密码 | 用户大脑 | 不可达 |
| OAuth code / 重置码 | 用户邮箱、华为账号 | 不可达 |

**客户端提交的任何字节从不参与身份判定。**

## 四个可用身份

| 身份 | 成员 | 获取难度 |
|---|---|---|
| 本人 | suluo278 | 需华为 SSO 或密码 |
| 站点 admin | `desperateW`(ID 3)、`sunzhenxia`(ID 15) 等 | `admin` 字段仅能由 DB 设置 |
| 赛事 contest_admin | `sunzhenxia` `69ce1f41fecdf0da46ccb992`<br>`desperateW` `69ca1fcd93cbe9c76cffc415` | `POST /api/contests/{cid}/admins` → 403 |
| 组 privilege=0 | public 组 9 人 | `POST /api/groups/{gid}/users` → 403 `GROUP_JOIN_NOT_ALLOWED` |

## 为什么注入全灭

| 载荷 | 结果 | 原因 |
|---|---|---|
| `code: {"$ne":null}` | `verification code incorrect` | 服务端 `===` 直接比较，不塞 Mongo 查询 |
| `email: {"$regex":".*"}` | `400 invalid email` | 有类型校验 |
| `$set` / `__proto__` / `constructor.prototype` | `200 success` 但回读不变 | 字段白名单 |
| 并发 30 请求 | `5×400 + 25×429` | 计数原子 |

**不是"没找到注入点"，而是"设计上我的输入不进那条路径"。**
