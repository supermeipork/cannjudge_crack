# 工具说明

所有脚本仅用于授权环境下的安全研究演示，凭据已全部替换为 `REDACTED_*` 占位符。

## captcha_solver.py

`GET /api/users/captcha` 返回的图形验证码是**明文 SVG**，字符直接写在 `<text>` 节点里：

```json
{"captchaId":"...","image":"<svg…><text>5</text><text>n</text><text>c</text><text>c</text>…"}
```

一行正则即可提取，零 OCR：

```python
chars = re.findall(r'<text[^>]*>([^<]*)</text>', svg)
```

## password_reset_chain.py

完整重置链演示：解验证码 → 发码 → 收信 → 重置 → 用新密码登录。

需要自备一个可控邮箱（脚本中使用 mail.tm API 建临时邮箱）。

## email_oracle.py

`POST /api/users/password/reset` 的响应文案直接区分邮箱状态：

| 邮箱状态 | 响应 |
|---|---|
| 不存在 | `验证码错误或已失效`（中文，**永不锁定**） |
| 已注册 | `verification code incorrect`（英文） |
| 已注册无码 | `verification code expired` |
| 超限 | `429 too many verification attempts` |

⇒ 每个候选只需 1 次请求（0.15s），不存在的不计数。

## hmac_bruteforce.py

会话签名密钥爆破框架。

cookie 结构：`base64url({"uid","exp"}) + "." + base64url(HMAC-SHA256(payload))`

用已知的 (payload, sig) 对批量测试候选密钥。实测 8.65 亿候选 0 命中，
说明目标是随机密钥。脚本留作方法论参考。

用法（把 `REDACTED_PAYLOAD` / `REDACTED_SIG` 换成实测值）：

```bash
python3 hmac_bruteforce.py
```
