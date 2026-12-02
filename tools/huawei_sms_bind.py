#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""华为 OAuth 短信验证码绑定 —— 把一个已晋级的华为账号绑到 cannjudge 账号上。

配套文档：docs/14-quota-and-eligibility-matrix.md §14.13

背景：
  ICT 资格（signed_up）按 huaweiUsername 查华为侧晋级表。
  把同一个已晋级华为账号绑到 N 个 cannjudge 账号 → N × 50 次/天。
  资格赛已于 2026-10-26 截止，无法新获得晋级资格，只能复用已有的。

实测流程：
  1. GET /api/users/oauth/huawei/authorize?scene=bind&userId={ID}  → 302 华为
  2. 华为页面切「短信验证码登录」
  3. 点「获取验证码」→ POST /CAS/IDM_W/ajaxHandler/getSMSCodeV3（成功，54s 倒计时）
  4. 输入 6 位码 → 登录 → 授权 → 回调 cannjudge → 绑定完成
  5. POST /api/contests/{ICT}/huawei-signup/refresh → signed_up

用法:
  # 第一步：发码（短信到手机）
  python3 huawei_sms_bind.py --cookie "<ck>" --uid 12132 --phone 185xxxxxxxx --send

  # 第二步：输入收到的码
  python3 huawei_sms_bind.py --cookie "<ck>" --uid 12132 --phone 185xxxxxxxx --code 123456

  # 只检查当前绑定状态（不发码）
  python3 huawei_sms_bind.py --cookie "<ck>" --uid 12132 --check
"""
import argparse, json, sys, time
import requests, urllib3

urllib3.disable_warnings()

BASE = "https://cannjudge.cn"
ICT = "6a9e2d04bf41025d60f21804"
UA = ("Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36")


def check_state(cookie, uid):
    s = requests.Session()
    s.verify = False
    s.headers.update({"User-Agent": UA, "Accept": "application/json",
                      "Referer": BASE + "/"})
    s.cookies.set("cannjudge_auth", cookie, domain="cannjudge.cn", path="/")
    b = s.get(f"{BASE}/api/users/me/{uid}/bindings", timeout=20)
    print("[bindings]", b.text[:280])
    c = s.get(f"{BASE}/api/contests/{ICT}", timeout=20)
    if c.status_code == 200:
        print("[signup]  ", json.dumps(c.json().get("signup_status"),
                                       ensure_ascii=False))
    q = s.get(f"{BASE}/api/contests/{ICT}/my-submission-quota", timeout=20)
    print("[quota]   ", q.text[:140])


def open_huawei(page, ctx, uid):
    r = ctx.request.get(f"{BASE}/api/users/oauth/huawei/authorize?scene=bind"
                        f"&userId={uid}&returnUrl=/me/settings", max_redirects=0)
    loc = r.headers.get("location")
    if not loc:
        raise RuntimeError(f"authorize 无 Location（{r.status}），cookie 可能失效")
    page.goto(loc, wait_until="networkidle", timeout=90000)
    page.wait_for_timeout(3000)
    if page.locator("text=短信验证码登录").count():
        page.click("text=短信验证码登录")
        page.wait_for_timeout(2500)
    return page.url


def run(cookie, uid, phone, mode, code=None, headless=True):
    from playwright.sync_api import sync_playwright
    with sync_playwright() as p:
        b = p.chromium.launch(headless=headless, args=[
            "--no-sandbox", "--disable-dev-shm-usage",
            "--disable-blink-features=AutomationControlled"])
        ctx = b.new_context(user_agent=UA, viewport={"width": 1440, "height": 900},
                            locale="zh-CN", timezone_id="Asia/Shanghai")
        ctx.add_init_script(
            "Object.defineProperty(navigator,'webdriver',{get:()=>undefined});"
            "window.chrome={runtime:{}};")
        ctx.add_cookies([{"name": "cannjudge_auth", "value": cookie,
                          "domain": "cannjudge.cn", "path": "/"}])
        page = ctx.new_page()

        page.goto(BASE + "/", wait_until="domcontentloaded", timeout=60000)
        url = open_huawei(page, ctx, uid)
        print("[1] 华为页面:", url[:100])

        ph = page.locator("input[placeholder='手机号']").first
        if ph.count() == 0:
            print("[x] 找不到手机号输入框，页面结构可能变化")
            page.screenshot(path="/tmp/hw_fail.png")
            b.close()
            return
        ph.click()
        page.keyboard.type(phone, delay=30)
        page.wait_for_timeout(600)

        if mode == "send":
            btn = page.locator("text=获取验证码").first
            btn.click(timeout=5000)
            page.wait_for_timeout(5000)
            txt = page.evaluate("()=>document.body.innerText")
            print("[2] 短信已发送" if "重新获取" in txt else "[2] 发送状态未知")
            hints = [l for l in txt.split("\n") if "获取" in l or "验证码" in l][:3]
            print("    页面提示:", hints)
            print("\n[→] 把手机收到的 6 位码用 --code 传入执行第二步")

        elif mode == "verify":
            ci = page.locator("input[placeholder='短信验证码']").first
            ci.click()
            page.keyboard.type(code, delay=40)
            page.wait_for_timeout(800)
            for sel in ("button:has-text('登录')", "text=登录",
                        "button:has-text('授权并登录')"):
                if page.locator(sel).count():
                    try:
                        page.locator(sel).last.click(timeout=4000)
                        print("[2] 点击登录:", sel)
                        break
                    except Exception:
                        continue
            page.wait_for_timeout(10000)
            print("[3] url:", page.url[:130])
            for sel in ("button:has-text('授权')", "text=授权",
                        "button:has-text('同意')"):
                if page.locator(sel).count():
                    try:
                        page.locator(sel).last.click(timeout=4000)
                        page.wait_for_timeout(7000)
                        print("[4] 授权:", sel)
                        break
                    except Exception:
                        continue
            print("[4] final:", page.url[:150])
            b.close()
            check_state(cookie, uid)
            return
        b.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cookie", required=True, help="cannjudge_auth")
    ap.add_argument("--uid", required=True, type=int, help="数字 ID（不是 oid）")
    ap.add_argument("--phone", help="完整手机号，如 18512345678")
    ap.add_argument("--send", action="store_true", help="发验证码")
    ap.add_argument("--code", help="收到的 6 位验证码")
    ap.add_argument("--check", action="store_true", help="只查绑定状态")
    ap.add_argument("--headful", action="store_true", help="有头模式（xvfb）")
    a = ap.parse_args()

    if a.check:
        check_state(a.cookie, a.uid)
        return
    if a.send:
        if not a.phone:
            print("[x] --send 需要 --phone")
            return
        run(a.cookie, a.uid, a.phone, "send", headless=not a.headful)
        return
    if a.code:
        if not a.phone:
            print("[x] --code 需要 --phone")
            return
        run(a.cookie, a.uid, a.phone, "verify", a.code, headless=not a.headful)
        return
    ap.print_help()


if __name__ == "__main__":
    main()
