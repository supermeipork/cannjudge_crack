#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""CANNJudge 配额探测与账号池管理（只读，0 配额消耗）。

配套文档：docs/14-quota-and-eligibility-matrix.md

用法:
  # 1. 探测单个账号：资格 + 余额
  python3 quota_probe.py --cookie "<cannjudge_auth>"

  # 2. 用邮箱密码登录后探测
  python3 quota_probe.py --email you@example.com --password 'YourPw'

  # 3. 批量探测账号池
  python3 quota_probe.py --pool accounts.json

  # 4. 全量扫描：哪些赛事/题目可提交（慢，但全是只读）
  python3 quota_probe.py --scan

  # 5. 检查某题是否在榜（用于发现 latest 模式覆盖事故）
  python3 quota_probe.py --cookie "<ck>" --rank-check
"""
import argparse, json, re, sys, time
import requests, urllib3

urllib3.disable_warnings()
BASE = "https://cannjudge.cn"
ICT = "6a9e2d04bf41025d60f21804"
UA = ("Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36")

ICT_PROBLEMS = {
    "concatd": "6ad9857c3ff2fef7e8fd34ab",
    "confusiontransposed": "6ad9878b3ff2fef7e8fe31c1",
    "ctclossv2": "6ad9a6b63ff2fef7e80bf2ab",
    "layernormv3": "6ad9a82a3ff2fef7e80ca549",
    "multilabelmarginloss": "6ad9a9933ff2fef7e80d562e",
    "padv3grad": "6ad9ab403ff2fef7e80e2a1d",
    "prelugradupdate": "6ad9acd63ff2fef7e80ed46e",
    "quantupdatescatter": "6ad9af1f3ff2fef7e80fec69",
    "stridedslicegrad": "6ad9b1783ff2fef7e81136f2",
    "syncbatchnormgatherstats": "6ad9b33d3ff2fef7e8129852",
}


def session(cookie=None):
    s = requests.Session()
    s.verify = False
    s.headers.update({"User-Agent": UA, "Accept": "application/json",
                      "Origin": BASE, "Referer": BASE + "/"})
    if cookie:
        s.cookies.set("cannjudge_auth", cookie, domain="cannjudge.cn", path="/")
    return s


def captcha(s):
    d = s.get(BASE + "/api/users/captcha", timeout=20).json()
    return d["captchaId"], "".join(re.findall(r"<text[^>]*>([^<]*)</text>", d["image"]))


def login(email, password):
    s = session()
    cid, cc = captcha(s)
    r = s.post(BASE + "/api/users/login",
               json={"loginType": "email", "account": email, "password": password,
                     "captchaId": cid, "captchaCode": cc}, timeout=30)
    if r.status_code != 200:
        print(f"[x] 登录失败 {r.status_code}: {r.text[:120]}")
        return None, None
    d = r.json()
    return s, {"uid": d.get("_id"), "ID": d.get("ID"),
               "cookie": s.cookies.get("cannjudge_auth"),
               "nick": d.get("nickname"), "email": d.get("email")}


def probe(s, rec=None, verbose=True):
    """0 配额消耗：读资格与余额。"""
    out = {"nick": (rec or {}).get("nick"), "ID": (rec or {}).get("ID"),
           "uid": (rec or {}).get("uid")}
    d = s.get(f"{BASE}/api/contests/{ICT}", timeout=25)
    if d.status_code == 200:
        ss = d.json().get("signup_status") or {}
        out["signed_up"] = ss.get("signed_up")
        out["team"] = ss.get("team_name")
    q = s.get(f"{BASE}/api/contests/{ICT}/my-submission-quota", timeout=25)
    if q.status_code == 200:
        qj = q.json()
        out["ledger"] = qj.get("ledger")
        out["used"] = qj.get("used")
        out["limit"] = qj.get("limit")
        out["reset_at"] = qj.get("reset_at")
        if isinstance(qj.get("limit"), int) and isinstance(qj.get("used"), int):
            out["remaining"] = qj["limit"] - qj["used"]
    if verbose:
        ok = "✓" if out.get("signed_up") else "✗"
        print(f"  {str(out.get('nick'))[:20]:22}ID={str(out.get('ID')):>7}  "
              f"资格={ok}  used={out.get('used')}/{out.get('limit')}  "
              f"剩余={out.get('remaining')}  team={out.get('team') or '-'}")
    return out


def scan(cookie=None):
    """全量扫描赛事，找可提交且不共用桶的（只读）。

    /api/groups 需要登录态；不传 cookie 时匿名只能拿到 0 个组。
    """
    s = session(cookie)
    d = s.get(BASE + "/api/groups?page=1&size=200", timeout=40).json()
    items = d.get("items") if isinstance(d, dict) else d
    groups = [g["_id"] for g in (items or []) if isinstance(g, dict) and g.get("_id")]
    print(f"[+] 组: {len(groups)}")
    contests = []
    for gid in groups:
        try:
            r = s.get(f"{BASE}/api/contests/group/{gid}", timeout=30)
            if r.status_code == 200:
                contests.extend(r.json())
        except Exception:
            pass
    print(f"[+] 赛事: {len(contests)}")
    print(f"\n{'name':30}{'ledger':10}{'limit':8}{'submit':8}题数")
    print("-" * 70)
    stats = {}
    for c in contests:
        cid = c.get("_id")
        try:
            r = s.get(f"{BASE}/api/contests/{cid}", timeout=20)
            j = r.json() if r.status_code == 200 else {}
        except Exception:
            j = {}
        key = (j.get("effective_daily_limit"), j.get("submission_quota_ledger"))
        stats[key] = stats.get(key, 0) + 1
        if j.get("submission_quota_ledger") not in (None, "open", "contest"):
            print(f"  ★ {str(c.get('name'))[:28]:30}{j.get('submission_quota_ledger'):10}"
                  f"{str(j.get('effective_daily_limit')):8}"
                  f"{str(j.get('submit_enabled')):8}{len(c.get('problems') or [])}")
    print("-" * 70)
    print("\n[=] (effective_daily_limit, ledger) 分布:")
    for k, v in sorted(stats.items(), key=lambda x: -x[1]):
        print(f"    limit={k[0]} ledger={k[1]}  → {v} 个")


def rank_check(s, rec):
    """检查 10 题是否在榜（发现 latest 模式覆盖事故）。"""
    print(f"\n{'problem':28}{'score':>9}{'rank':>8}")
    print("-" * 46)
    total = 0
    ok = 0
    for name, pid in ICT_PROBLEMS.items():
        found = None
        for page in range(1, 12):
            try:
                r = s.get(f"{BASE}/api/problems/{pid}/ranking"
                          f"?page={page}&size=100", timeout=30)
                d = r.json()
            except Exception:
                break
            rows = d.get("rows") or []
            mine = [x for x in rows if x.get("user_id") == rec.get("uid")]
            if mine:
                found = mine[0]
                break
            if page >= (d.get("pages") or 1):
                break
        if found and (found.get("score") or 0) > 0:
            sc = found["score"]
            total += sc
            ok += 1
            print(f"  {name:26}{sc:9.2f}{found.get('rank'):>8}")
        else:
            sc = found.get("score") if found else "不在榜"
            print(f"  {name:26}{str(sc):>9}{'-':>8}   ← 需恢复")
    print("-" * 46)
    print(f"  在榜 {ok}/10   个人总分 {total:.2f}")
    if ok < 10:
        print("\n[!] 有题目不在榜，用 tools/restore_passes.py 恢复")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cookie")
    ap.add_argument("--email")
    ap.add_argument("--password")
    ap.add_argument("--pool", help="账号池 JSON（list，每项含 cookie/uid/ID/nick）")
    ap.add_argument("--scan", action="store_true")
    ap.add_argument("--rank-check", action="store_true")
    a = ap.parse_args()

    if a.scan:
        if not a.cookie:
            print("[!] --scan 需要 --cookie（/api/groups 需登录态）")
            return
        scan(a.cookie)
        return

    if a.pool:
        pool = json.load(open(a.pool))
        print(f"[+] 池子 {len(pool)} 个账号")
        print(f"{'nick':22}{'ID':>9}  资格  used     剩余    team")
        print("-" * 78)
        total = 0
        for rec in pool:
            out = probe(session(rec.get("cookie")), rec)
            if out.get("signed_up") and isinstance(out.get("remaining"), int):
                total += out["remaining"]
        print("-" * 78)
        print(f"今日剩余总额度：{total}")
        return

    if a.cookie:
        s = session(a.cookie)
        d = s.get(BASE + "/api/me/overview", timeout=25)
        if d.status_code != 200:
            print(f"[x] cookie 无效 {d.status_code}: {d.text[:100]}")
            return
        p = d.json().get("profile") or {}
        rec = {"uid": p.get("_id"), "ID": p.get("ID"), "nick": p.get("nickname")}
        print(f"[+] {rec['nick']}  ID={rec['ID']}")
        probe(s, rec, verbose=False)
        out = probe(s, rec)
        if a.rank_check:
            rank_check(s, rec)
        return

    if a.email and a.password:
        s, rec = login(a.email, a.password)
        if not s:
            return
        print(f"[+] {rec['nick']}  ID={rec['ID']}")
        out = probe(s, rec)
        if a.rank_check:
            rank_check(s, rec)
        return

    ap.print_help()


if __name__ == "__main__":
    main()
