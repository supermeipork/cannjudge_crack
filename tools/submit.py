#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
submit.py — 提交算子代码并打印逐测点结果

用法
----
  python3 submit.py --cookie cookie.txt --user <uid> --problem <pid> --src code/
  python3 submit.py --cookie cookie.txt --user <uid> \
      --payload submit/confusiontransposed_2323_submit_ready.json

要点
----
* payload 里的 userId 必须与 cookie 属于同一个账号，否则 401「登录状态已失效」
* 冷却 135–150s；429 会读 retry_after_seconds 精确等待
* 隐藏测点只回 4 个字段（无 msg、time 恒 null），这是平台设计
"""
import argparse, json, os, subprocess, time

BASE = "https://cannjudge.cn"


def curl(args, t=60):
    return subprocess.run(["curl", "-sk", "-m", str(t)] + args,
                          capture_output=True, text=True).stdout


def pack(src):
    files = []
    for r, _, fs in os.walk(src):
        for f in sorted(fs):
            p = os.path.join(r, f)
            files.append({"path": os.path.relpath(p, src).replace("\\", "/"),
                          "content": open(p, encoding="utf-8").read()})
    files.sort(key=lambda x: x["path"])
    return files


def submit(cookie, payload):
    json.dump(payload, open("/tmp/_p.json", "w"), ensure_ascii=False)
    for _ in range(3):
        raw = curl(["-b", f"cannjudge_auth={cookie}", "-X", "POST",
                    f"{BASE}/api/submissions/submit",
                    "-H", "Content-Type: application/json",
                    "--data-binary", "@/tmp/_p.json"])
        try:
            d = json.loads(raw)
        except Exception:
            time.sleep(30); continue
        if d.get("code") == 0:
            return d["data"]["submissionId"]
        if d.get("code") == 429:
            w = (d.get("data") or {}).get("retry_after_seconds", 150) + 5
            print(f"  429 冷却 {w}s", flush=True); time.sleep(w); continue
        raise SystemExit(f"提交失败: {raw[:300]}")
    raise SystemExit("重试后仍失败")


def poll(cookie, sid):
    while True:
        time.sleep(20)
        d = json.loads(curl(["-b", f"cannjudge_auth={cookie}",
                             f"{BASE}/api/submissions/{sid}"]) or "{}")
        st = d.get("status")
        if st and st != "Running":
            return d


def show(d):
    print(f"status : {d.get('status')}")
    print(f"点数    : {len(d.get('result') or [])} / total={d.get('total_testcase_count')}")
    print(f"{'#':>3} {'status':<14} {'time(µs)':>10} {'prec':>6}  msg")
    for i, x in enumerate(d.get("result") or []):
        st = x.get("testcase_status")
        if st == "Hidden":
            print(f"{i:>3} {'Hidden':<14} {'-':>10} {'-':>6}")
            continue
        msg = (x.get("msg") or "").replace("\n", " ")[:120]
        print(f"{i:>3} {st:<14} {str(x.get('time')):>10} {str(x.get('precision_ratio')):>6}  {msg}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cookie", required=True)
    ap.add_argument("--user")
    ap.add_argument("--problem")
    ap.add_argument("--src")
    ap.add_argument("--payload")
    ap.add_argument("--keep", action="store_true", help="保存完整响应到 out.json")
    a = ap.parse_args()

    cookie = open(a.cookie).read().strip()
    if a.payload:
        p = json.load(open(a.payload, encoding="utf-8"))
        if a.user: p["userId"] = a.user
    else:
        if not (a.user and a.problem and a.src):
            ap.error("需要 --user --problem --src，或 --payload")
        p = {"problemId": a.problem, "userId": a.user, "files": pack(a.src)}

    print(f"files={len(p['files'])} problemId={p['problemId']} userId={p['userId']}")
    sid = submit(cookie, p)
    print(f"sid = {sid}，判题中…", flush=True)
    d = poll(cookie, sid)
    show(d)
    if a.keep:
        json.dump(d, open("out.json", "w"), ensure_ascii=False, indent=1)
        print("完整响应 -> out.json")


if __name__ == "__main__":
    main()
