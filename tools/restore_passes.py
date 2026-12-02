#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""从存档的 Pass 源码包恢复 ICT 十题排行榜记录。

配套文档：docs/14-quota-and-eligibility-matrix.md §14.14

背景：
  ICT 十题全部 ranking_submission_mode="latest"。
  最新一次提交覆盖排行榜记录 —— 失败的测试提交会抹掉历史 Pass。

事故记录（2026-12-01）：
  向 8 道题提交占位代码 → 排行榜全部变 Compile Error → ConcatD 64.37 → 0.00
  用本脚本从存档恢复 → 8 题全部回到 Pass

前提：
  pkgs/ 目录下有 <nick>__<problem>__<sid>_x/code/ 形式的解包目录
  （由 tools/submit.py 或历史抓取产生）

用法:
  python3 restore_passes.py --probe                       # 只查缺哪些
  python3 restore_passes.py --run --user nanmelessmemory  # 执行恢复
  python3 restore_passes.py --run --user X --only concatd # 只恢复一题
"""
import argparse, json, os, sys, time
import requests, urllib3

urllib3.disable_warnings()

BASE = "https://cannjudge.cn"
ICT = "6a9e2d04bf41025d60f21804"
COOLDOWN = 185
UA = ("Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36")

HERE = os.path.dirname(os.path.abspath(__file__))
PKG_ROOT = os.environ.get("CJ_PKG_ROOT", os.path.join(HERE, "..", "pkgs"))

PROBLEMS = {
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

# 文件名 stem（实测确认，注意 prelu 是 p_relu 不是 prelu）
STEM = {
    "concatd": "concat_d",
    "confusiontransposed": "confusion_transpose_d",
    "ctclossv2": "ctc_loss_v2",
    "layernormv3": "layer_norm_v3",
    "multilabelmarginloss": "multilabel_margin_loss",
    "padv3grad": "pad_v3_grad",
    "prelugradupdate": "p_relu_grad_update",
    "quantupdatescatter": "quant_update_scatter",
    "stridedslicegrad": "strided_slice_grad",
    "syncbatchnormgatherstats": "sync_batch_norm_gather_stats",
}

EDITABLE = [
    "op_host/{stem}_def.cpp",
    "op_host/{stem}_infershape.cpp",
    "op_host/{stem}_tiling.cpp",
    "op_kernel/{stem}.cpp",
    "op_kernel/{stem}.h",
    "op_kernel/{stem}_tiling_data.h",
    "op_kernel/{stem}_tiling_key.h",
]


def session(rec):
    s = requests.Session()
    s.verify = False
    s.headers.update({"User-Agent": UA, "Accept": "application/json",
                      "Origin": BASE, "Referer": BASE + "/"})
    s.cookies.set("cannjudge_auth", rec["cookie"], domain="cannjudge.cn", path="/")
    return s


def find_pkg(user, name):
    if not os.path.isdir(PKG_ROOT):
        return None
    prefix = f"{user}__{name}__"
    for d in os.listdir(PKG_ROOT):
        if d.startswith(prefix) and d.endswith("_x"):
            return os.path.join(PKG_ROOT, d, "code")
    return None


def collect_files(user, name):
    root = find_pkg(user, name)
    if not root:
        return None, f"包不存在: {user}__{name}"
    stem = STEM.get(name)
    files = []
    for pat in EDITABLE:
        rel = pat.format(stem=stem)
        p = os.path.join(root, rel)
        if not os.path.isfile(p):
            d, base = os.path.split(p)
            if os.path.isdir(d):
                cands = [f for f in os.listdir(d)
                         if f.endswith(os.path.splitext(base)[1])]
                if cands:
                    p = os.path.join(d, cands[0])
        if not os.path.isfile(p):
            return None, f"缺文件: {rel}"
        files.append({"path": rel,
                      "content": open(p, encoding="utf-8", errors="ignore").read()})
    return files, None


def on_board(s, uid, pid):
    for page in range(1, 12):
        try:
            r = s.get(f"{BASE}/api/problems/{pid}/ranking"
                      f"?page={page}&size=100", timeout=30)
            d = r.json()
        except Exception:
            return None, None
        rows = d.get("rows") or []
        mine = [x for x in rows if x.get("user_id") == uid]
        if mine:
            return (mine[0].get("score") or 0) > 0, mine[0].get("score")
        if page >= (d.get("pages") or 1):
            break
    return False, None


def probe(recs):
    print(f"{'problem':28}" + "".join(f"{r['nick'][:14]:16}" for r in recs))
    print("-" * (28 + 16 * len(recs)))
    need = {}
    for name, pid in PROBLEMS.items():
        line = f"{name:28}"
        for rec in recs:
            ok, _ = on_board(session(rec), rec["uid"], pid)
            line += f"{'✓' if ok else '✗':16}"
            if ok is False:
                need.setdefault(rec["nick"], []).append(name)
        print(line)
    print("-" * (28 + 16 * len(recs)))
    for k, v in need.items():
        print(f"  {k} 需恢复 {len(v)} 题: {', '.join(v)}")
    return need


def run(recs, only=None):
    for rec in recs:
        s = session(rec)
        todo = []
        for name, pid in PROBLEMS.items():
            if only and name not in only:
                continue
            ok, _ = on_board(s, rec["uid"], pid)
            if ok is False:
                todo.append((name, pid))
        if not todo:
            print(f"[=] {rec['nick']} 无缺失")
            continue
        print(f"\n[+] {rec['nick']} 需恢复 {len(todo)} 题")
        for i, (name, pid) in enumerate(todo):
            files, err = collect_files(rec["nick"], name)
            if err:
                print(f"  [{i+1}] {name}: {err}")
                continue
            r = s.post(f"{BASE}/api/submissions/submit",
                       json={"problemId": pid, "userId": rec["uid"], "files": files},
                       timeout=240)
            print(f"  [{i+1}/{len(todo)}] {name:26}{r.status_code} "
                  f"{r.text[:100]}".replace("\n", " "), flush=True)
            if r.status_code == 200:
                sid = (r.json().get("data") or {}).get("submissionId")
                if sid:
                    for _ in range(90):
                        d = s.get(f"{BASE}/api/submissions/{sid}", timeout=30)
                        if d.status_code == 200:
                            st = d.json().get("status")
                            if st not in ("Pending", "Judging", "Compiling",
                                          "Running", None):
                                print(f"        → {st}", flush=True)
                                break
                        time.sleep(3)
            if i < len(todo) - 1:
                print(f"        冷却 {COOLDOWN}s ...", flush=True)
                time.sleep(COOLDOWN)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", default=os.path.join(HERE, "..", "accounts.json"),
                    help="账号池 JSON")
    ap.add_argument("--user", help="只处理指定账号昵称")
    ap.add_argument("--only", help="逗号分隔的题名")
    ap.add_argument("--probe", action="store_true")
    ap.add_argument("--run", action="store_true")
    a = ap.parse_args()

    if not os.path.isfile(a.pool):
        print(f"[x] 账号池不存在: {a.pool}")
        print("    需要 [{\"nick\",\"uid\",\"ID\",\"cookie\"}, ...]")
        return
    recs = json.load(open(a.pool))
    if a.user:
        recs = [r for r in recs if r.get("nick") == a.user]
    if not recs:
        print("[x] 无匹配账号")
        return
    if a.probe or not a.run:
        probe(recs)
        return
    only = set(a.only.split(",")) if a.only else None
    run(recs, only)


if __name__ == "__main__":
    main()
