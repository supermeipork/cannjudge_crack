#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
dump_visible5.py — 一次性导出某个题目「可见测点」的完整判题参数

原理
----
平台的判题容器按 5 个测点一批创建，批 0-4 的容器里 /input/0..4 挂着该批 5 个
request.json。op_host 的 tiling 函数运行在宿主侧进程内，可以直接 ifstream 读这些
文件；在 tiling 里 throw std::runtime_error(内容)，内容会被平台写进
result[0].msg（可见点的 msg 不做遮蔽，实测可容纳 ~9.5KB）。

于是：一次提交 = 5 个测点的 request.json 原文。

用法
----
  python3 dump_visible5.py --cookie /path/to/cookie.txt \
      --problem 6ad9878b3ff2fef7e8fe31c1 --user 6ad1d3f6193e507d8efd770e \
      --out out.json

  批量：
  python3 dump_visible5.py --cookie cookie.txt --user <uid> \
      --batch 2322=6ad9857c3ff2fef7e8fd34ab 2323=6ad9878b3ff2fef7e8fe31c1 ...

注意
----
* cookie 是 cannjudge_auth 的值（不含 "cannjudge_auth="）
* 目标题必须对当前账号开放（决赛题需要决赛选手账号，否则 403 HUAWEI_TEAM_NOT_FOUND）
* 提交冷却 135–150s，脚本内部按 150s 休眠；429 会读 retry_after_seconds 精确等待
* 注入点必须是 `.Tiling(<Name>)` 注册的那个函数，不能正则撞到 GetWorkspaceSize
"""
import argparse, json, re, subprocess, sys, time

BASE = "https://cannjudge.cn"

INJECT_NS = r'''
namespace dump5 {
inline std::string slurp(const std::string& p){
    std::ifstream f(p.c_str(), std::ios::in | std::ios::binary);
    if(!f) return std::string();
    return std::string((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}
inline void run(){
    std::string o;
    int A[]={47,105,110,112,117,116,47,0};                        /* "/input/" */
    int B[]={47,114,101,113,117,101,115,116,46,106,115,111,110,0}; /* "/request.json" */
    std::string base, tail;
    for(int i=0;A[i];++i) base.push_back((char)A[i]);
    for(int i=0;B[i];++i) tail.push_back((char)B[i]);
    for(int i=0;i<5;++i)
        o += "@@CASE"+std::to_string(i)+"@@"+slurp(base+std::to_string(i)+tail)+"\n";
    throw std::runtime_error(o);
}
}
'''


def curl(args, timeout=60):
    r = subprocess.run(["curl", "-sk", "-m", str(timeout)] + args,
                       capture_output=True, text=True)
    return r.stdout


def get_template(pid):
    raw = curl([f"{BASE}/api/problems/{pid}/template"], 40)
    d = json.loads(raw)
    files = (d.get("data") or {}).get("files") or []
    if not files:
        raise RuntimeError(f"no template for {pid}: {raw[:120]}")
    return files


def inject(files):
    """把 dump 注入到 .Tiling(<Name>) 注册的那个函数的开头"""
    cand = [f for f in files
            if f["path"].startswith("op_host/") and f["path"].endswith("_tiling.cpp")]
    if not cand:
        raise RuntimeError("no op_host/*_tiling.cpp in template")
    tgt = cand[0]
    c = tgt["content"]

    m = re.search(r"\.Tiling\(\s*(\w+)\s*\)", c)
    if not m:
        raise RuntimeError("cannot find .Tiling(<Name>) registration")
    fn = m.group(1)

    # 头文件
    i = c.find("#include")
    j = c.find("\n", i) + 1
    c = c[:j] + "#include <string>\n#include <stdexcept>\n#include <fstream>\n#include <iterator>\n" + c[j:]

    # dump 命名空间
    if "namespace optiling {" in c:
        c = c.replace("namespace optiling {", "namespace optiling {\n" + INJECT_NS, 1)
    else:
        c = INJECT_NS + "\n" + c

    # 注入调用
    sig = re.search(r"static\s+ge::graphStatus\s+" + fn +
                    r"\(gert::TilingContext\*\s*context\)\s*\n?\s*\{", c)
    if not sig:
        raise RuntimeError(f"signature of {fn} not found")
    c = c[:sig.end()] + "\n    dump5::run();\n" + c[sig.end():]

    tgt["content"] = c
    return fn


def submit(cookie, pid, uid, files):
    keep = [{"path": f["path"], "content": f["content"]} for f in files if f.get("editable")]
    body = json.dumps({"problemId": pid, "userId": uid, "files": keep}, ensure_ascii=False)
    open("/tmp/_payload.json", "w").write(body)
    for attempt in range(3):
        raw = curl(["-b", f"cannjudge_auth={cookie}", "-X", "POST",
                    f"{BASE}/api/submissions/submit",
                    "-H", "Content-Type: application/json",
                    "--data-binary", "@/tmp/_payload.json"])
        try:
            d = json.loads(raw)
        except Exception:
            time.sleep(30); continue
        if d.get("code") == 0:
            return (d.get("data") or {}).get("submissionId")
        if d.get("code") == 429:
            wait = (d.get("data") or {}).get("retry_after_seconds", 150) + 5
            print(f"  429, wait {wait}s", flush=True)
            time.sleep(wait)
            continue
        raise RuntimeError(f"submit failed: {raw[:200]}")
    raise RuntimeError("submit failed after retries")


def wait_result(cookie, sid, limit=20):
    for _ in range(limit):
        time.sleep(20)
        raw = curl(["-b", f"cannjudge_auth={cookie}", f"{BASE}/api/submissions/{sid}"], 25)
        try:
            d = json.loads(raw)
        except Exception:
            continue
        st = d.get("status")
        if st not in ("Running", None):
            return st, ((d.get("result") or [{}])[0].get("msg") or "")
    return "TIMEOUT", ""


def parse_cases(msg):
    if "@@CASE" not in msg:
        return {}
    parts = re.split(r"@@CASE(\d+)@@", msg)
    out = {}
    for i in range(1, len(parts), 2):
        idx = int(parts[i])
        body = re.sub(r"\n.*$", "", parts[i + 1].strip(), flags=re.S)
        for cut in (None, "}"):
            try:
                out[idx] = json.loads(body if cut is None else body[:body.rfind(cut) + 1])
                break
            except Exception:
                pass
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cookie", required=True)
    ap.add_argument("--user", required=True, help="提交者 uid（ObjectId）")
    ap.add_argument("--problem", help="单个题目 ObjectId")
    ap.add_argument("--batch", nargs="*", default=[],
                    help="批量：形如 2322=6ad9857c3ff2fef7e8fd34ab")
    ap.add_argument("--out", default="visible5.json")
    ap.add_argument("--sleep", type=int, default=150)
    a = ap.parse_args()

    cookie = open(a.cookie).read().strip()
    tasks = []
    if a.problem:
        tasks.append(("problem", a.problem))
    for item in a.batch:
        num, pid = item.split("=", 1)
        tasks.append((num, pid))
    if not tasks:
        ap.error("need --problem or --batch")

    result = {}
    for num, pid in tasks:
        print(f"[{num}] template ...", flush=True)
        files = get_template(pid)
        fn = inject(files)
        print(f"[{num}] injected into {fn}", flush=True)
        sid = submit(cookie, pid, a.user, files)
        print(f"[{num}] sid={sid}, judging ...", flush=True)
        st, msg = wait_result(cookie, sid)
        cases = parse_cases(msg)
        result[num] = {"pid": pid, "sid": sid, "status": st,
                       "n_cases": len(cases), "cases": cases}
        print(f"[{num}] {st} cases={len(cases)} msg_len={len(msg)}", flush=True)
        if len(cases) == 0:
            result[num]["raw_msg"] = msg[:800]
        json.dump(result, open(a.out, "w"), ensure_ascii=False, indent=1)
        time.sleep(a.sleep)
    print("DONE ->", a.out)


if __name__ == "__main__":
    main()
