#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""提交探针 payload 并解码回显。用法: sub.py <payload.json> <cookie> <tag>"""
import json, sys, time, ssl, urllib.request, urllib.error, base64, re, os
B = 'https://cannjudge.cn'
ctx = ssl.create_default_context(); ctx.check_hostname = False; ctx.verify_mode = ssl.CERT_NONE

def req(path, ck, data=None):
    r = urllib.request.Request(B + path, data=(json.dumps(data).encode() if data is not None else None),
                               method='POST' if data is not None else 'GET')
    r.add_header('Content-Type', 'application/json')
    r.add_header('Cookie', 'cannjudge_auth=' + ck)
    r.add_header('User-Agent', 'Mozilla/5.0')
    try:
        with urllib.request.urlopen(r, timeout=60, context=ctx) as resp:
            return resp.status, json.loads(resp.read().decode('utf-8', 'replace'))
    except urllib.error.HTTPError as e:
        try: return e.code, json.loads(e.read().decode('utf-8','replace'))
        except Exception: return e.code, {}
    except Exception as e:
        return 0, {'err': str(e)}

def main():
    pf, ck, tag = sys.argv[1], sys.argv[2], sys.argv[3]
    payload = json.load(open(pf))
    b = ck.split('.')[0].replace('-', '+').replace('_', '/'); b += '=' * (-len(b) % 4)
    payload['userId'] = json.loads(base64.b64decode(b))['uid']
    st, r = req('/api/submissions/submit', ck, payload)
    print('submit', st, json.dumps(r)[:300])
    if st != 200 or r.get('code') not in (0, None):
        json.dump(r, open(tag + '.submit_err.json', 'w'), ensure_ascii=False); return 2
    dd = r.get('data') or {}
    sid = dd.get('submissionId') or dd.get('_id')
    print('sid', sid); open(tag + '.sid', 'w').write(str(sid))
    t0 = time.time(); last = None
    while time.time() - t0 < 600:
        time.sleep(6)
        s2, d = req('/api/submissions/' + str(sid), ck)
        if s2 != 200: continue
        dd = d.get('data') or d; stt = dd.get('status')
        if stt != last: print('  status', stt, flush=True); last = stt
        if stt and stt not in ('Pending','Queued','Waiting','Compiling','Judging','Running'):
            json.dump(d, open(tag + '.res.json', 'w'), ensure_ascii=False)
            for idx, x in enumerate(dd.get('result') or []):
                m = x.get('msg') or ''
                if not m: continue
                print(f'--- tc{idx} status={x.get("testcase_status")} msglen={len(m)}')
                mm = re.search(r'LEN=(\d+)\|', m)
                raw = None
                if mm:
                    tot = int(mm.group(1)); body = m.split('LEN=', 1)[1].split('|', 1)[1]
                    body = body.split('|R|')[0].split('\n')[0]
                    body = re.sub(r'[^A-Za-z0-9_-].*$', '', body)
                    b = body.replace('-', '+').replace('_', '/'); b += '=' * (-len(b) % 4)
                    try: raw = base64.b64decode(b)
                    except Exception as e: print('b64err', e)
                    if raw is not None:
                        print(f'TOTAL_OUT={tot} decoded={len(raw)}')
                        open(tag + '.raw', 'wb').write(raw)
                        print(raw.decode('utf-8', 'replace'))
                if raw is None:
                    print('RAW:', m[:600])
                    open(tag + '.raw', 'w').write(m)
            return 0
    print('timeout'); return 3

sys.exit(main())
