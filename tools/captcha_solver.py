import json,re,ssl,urllib.request,urllib.error,time,sys
ctx=ssl.create_default_context(); ctx.check_hostname=False; ctx.verify_mode=ssl.CERT_NONE
B='https://cannjudge.cn'
def post(p,body,hdrs=None):
    d=json.dumps(body).encode()
    h={'Content-Type':'application/json','User-Agent':'Mozilla/5.0'}
    if hdrs: h.update(hdrs)
    r=urllib.request.Request(B+p,data=d,headers=h)
    t=time.time()
    try:
        with urllib.request.urlopen(r,timeout=25,context=ctx) as resp:
            return resp.status, resp.read().decode('utf-8','replace'), time.time()-t
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode('utf-8','replace'), time.time()-t
    except Exception as e:
        return 0, str(e), time.time()-t
def get(p):
    r=urllib.request.Request(B+p,headers={'User-Agent':'Mozilla/5.0'})
    with urllib.request.urlopen(r,timeout=25,context=ctx) as resp:
        return resp.read().decode()
def solve():
    d=json.loads(get('/api/users/captcha'))
    cid=d['captchaId']; svg=d['image']
    chars=re.findall(r'<text[^>]*>([^<]*)</text>',svg)
    return cid, ''.join(chars).strip(), svg
for em in sys.argv[1:]:
    cid, code, svg = solve()
    st,body,dt = post('/api/users/password/reset/code', {'email':em,'captchaId':cid,'captchaCode':code})
    print(f"{em:34s} captcha='{code}' -> {st} {dt:.2f}s  {body[:140]}")
    time.sleep(1.2)
