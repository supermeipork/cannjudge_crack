import hmac,hashlib,base64,json
payload=b'REDACTED_PAYLOAD'
sig='REDACTED_SIG'
def b64u(b): return base64.urlsafe_b64encode(b).decode().rstrip('=')
cands=['','secret','SECRET','cannjudge','CANNJudge','cannjudge_secret','CANNJUDGE_SECRET',
 'session','session_secret','SESSION_SECRET','cookie','cookie_secret','COOKIE_SECRET',
 'jwt','jwt_secret','JWT_SECRET','app','app_secret','node','express','key','mysecret',
 'cann','ascend','huawei','ict','cannjudge2026','cannjudge@2026','CannJudge@2026',
 'change-me','changeme','default','development','production','test','dev',
 's3cr3t','p@ssw0rd','123456','admin','root','password','cannjudge.cn','localhost']
hits=[]
for c in cands:
    for enc in ('utf8','hex'):
        try:
            k = c.encode() if enc=='utf8' else bytes.fromhex(c)
        except Exception: continue
        mac=hmac.new(k,payload,hashlib.sha256).digest()
        if b64u(mac)==sig:
            hits.append((c,enc))
            print("HIT",repr(c),enc)
print("tested",len(cands)*2,"hits",hits)
# 同时验证：sig 是否真的是 32 字节
pad=sig+'='*(-len(sig)%4)
print("sig bytes:",len(base64.urlsafe_b64decode(pad)))
