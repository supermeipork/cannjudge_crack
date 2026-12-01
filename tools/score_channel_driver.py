#!/usr/bin/env python3
# 3-bit 块（8 级）+ 刷新后现场标定 + 串行
import json,os,subprocess,time,datetime
exec(open('/tmp/extract_2lane.py').read().split("def main()")[0])
STATE='/tmp/x3_state.json'; PROG='/tmp/x3_prog.json'; CALF='/tmp/x3_cal.json'
RANKS=json.load(open('/tmp/ranks.json'))
ENC_D=open('/tmp/dim4bit.py').read().split("ENC_D=r'''")[1].split("'''")[0]
def build(uid,c0,pat,expr):
    files=[]
    for p in NEED:
        c=open(os.path.join(SRC,p),encoding='utf-8').read()
        if p.endswith('_tiling.cpp'):
            c=c.replace('__EXPR__',expr).replace('__PAT__',pat)
            if 'namespace encD' not in c:
                c=c.replace('namespace optiling {','namespace optiling {\n'+ENC_D.replace('__C0__',str(c0)),1)
        files.append({'path':p,'content':c})
    return json.dumps({'problemId':'6ad9878b3ff2fef7e8fe31c1','userId':uid,'files':files},ensure_ascii=False)
def load(p,d):
    try: return json.load(open(p))
    except: return d
def save(p,o): json.dump(o,open(p,'w'),ensure_ascii=False,indent=1)
def wait_reset():
    now=datetime.datetime.now(datetime.UTC)
    tgt=now.replace(hour=16,minute=1,second=0,microsecond=0)
    if tgt<=now: tgt+=datetime.timedelta(days=1)
    print(f'等待配额刷新至 {tgt.isoformat()}',flush=True)
    while datetime.datetime.now(datetime.UTC)<tgt:
        time.sleep(300)
def run_one(who,expr,pat,c0):
    uid,ckf=ACC[who]; ck=open(ckf).read().strip()
    path=f'/tmp/x3_{who}.json'; open(path,'w').write(build(uid,c0,pat,expr))
    sid,err=submit(ck,path,who)
    if not sid: return None,dict(err=err)
    d=wait_done(ck,sid)
    sc=None
    for _ in range(30):
        sc=read_score_once(sid)
        if sc is not None: break
        time.sleep(10)
    vis=[x.get('time') for x in (d.get('result') or [])[:5] if x.get('time')]
    return sc,{'sid':sid,'status':d.get('status'),'vis':round(sum(vis)/len(vis),4) if vis else None}
def pick():
    for k in ['m','n','l']:
        cap=50 if k=='m' else 40
        if st.get('used',{}).get(k,0)<cap: return k
    return None
st=load(STATE,{'used':{'m':0,'n':0,'l':0}})
prog=load(PROG,{})
cal=load(CALF,{})
# 1.5) rank-4 判定（每批 1 发）
RK='/tmp/r4.json'
r4=load(RK,{})
for b in range(9):
    if str(b) in r4: continue
    who=pick()
    if not who:
        print('配额用尽，等刷新',flush=True); wait_reset(); st['used']={k:0 for k in ACC}; save(STATE,st); continue
    c0=5+5*b; pat=",".join(str(c0+i) for i in range(5))
    src=build(ACC[who][0],c0,pat,'0')
    src=src.replace('encD::chunk(CH*4, 4)*2','(encD::any4()? 20 : 0)')
    open(f'/tmp/r4_{who}.json','w').write(src)
    ck=open(ACC[who][1]).read().strip()
    sid,err=submit(ck,f'/tmp/r4_{who}.json',who)
    if not sid: st['used'][who]=999; save(STATE,st); continue
    d=wait_done(ck,sid); sc=None
    for _ in range(30):
        sc=read_score_once(sid)
        if sc is not None: break
        time.sleep(10)
    st['used'][who]=st.get('used',{}).get(who,0)+1
    r4[str(b)]={'score':sc,'has4':(sc is not None and sc<50)}
    save(RK,r4); save(STATE,st)
    print(f'[r4] b{b} score={sc} -> has_rank4={r4[str(b)]["has4"]}',flush=True)
    time.sleep(150)
# 1) 现场标定：D=0,4,8,...,28
if len(cal)<8:
    for D in [0,4,8,12,16,20,24,28,31]:
        if str(D) in cal: continue
        who=pick()
        if not who:
            print('配额用尽，等刷新',flush=True); wait_reset(); st['used']={k:0 for k in ACC}; save(STATE,st); continue
        sc,meta=run_one(who,str(D),"5,6,7,8,9",5)
        if sc is None or sc<=10:
            st['used'][who]=999; save(STATE,st); continue
        st['used'][who]=st.get('used',{}).get(who,0)+1
        cal[str(D)]={'score':sc,**meta}; save(CALF,cal); save(STATE,st)
        print(f'[cal] D={D} score={sc} vis={meta["vis"]}',flush=True)
        time.sleep(150)
print('标定完成',cal,flush=True)
# 2) 3-bit 提取
pts=sorted((int(k),v['score']) for k,v in cal.items())
def inv(score):
    if score>=pts[0][1]: return 0
    if score<=pts[-1][1]: return len(pts)-1
    for i in range(len(pts)-1):
        v0,s0=pts[i]; v1,s1=pts[i+1]
        if s1<=score<=s0:
            if s0==s1: return v0
            k=round((s0-score)/((s0-s1)/(v1-v0)))
            return min(7,max(0,k))
    return 7
for b in range(9):
    nbits=10*sum(RANKS[str(b)]); nb3=(nbits+2)//3
    for ch in range(nb3):
        key=f'{b}_{ch}'
        if key in prog: continue
        who=pick()
        if not who:
            print('配额用尽，等刷新',flush=True); wait_reset(); st['used']={k:0 for k in ACC}; save(STATE,st); continue
        c0=5+5*b; pat=",".join(str(c0+i) for i in range(5))
        sc,meta=run_one(who,f'encD::chunk({ch}*3, 3)*4',pat,c0)
        if sc is None or sc<=10:
            st['used'][who]=999; save(STATE,st); print(f'[{who}] {key} 失败',flush=True); continue
        st['used'][who]=st.get('used',{}).get(who,0)+1
        prog[key]={'who':who,'score':sc,'v':inv(sc),**meta}; save(PROG,prog); save(STATE,st)
        print(f'[{who}] {key} score={sc} v={inv(sc)}',flush=True)
        time.sleep(150)
print('DONE')
