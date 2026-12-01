#!/usr/bin/env python3
# 3-bit 方案解码器：读 x3_cal.json（现场标定）+ x3_prog.json（块值）
import json,os
RANKS=json.load(open('/tmp/ranks.json'))
CAL=json.load(open('/tmp/x3_cal.json')) if os.path.exists('/tmp/x3_cal.json') else {}
PROG=json.load(open('/tmp/x3_prog.json')) if os.path.exists('/tmp/x3_prog.json') else {}
if not CAL:
    print('尚无现场标定数据'); raise SystemExit
pts=sorted((int(k),v['score'],v.get('vis')) for k,v in CAL.items())
print('现场标定:',[(d,s,v) for d,s,v in pts])
def inv(score,vis=None):
    # 若该块记录了 vis，用最近 vis 的标定点做平移校正
    off=0.0
    if vis:
        cand=[p for p in pts if p[2]]
        if cand:
            near=min(cand,key=lambda p:abs(p[2]-vis))
            base0=[p for p in pts if p[0]==0][0][1]
            off=base0-near[1]
    s=score+off
    if s>=pts[0][1]: return 0
    if s<=pts[-1][1]: return len(pts)-1
    for i in range(len(pts)-1):
        d0,s0,_=pts[i]; d1,s1,_=pts[i+1]
        if s1<=s<=s0:
            if s0==s1: return i
            lvl=round((s0-s)/((s0-s1)/(d1-d0)))
            return min(len(pts)-1,max(0,lvl))
    return len(pts)-1
done=0
for b in range(9):
    nbits=10*sum(RANKS[str(b)]); nchunks=(nbits+2)//3
    vals=[]
    for ch in range(nchunks):
        e=PROG.get(f'{b}_{ch}')
        vals.append((e.get('score'),e.get('vis')) if e else None)
    if any(v is None for v in vals):
        print(f'批{b}: 未完成 {sum(1 for v in vals if v)}/{nchunks}'); continue
    bits=''.join(f'{inv(s,v):03b}' for s,v in vals)
    dims=[int(bits[i:i+10],2) for i in range(0,nbits//10*10,10)]
    shapes=[];k=0
    for r in RANKS[str(b)]:
        shapes.append(dims[k:k+r]); k+=r
    print(f'批{b} (case {5+5*b}..{9+5*b}):')
    for j,(r,sh) in enumerate(zip(RANKS[str(b)],shapes)):
        print(f'  case{5+5*b+j}: rank={r} shape={tuple(sh)}')
    done+=1
print(f'完成 {done}/9 批')
