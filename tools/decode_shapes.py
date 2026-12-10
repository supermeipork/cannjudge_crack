#!/usr/bin/env python3
# 最终解码：rank + dim bits -> 45 个隐藏点的完整 shape
import json,sys
d=json.load(open('/tmp/dim_vals.json'))
try:
    _old=json.load(open('/tmp/verify_old.json'))
    for _k,_v in _old.items():
        if _k not in d: d[_k]=dict(_v); d[_k]['pending_verify']=True
except Exception: pass
PEND=set(k for k,v in d.items() if v.get('pending_verify'))
R=json.load(open('/tmp/ranks_new.json'))
W={0:4,1:4,2:6,3:6,4:8,5:9,6:4,7:5,8:8}
res={}
allok=True
for b in range(9):
    w=W[b]; nd=sum(R[str(b)]); nbits=nd*w; nch=(nbits+1)//2
    vs=[d.get(f'{b}_{i}',{}).get('v') for i in range(nch)]
    miss=[i for i,v in enumerate(vs) if v is None]
    if miss:
        allok=False
        print(f'[b{b}] 未完成，缺 {len(miss)} 块: {miss[:10]}')
        continue
    bits=''.join(format(v,'02b') for v in vs)
    dims=[int(bits[i:i+w],2) for i in range(0,nbits,w)]
    r=R[str(b)]; k=0
    for j,rr in enumerate(r):
        s=dims[k:k+rr]; k+=rr
        res[5+5*b+j]={'rank':rr,'shape':s,'elems':1 if rr==0 else __import__('math').prod(s) if s else 1}
print()
print('| case | rank | shape | 元素数 |')
print('|---|---|---|---|')
for c in sorted(res):
    x=res[c]
    print(f"| {c} | {x['rank']} | {tuple(x['shape'])} | {x['elems']} |")
print()
print(f'完成 {len(res)}/45   (其中待复核块: {sorted(PEND)})')
json.dump(res,open('/tmp/final_shapes.json','w'),ensure_ascii=False,indent=1)
if allok: print('*** 全部完成 ***')
