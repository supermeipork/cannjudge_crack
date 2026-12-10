#!/bin/bash
IF=/tmp/rot_idx; [ -f $IF ] || echo 0 > $IF
pick() { local i=$(cat $IF); local w; case $((i % 3)) in 0) w=m;; 1) w=n;; 2) w=l;; esac; echo $((i+1)) > $IF; echo $w; }
run_one() {
  B=$1; CH=$2
  python3 -c "
import json,sys
try: d=json.load(open('/tmp/dim_vals.json'))
except: d={}
sys.exit(0 if d.get('${B}_${CH}',{}).get('v') is not None else 1)"
  if [ $? -eq 0 ]; then return; fi
  WHO=$(pick)
  timeout 500 python3 /tmp/dim2b.py $B $CH $WHO 2>&1 | grep -E "score=|失败|quota|warn" | tail -2
}
do_batch() {
  B=$1; N=$2
  for CH in $(seq 0 $((N-1))); do run_one $B $CH; done
  echo "B${B}_DONE"
}
do_batch 6 28
do_batch 1 16
do_batch 7 35
do_batch 2 45
do_batch 3 48
do_batch 8 44
do_batch 4 48
do_batch 5 60
echo ROT_DONE
