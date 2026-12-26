#!/data/data/com.termux/files/usr/bin/bash
# Interleaved comparison at a locked GPU clock (inside the thermal ceiling). Restores the clock setting on exit.
#   compare.sh <opp index> <rounds> <seconds> [passes] [copies] -- name=ENV,ENV:driver.so ...
set -u; cd "$(dirname "$0")/../out"
opp=$1 rounds=$2 secs=$3; shift 3; extra=(); while [ "$1" != -- ]; do extra+=("$1"); shift; done; shift
N=/proc/gpufreqv2/fix_target_opp_index
trap 'su -c "echo -1 > $N; cat $N"' EXIT
su -c "echo $opp > $N"; tmp=$(mktemp)
for r in $(seq $rounds); do for c in "$@"; do
  name=${c%%=*} rest=${c#*=}; env_=${rest%:*} so=${rest##*:}
  line=$(env ${env_//,/ } timeout 30 ./bench "$so" "$secs" ${extra[@]+"${extra[@]}"} 2>&1 | tail -1); echo "$name|$line" >> $tmp
done; done
su -c 'grep -E "GPU   REALOPP|Ceiling" /proc/gpufreqv2/gpufreq_status'
python -I - $tmp <<'P'
import sys,re,statistics as s
d={}
for l in open(sys.argv[1]):
    n,t=l.rstrip('\n').split('|',1); m=re.match(r'quiet ([\d.]+) p50 ([\d.]+) p95 ([\d.]+) p99 ([\d.]+) .*image (\w+)',t)
    d.setdefault(n,[]).append((*map(float,m.groups()[:4]),m[5]) if m else t)
for n,v in d.items():
    ok=[x for x in v if isinstance(x,tuple)]; bad=[x for x in v if not isinstance(x,tuple)]
    if ok: print(f"{n:22s} quiet {s.median(x[0] for x in ok):7.3f} ({min(x[0] for x in ok):.2f}-{max(x[0] for x in ok):.2f})  p50 {s.median(x[1] for x in ok):7.3f}  p95 {s.median(x[2] for x in ok):7.3f}  p99 {s.median(x[3] for x in ok):7.3f} ms  images {sorted({x[4] for x in ok})}")
    for b in bad: print(n,'FAILED:',b[:200])
P
rm -f $tmp
