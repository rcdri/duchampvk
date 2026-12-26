#!/system/bin/sh
# Root. Waits for the game, then records it until it exits. Read-only. record.sh <process> <max wait s> <out dir> [profile s]
D=$(dirname "$0"); mkdir -p "$3"; $D/sampler "$1" "$2" "$3" & s=$!
i=0; while [ ! -s "$3/pid" ] && kill -0 $s 2>/dev/null; do sleep 1; done
[ -s "$3/pid" ] || { echo "the game was not started"; exit 1; }
logcat -v time -s duchampvk > "$3/duchampvk.txt" & l=$!   # live: the log buffer only holds a few minutes
read pid tid < "$3/pid"; echo "recording process $pid"
simpleperf record -t $tid -e cpu-cycles -f 700 --duration ${4:-240} -o /data/local/tmp/duchampvk-perf.data >/dev/null 2>&1
wait $s; kill $l; mv /data/local/tmp/duchampvk-perf.data "$3/perf.data"; chmod -R a+rX "$3"; echo "done"
