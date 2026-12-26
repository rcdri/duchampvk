#!/system/bin/sh
# Root. Waits for the game, then records it until it exits. Read-only. record.sh <process> <max wait s> <out dir> [profile s, 0: none]
D=$(dirname "$0"); mkdir -p "$3"; $D/sampler "$1" "$2" "$3" & s=$!
i=0; while [ ! -s "$3/pid" ] && kill -0 $s 2>/dev/null; do sleep 1; done
[ -s "$3/pid" ] || { echo "the game was not started"; exit 1; }
logcat -v time -s duchampvk > "$3/duchampvk.txt" & l=$!   # live: the log buffer only holds a few minutes
read pid tid < "$3/pid"; echo "recording process $pid"
# Once per second: memory, how long everything was stalled on it, and where the two important threads are waiting.
where_is() { [ -n "$1" ] || { echo "-"; return; }; read a < /proc/$pid/task/$1/wchan 2>/dev/null; st=$(sed 's/.*) //; s/ .*//' /proc/$pid/task/$1/stat 2>/dev/null); echo "${st:-?}:${a:-0}"; }
memory() {
  sv=
  while [ -d /proc/$pid ]; do
    [ -n "$sv" ] && [ -d /proc/$pid/task/$sv ] || sv=$(grep -l "^Server thread" /proc/$pid/task/*/comm 2>/dev/null | head -1 | cut -d/ -f5)
    echo "$(date +%T) $(awk '/MemAvailable/{a=$2} /SwapFree/{f=$2} END{printf "available %d MB, swap free %d MB", a/1024, f/1024}' /proc/meminfo), $(awk '/VmRSS/{r=$2} /VmSwap/{w=$2} END{printf "game %d MB + %d MB swapped", r/1024, w/1024}' /proc/$pid/status), stalled $(sed -n 's/^full avg10=\([0-9.]*\).*/\1/p' /proc/pressure/memory)%, render $(where_is $tid), server $(where_is $sv)"
    sleep 1
  done
}
memory > "$3/memory.txt" 2>/dev/null & m=$!
if [ "${4:-240}" != 0 ]; then simpleperf record -t $tid -e cpu-cycles -f 700 --duration ${4:-240} -o /data/local/tmp/duchampvk-perf.data >/dev/null 2>&1; mv /data/local/tmp/duchampvk-perf.data "$3/perf.data"; fi
wait $s; kill $l $m 2>/dev/null; chmod -R a+rX "$3"; echo "done"
