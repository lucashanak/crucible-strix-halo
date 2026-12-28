#!/bin/bash
# split_fn_sched.sh: the two GPU windows for sched=N (gathered bursts and short follow-ups, engine/split/plan.h).
# Run it on the GPU machine through /opt/split-tools/q.sh, which holds gpu.lock. Each window ends itself after 9.5 minutes.
#
#   /opt/split-tools/q.sh burst-exact 'bash TREE/src/tools/split_fn_sched.sh exact TREE'
#       Full model, hashes on. The prompts one by one with today's setting, then the commands of sched=3.
#       About 6 min [estimate]: two loads of 95 to 111 s [measured], the rest is short.
#       KEYS=queues=own,wide=1 puts more keys before sched=3, to check the setting that is meant for use.
#   /opt/split-tools/q.sh burst-speed 'bash TREE/src/tools/split_fn_sched.sh speed TREE'
#       The server today and with sched=2: bursts of eight, then short follow-ups behind long prompts. About 8 min [estimate].
#   QUEUE_FIX=queues=own or QUEUE_FIX=env: `speed` compares sched=0 and sched=3, both with that queue fix
#       (env: GPU_MAX_HW_QUEUES=8). Without a confirmed fix the gather makes the median first token worse, so the script
#       never starts it without QUEUE_FIX.
#
# TREE has src (this repository), build (CMake targets crucible and crucible_plugin), and run (server and plugin).
# Exit status 0 only when the checks pass and the new path was really used (lines USED and PROVED).
set -u
WHAT=${1:-} T=${2:-}
LOCKS=${SPLIT_FN_LOCKS:-/run/lock} SYS=${SPLIT_FN_SYS:-/sys/class/drm} PVE=${SPLIT_FN_PVE:-root@gpu-host}
CKPT=${SPLIT_FN_CKPT:-/models/swift-flash-next} IDS=${SPLIT_FN_IDS:-/models/split/fn/ids}
WAITFREE=${SPLIT_FN_WAITFREE:-/opt/split-tools/waitfree.sh} PORT=${SPLIT_FN_PORT:-18148}
CLIENT=${SPLIT_FN_PYTHON:-/opt/speedtest/.venv/bin/python}
MODEL=swift-flash-next FLOOR=9 # GiB of free host memory
die() { echo "SCHED FAIL $*"; exit 1; }
if [[ ! $WHAT =~ ^(exact|speed)$ || ! -d $T/src ]]; then
  sed -n '2,19s/^# \{0,1\}//p' "$0"
  exit 2
fi
if [ -z "${SPLIT_SCHED_INNER:-}" ]; then
  SPLIT_SCHED_INNER=1 timeout -k 40 570 bash "$0" "$@"
  rc=$?
  echo "SCHED END $WHAT rc=$rc"
  exit $rc
fi

flock -n "$LOCKS/gpu.lock" true && die "nobody holds gpu.lock: start it through q.sh"
exec 8>"$LOCKS/build.lock"
flock -w 60 8 || die "build.lock is taken"
TOOL="$T/src/tools/split_fn_sched.py" OUT=$T/runs/$WHAT-$(date +%m%d-%H%M%S) PID="" WATCH="" XTX=""
mkdir -p "$OUT" || die "no $OUT"

children() { local c; for c in $(pgrep -P "$1"); do children "$c"; echo "$c"; done; }
stop() { # ends the process of this window and its children, by their IDs
  local all end=$((SECONDS + 20))
  [ -n "$PID" ] || return 0
  all="$(children "$PID") $PID"
  kill -TERM "$PID" 2>/dev/null
  while kill -0 "$PID" 2>/dev/null && ((SECONDS < end)); do sleep .25; done
  # shellcheck disable=SC2086
  kill -KILL $all 2>/dev/null
  wait "$PID" 2>/dev/null
  PID=""
}
back() {
  trap '' INT TERM HUP
  stop
  # shellcheck disable=SC2046
  [ -z "$WATCH" ] || kill $(children "$WATCH") "$WATCH" 2>/dev/null
  [ -z "$XTX" ] || systemctl start card-models
  echo "card-models $(systemctl is-active card-models), $(date +%T)"
}
trap back EXIT
trap 'exit 143' INT TERM HUP

card=$(grep -l 0x744c "$SYS"/card[0-9]/device/device | head -n 1)
card=${card%/device}
[ -n "$card" ] || die "no RX 7900 XTX"
offset=$(awk '$1 == "OD_VDDGFX_OFFSET:" { getline; print $1; exit }' "$card/pp_od_clk_voltage")
[ "$offset" = 0mV ] || die "the undervolt of the card is '$offset', not 0mV"
XTX=1
curl -s -m 60 -X POST localhost:8081/api/models/unload >/dev/null
systemctl stop card-models
bash "$WAITFREE" || die "the devices are not free"
export XDG_CACHE_HOME=$HOME/.cache
unset ROCR_VISIBLE_DEVICES HIP_VISIBLE_DEVICES

# The container does not see the free memory of its host. Without a reading for 15 s the window ends too.
main=$$
{
  ssh -o BatchMode=yes -o ConnectTimeout=8 "$PVE" 'while sleep 1; do awk "/^MemAvailable/{print int(\$2 / 1048576)}" /proc/meminfo; done' </dev/null |
    {
      while read -r -t 15 free && ((free >= FLOOR)); do last=$free; done
      echo "SCHED memory watch: ${free:-no reading}, before ${last:-nothing} GiB free on the host, the window ends"
    }
  pid=$(cat "$OUT/pid" 2>/dev/null)
  # shellcheck disable=SC2046
  [ -z "$pid" ] || kill -KILL $(children "$pid") "$pid" 2>/dev/null
  kill -TERM "$main"
} 8>&- &
WATCH=$!

run() { # COMMAND...: in the background, so that the watch and the traps know its ID
  "$@" 8>&- &
  PID=$!
  echo "$PID" > "$OUT/pid"
  wait "$PID"
  local rc=$?
  PID=""
  : > "$OUT/pid"
  return $rc
}

if [ "$WHAT" = exact ]; then
  [ -x "$T/build/bin/crucible" ] || die "no engine $T/build/bin/crucible"
  new=1,${KEYS:+$KEYS,}sched=3
  for leg in 1 "$new"; do
    run python3 -I "$TOOL" exact "$OUT/${leg//,/-}" --split "$leg" --bin "$T/build/bin/crucible" --ckpt "$CKPT" --ids "$IDS" \
      > "$OUT/leg.log" 2>&1
    rc=$?
    cat "$OUT/leg.log"
    [ $rc = 0 ] || die "$leg"
  done
  [ "$(grep -c '^USED' "$OUT/leg.log")" = 3 ] || die "the new commands were not used"
  python3 -I "$TOOL" compare "$OUT/1" "$OUT/${new//,/-}" || die "the bits differ"
  echo "SCHED OK exact, $SECONDS s, $OUT"
  exit 0
fi

[ -x "$T/run/crucible" ] || die "no server $T/run/crucible"
split=1,chunks=3 legs="0 2" extra=()
case ${QUEUE_FIX:-} in
  "") ;;
  env) legs="0 3" extra=(GPU_MAX_HW_QUEUES=8) ;;
  queues=own) legs="0 3" split=$split,queues=own ;;
  *) die "QUEUE_FIX is env or queues=own" ;;
esac
bad=0
for sched in $legs; do
  log=$OUT/sched$sched.srv.log t0=$SECONDS
  env HIP_VISIBLE_DEVICES=1,0 "CRUCIBLE_SPLIT=$split,sched=$sched" ${extra[@]+"${extra[@]}"} CRUCIBLE_PLE_HOST=1 \
    CRUCIBLE_PLE_FETCH=1 CRUCIBLE_COMPACT_STATE=1 CRUCIBLE_DRAFT_HEAD=q2 CRUCIBLE_DRAFT_CHAIN=hc8 \
    "$T/run/crucible" serve --host 127.0.0.1 --port "$PORT" --model-name $MODEL --ctx 262144 --streams 8 --prefill 4096 \
    --prefill-interleave 5 --kv-cache-dtype q8 --default-thinking on --no-vision --no-update-check --log-engine-errors "$CKPT" \
    > "$log" 2>&1 </dev/null 8>&- &
  PID=$!
  echo "$PID" > "$OUT/pid"
  until curl -sf -m 3 "127.0.0.1:$PORT/v1/models" >/dev/null; do
    kill -0 "$PID" 2>/dev/null || { tail -n 12 "$log" | cut -c1-500; die "the server with sched=$sched ended"; }
    ((SECONDS - t0 < 180)) || die "no server after 180 s"
    sleep 1
  done
  echo "== sched=$sched ready after $((SECONDS - t0)) s, $split ${extra[*]:-}"
  # shellcheck disable=SC2086
  timeout 170 "$CLIENT" "$TOOL" speed "$OUT/sched$sched.json" --port "$PORT" --model $MODEL ${SPLIT_FN_SPEED_ARGS:-} || bad=1
  python3 -I "$TOOL" proof "$log" --sched "$sched" || bad=1
  grep -hiE "error|out of memory|refused" "$log" | head -n 5 | cut -c1-300
  stop
  : > "$OUT/pid"
  sleep 4
done
((bad)) && die "speed, $OUT"
echo "SCHED OK speed, $SECONDS s, $OUT"
