#!/bin/bash
# split_fn_wide.sh: the GPU windows for queues=own and wide=1 (engine/split/plan.h). Each window ends itself after 9.5 min.
# Run it on the GPU machine through /opt/split-tools/q.sh, which holds gpu.lock. Nothing here queues or starts a window.
#
#   /opt/split-tools/q.sh wide-queue 'bash TREE/src/tools/split_fn_wide.sh queue TREE today own'     about 6 min [estimate]
#   /opt/split-tools/q.sh wide-copies 'bash TREE/src/tools/split_fn_wide.sh copies TREE'            about 5 min [estimate]
#       Do the bulk streams `out` and `back` get one copy engine in every slow launch, and does copies=own end that?
#       Each leg is one server start with one 70K prompt.
#   /opt/split-tools/q.sh wide-queue2 'bash TREE/src/tools/split_fn_wide.sh queue TREE env'          about 4 min [estimate]
#       Does a hardware queue of its own end the slow prompt launches? Each leg is one server start with one 105K prompt
#       and eight prompts at once. today: chunks=3. own: with queues=own. env: with GPU_MAX_HW_QUEUES=8 and no key. The
#       three legs do not fit in one window: a start takes 95 to 111 s [measured on Dec 27]. All legs of one build share
#       a folder, and the verdict compares each with today. GO: no launch of 12,288 rows above 4.5 s.
#   /opt/split-tools/q.sh wide-exact 'bash TREE/src/tools/split_fn_wide.sh exact TREE'               about 6 min [estimate]
#       Full model, hashes on: prompts one by one with today's setting, then lane batches and wide launches beside
#       decoders with queues=own,wide=1, and the next turn after each.
#   /opt/split-tools/q.sh wide-against 'bash TREE/src/tools/split_fn_wide.sh against TREE 1,KEYS REFERENCE'   about 3 min [estimate]
#       One leg of `exact` with KEYS against the folder of a finished one, e.g. RUNS/exact-*/1 of an older build with
#       today's setting: tokens, row hashes and chunk hashes. Only for builds with the same kernels.
#   /opt/split-tools/q.sh wide-speed 'bash TREE/src/tools/split_fn_wide.sh speed TREE'               about 6 min [estimate]
#       A 30K prompt beside four users, without and with wide=1: first token and the longest pause of a user.
#   /opt/split-tools/q.sh wide-sched 'bash TREE/src/tools/split_fn_wide.sh sched TREE 1 2 3'         about 8 min [estimate]
#       Eight prompts at once with sched=1, 2 and 3. Needs a build that also has the burst package (branch split/burst).
#   /opt/split-tools/q.sh NAME 'SPLIT_FN_LIMIT=1500 bash TREE/src/tools/split_fn_wide.sh mu TREE base+ new+'   about 20 min [estimate]
#   /opt/split-tools/q.sh NAME 'bash TREE/src/tools/split_fn_wide.sh mu TREE base2 new2'                      about 8 min [estimate]
#       The prompts of the speed test (mb.py: one user, then eight twice) without and with the keys NEW
#       (default queues=own,wide=1,sched=3). A leg with + also runs four conversations of 105K to 120K tokens (stress.py)
#       and one of about 250K (long.py). Leg names: base or new, a digit, then +. All legs of one build and one NEW share
#       a folder, and the verdict takes the mean of each side. Use both windows: two runs of eight can differ by 15 %.
#       SPLIT_FN_BASELINE=DIR: `mu TREE new+` alone, against an older leg base (base.json, base.srv.log, base.txt) in DIR.
#   BASE=queues=own puts more keys into every leg of speed, sched and mu, for the case that `queue` says GO.
#
# TREE has src (this repository), build (CMake targets crucible and crucible_plugin) and run (the server and
# libcrucible_flashnext.so of that build). The undervolt of the card must be 0 mV: a lower one gives wrong sums without
# an error. Exit status 0 only when the checks pass and the server log proves that the new path ran.
set -u
WHAT=${1:-} T=${2:-}
LOCKS=${SPLIT_FN_LOCKS:-/run/lock} SYS=${SPLIT_FN_SYS:-/sys/class/drm} PVE=${SPLIT_FN_PVE:-root@gpu-host}
CKPT=${SPLIT_FN_CKPT:-/models/swift-flash-next} IDS=${SPLIT_FN_IDS:-/models/split/fn/ids}
PROMPTS=${SPLIT_FN_PROMPTS:-/opt/split-tools/prompts} WAITFREE=${SPLIT_FN_WAITFREE:-/opt/split-tools/waitfree.sh}
MU=${SPLIT_FN_MU:-/opt/split-tools/mu} CRS=${SPLIT_FN_CRS:-/opt/split-tools/crs} CLIENT=${SPLIT_FN_PYTHON:-/opt/speedtest/.venv/bin/python}
PORT=${SPLIT_FN_PORT:-18149} MODEL=swift-flash-next
PAUSE=${SPLIT_FN_PAUSE:-4} LIMIT=${SPLIT_FN_LIMIT:-570} # s between two starts; s of a window
FLOOR=9 LEG=165 # GiB of free host memory; s that a leg needs at least
die() { echo "WIDE FAIL $*"; exit 1; }
if [[ ! $WHAT =~ ^(queue|copies|exact|against|speed|sched|mu)$ || ! -d $T/src ]]; then
  sed -n '2,35s/^# \{0,1\}//p' "$0"
  exit 2
fi
if [ -z "${SPLIT_WIDE_INNER:-}" ]; then
  SPLIT_WIDE_INNER=1 timeout -k 40 "$LIMIT" bash "$0" "$@"
  rc=$?
  echo "WIDE END $WHAT rc=$rc"
  exit $rc
fi
shift 2
case $WHAT in
  queue) (($#)) || set -- today own ;;
  copies) (($#)) || set -- today copies ;;
  sched) (($#)) || set -- 1 2 3 ;;
  mu) (($#)) || set -- base new ;;
  against)
    KEYS=${1:-} REFERENCE=${2:-}
    [[ $# = 2 && $KEYS =~ ^1,[a-z0-9=,]+$ ]] || die "against needs 1,KEYS and REFERENCE"
    for f in result.json rows.check; do [ -s "$REFERENCE/$f" ] || die "no $REFERENCE/$f"; done
    set --
    ;;
  *) (($# == 0)) || die "$WHAT takes no legs" ;;
esac
for leg in "$@"; do
  case $WHAT:$leg in
    queue:today | queue:own | queue:env | copies:today | copies:copies | sched:[123]) ;;
    mu:base | mu:new | mu:base[2-9] | mu:new[2-9] | mu:base+ | mu:new+ | mu:base[2-9]+ | mu:new[2-9]+) ;;
    *) die "no leg $leg in $WHAT" ;;
  esac
done

flock -n "$LOCKS/gpu.lock" true && die "nobody holds gpu.lock: start it through q.sh"
exec 8>"$LOCKS/build.lock"
flock -w 60 8 || die "build.lock is taken"
BASELINE=${SPLIT_FN_BASELINE:-}
for f in ${BASELINE:+json srv.log txt}; do [ -s "$BASELINE/base.$f" ] || die "no $BASELINE/base.$f"; done
TOOL="$T/src/tools/split_fn_wide.py" PID="" WATCH="" SAMPLER="" XTX=""
if [[ $WHAT = exact || $WHAT = against ]]; then
  [ -x "$T/build/bin/crucible" ] || die "no engine $T/build/bin/crucible"
else
  [ -x "$T/run/crucible" ] || die "no server $T/run/crucible"
fi
NEW=${NEW:-queues=own,wide=1,sched=3}
if [ "$WHAT" = sched ] || [[ $WHAT = mu && $NEW = *sched=* ]]; then
  grep -qa ",sched=N" "$T"/run/lib*flashnext.so || die "this build has no sched=N: merge the burst package first"
fi
OUT=$T/runs/$WHAT-$(date +%m%d-%H%M%S)
build() { cat "$T"/run/crucible "$T"/run/lib*flashnext.so | sha256sum | cut -c1-10; }
[ "$WHAT" = queue ] && OUT=$T/runs/queue-$(build)
[ "$WHAT" = copies ] && LEG=130
[ "$WHAT" = mu ] && OUT=$T/runs/mu-$(build)-${BASE:+$BASE-}$NEW
mkdir -p "$OUT" || die "no $OUT"

children() { local c; for c in $(pgrep -P "$1"); do children "$c"; echo "$c"; done; }
stop() { # ends the process of this window and its children, by their IDs
  local all end=$((SECONDS + 20))
  # shellcheck disable=SC2046
  [ -z "$SAMPLER" ] || kill $(children "$SAMPLER") "$SAMPLER" 2>/dev/null
  SAMPLER=""
  [ -n "$PID" ] || return 0
  all="$(children "$PID") $PID"
  kill -TERM "$PID" 2>/dev/null
  while kill -0 "$PID" 2>/dev/null && ((SECONDS < end)); do sleep .25; done
  # shellcheck disable=SC2086
  kill -KILL $all 2>/dev/null
  wait "$PID" 2>/dev/null
  PID=""
  : > "$OUT/pid"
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
unset ROCR_VISIBLE_DEVICES HIP_VISIBLE_DEVICES GPU_MAX_HW_QUEUES

# The container does not see the free memory of its host. Without a reading for 15 s the window ends too.
main=$$
: > "$OUT/pid"
{
  ssh -o BatchMode=yes -o ConnectTimeout=8 "$PVE" 'while sleep 1; do awk "/^MemAvailable/{print int(\$2 / 1048576)}" /proc/meminfo; done' </dev/null |
    {
      while read -r -t 15 free && ((free >= FLOOR)); do last=$free; done
      echo "WIDE memory watch: ${free:-no reading}, before ${last:-nothing} GiB free on the host, the window ends"
    }
  pid=$(cat "$OUT/pid" 2>/dev/null)
  # shellcheck disable=SC2046
  [ -z "$pid" ] || kill -KILL $(children "$pid") "$pid" 2>/dev/null
  kill -TERM "$main"
} 8>&- &
WATCH=$!

if [[ $WHAT = exact || $WHAT = against ]]; then
  legs=(1 1,queues=own,wide=1)
  [ "$WHAT" = exact ] || legs=("$KEYS")
  for keys in "${legs[@]}"; do
    python3 -I "$TOOL" exact "$OUT/${keys//,/-}" --split "$keys" --bin "$T/build/bin/crucible" --ckpt "$CKPT" --ids "$IDS" \
      > "$OUT/leg.log" 2>&1 8>&- &
    PID=$!
    echo "$PID" > "$OUT/pid"
    wait "$PID"
    rc=$?
    PID=""
    : > "$OUT/pid"
    cat "$OUT/leg.log"
    [ $rc = 0 ] || die "$keys"
    [ "$(grep -c '^USED' "$OUT/leg.log")" = 2 ] || die "$keys did not show its launches"
  done
  if [ "$WHAT" = against ]; then
    python3 -I "$TOOL" compare "$REFERENCE" "$OUT/${KEYS//,/-}" || die "the bits differ"
    echo "WIDE OK against, $SECONDS s, $OUT"
    exit 0
  fi
  python3 -I "$TOOL" compare "$OUT/1" "$OUT/1-queues=own-wide=1" || die "the bits differ"
  echo "== decode passes by row count, for information"
  python3 -I "$T/src/tools/split_fn_trace.py" "$OUT/1/trace.txt"
  echo "WIDE OK exact, $SECONDS s, $OUT"
  exit 0
fi

serve() { # LEG SPLIT [NAME=VALUE...]: one server start, ready to use
  local leg=$1 split=$2 log=$OUT/$1.srv.log t0=$SECONDS most=0 now p
  shift 2
  env HIP_VISIBLE_DEVICES=1,0 "CRUCIBLE_SPLIT=$split" "$@" CRUCIBLE_PLE_HOST=1 CRUCIBLE_PLE_FETCH=1 CRUCIBLE_COMPACT_STATE=1 \
    CRUCIBLE_DRAFT_HEAD=q2 CRUCIBLE_DRAFT_CHAIN=hc8 "$T/run/crucible" serve --host 127.0.0.1 --port "$PORT" \
    --model-name $MODEL --ctx 262144 --streams 8 --prefill 4096 --prefill-interleave 5 --kv-cache-dtype q8 \
    --default-thinking on --no-vision --no-update-check --log-engine-errors "$CKPT" > "$log" 2>&1 </dev/null 8>&- &
  PID=$!
  echo "$PID" > "$OUT/pid"
  until curl -sf -m 3 "127.0.0.1:$PORT/v1/models" >/dev/null; do
    kill -0 "$PID" 2>/dev/null || { tail -n 12 "$log" | cut -c1-500; die "the server of leg $leg ended"; }
    ((SECONDS - t0 < 180)) || die "no server after 180 s"
    sleep 1
  done
  for p in $(children "$PID") "$PID"; do tr '\0' '\n' < "/proc/$p/environ" | grep -E '^(GPU_MAX_HW|CRUCIBLE_SPLIT=)'; done \
    > "$OUT/$leg.env" 2>/dev/null
  while :; do
    now=$(cat "$card/mem_info_vram_used")
    ((now > most)) && { most=$now; echo $((most >> 20)) > "$OUT/$leg.vram"; }
    sleep .5
  done 8>&- &
  SAMPLER=$!
  echo "== $leg ready after $((SECONDS - t0)) s, CRUCIBLE_SPLIT=$split $*"
  grep -h "split K/V pool" "$log" | cut -c1-250
}
client() { # COMMAND LEG
  timeout 200 python3 -I "$TOOL" "$1" "$OUT/$2.json" --port "$PORT" --model $MODEL --prompts "$PROMPTS"
  local rc=$?
  grep -hiE "error|out of memory|refused" "$OUT/$2.srv.log" | head -n 5 | cut -c1-300
  echo "   card memory at most $(cat "$OUT/$2.vram") MiB"
  return $rc
}
mu() { # LEG [+]: every client must end with its OK line. The file of numbers appears only then.
  local leg=$1 rc=0 text=$OUT/$1.txt
  timeout 260 "$CLIENT" "$MU/mb.py" "$PORT" $MODEL "$OUT/$leg.part" > "$text" 2>&1 && grep -q '^MB-DONE' "$text" || rc=1
  if [ -n "$2" ]; then
    timeout 400 python3 "$CRS/stress.py" "$PORT" $MODEL 370000 >> "$text" 2>&1
    grep -q '^STRESS-OK' "$text" || rc=1
    timeout 240 python3 "$MU/long.py" "$PORT" $MODEL >> "$text" 2>&1
    grep -q '^LONG-OK' "$text" || rc=1
  fi
  cut -c1-230 "$text"
  kill -0 "$PID" 2>/dev/null || { echo "the server ended"; rc=1; }
  grep -hiE "error|out of memory|refused" "$OUT/$leg.srv.log" | head -n 5 | cut -c1-300
  echo "   card memory at most $(cat "$OUT/$leg.vram") MiB"
  [ $rc = 0 ] && mv "$OUT/$leg.part" "$OUT/$leg.json"
  return $rc
}
room() { ((LIMIT - SECONDS > LEG)) || die "no time left for leg $1"; }

common=1,chunks=3${BASE:+,$BASE} bad=0
case $WHAT in
  queue)
    for leg in "$@"; do
      room "$leg"
      case $leg in
        today) serve today 1,chunks=3 ;;
        own) serve own 1,chunks=3,queues=own ;;
        env) serve env 1,chunks=3 GPU_MAX_HW_QUEUES=8 ;;
      esac
      client queue "$leg" || die "leg $leg"
      stop
      sleep "$PAUSE"
    done
    python3 -I "$TOOL" queue-verdict "$OUT" || bad=1
    ;;
  copies)
    # HIP names the copy engine of each stream at log level 3, class COPY (0x100): two or three lines a launch.
    for leg in "$@"; do
      room "$leg"
      keys=1,chunks=3
      [ "$leg" = copies ] && keys=$keys,copies=own
      serve "$leg" "$keys" AMD_LOG_LEVEL=3 AMD_LOG_MASK=0x100
      client copies "$leg" || die "leg $leg"
      stop
      sleep "$PAUSE"
    done
    python3 -I "$TOOL" copies-verdict "$OUT" || bad=1
    ;;
  speed)
    for leg in narrow wide; do
      room $leg
      if [ $leg = wide ]; then serve wide "$common,wide=1"; else serve narrow "$common"; fi
      client speed $leg || die "leg $leg"
      stop
      sleep "$PAUSE"
    done
    python3 -I "$TOOL" speed-verdict "$OUT" || bad=1
    ;;
  sched)
    for leg in "$@"; do
      room "sched=$leg"
      serve "sched$leg" "$common,sched=$leg"
      client c8 "sched$leg" || die "sched=$leg"
      stop
      python3 -I "$TOOL" sched-proof "$OUT/sched$leg.srv.log" --sched "$leg" || bad=1
      sleep "$PAUSE"
    done
    ;;
  mu)
    for arg in "$@"; do
      leg=${arg%+} long=${arg#"${arg%+}"} LEG=240
      [ -z "$long" ] || LEG=570
      room "$arg"
      if [[ $leg = new* ]]; then serve "$leg" "$common,$NEW"; else serve "$leg" "$common"; fi
      mu "$leg" "$long" || die "leg $arg, $OUT"
      stop
      sleep "$PAUSE"
    done
    if [ -n "$BASELINE" ]; then
      for f in json srv.log txt; do cp -n "$BASELINE/base.$f" "$OUT/base.$f" || bad=1; done
      echo "== base is an older run: $BASELINE"
    fi
    python3 -I "$TOOL" mu-verdict "$OUT" --new "$NEW" --base "${BASE:-}" || bad=1
    ;;
esac
((bad)) && die "$WHAT, $OUT"
echo "WIDE OK $WHAT, $SECONDS s, $OUT"
