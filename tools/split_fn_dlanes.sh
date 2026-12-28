#!/bin/bash
# split_fn_dlanes.sh: the GPU windows for decode lanes, dlanes=2 (engine/runtime/decode_lanes.h). It starts no window.
#
#   WIN_CARD=both /opt/split-tools/q.sh lanes-speed "SPLIT_FN_PVE=USER@HOST bash /opt/split-tools/split-step.sh 585 bash TREE/src/tools/split_fn_dlanes.sh speed TREE"
#       About 5 min, 3 when lanes do not pay [estimate]. Run it first. One start, each case as one, in lanes, in lanes with
#       wake=1, and back. The tokens must be equal. The line `GO: KEYS` names the keys that pay, else `NO-GO: reason`.
#   WIN_CARD=both /opt/split-tools/q.sh lanes-exact "SPLIT_FN_PVE=USER@HOST bash /opt/split-tools/split-step.sh 585 bash TREE/src/tools/split_fn_dlanes.sh exact TREE 1,KEYS"
#       About 6 min [estimate]. One start, every case first as one pass, then in lanes: one user with 2 to 8 rows, real
#       texts, up to dlaneusers=N users with unequal rows, a long prompt beside three users, a context that crosses 32,768
#       tokens. Equal tokens and equal hashes of the logits of every accepted row, or NO-GO.
#   bash TREE/src/tools/split_fn_dlanes.sh check TREE      files and options, without a GPU
#
# USER@HOST is the machine whose free memory the window watches: the host of this container. Empty: no watch.
# TREE has src (this repository) and build (CMake target crucible for gfx1151 and gfx1100). The client fails when the
# engine's own counters do not show that the lanes ran. The last line is DLANES END. Nothing is deleted.
set -u
ulimit -c 0
WHAT=${1:-} T=${2:-} KEYS=${3:-}
LOCKS=${SPLIT_FN_LOCKS:-/run/lock} SYS=${SPLIT_FN_SYS:-/sys/class/drm} PVE=${SPLIT_FN_PVE-unset}
CKPT=${SPLIT_FN_CKPT:-/models/swift-flash-next} IDS=${SPLIT_FN_IDS:-/models/split/fn/ids}
BIN=${SPLIT_FN_BIN:-$T/build/bin/crucible}
FLOOR=9 # GiB of free host memory
end() { echo "DLANES END $1 ${2:-}, $SECONDS s"; exit "$1"; }
[[ $WHAT =~ ^(exact|speed|check)$ && -d $T/src && $KEYS =~ ^(1,[a-z0-9=,]+)?$ ]] || { sed -n '2,18s/^# \{0,1\}//p' "$0"; exit 2; }
TOOL=$T/src/tools/split_fn_dlanes.py
for f in "$BIN" "$TOOL" "$CKPT/config.json" "$IDS/cc_code_0.ids"; do [ -e "$f" ] || end 2 "missing $f"; done
grep -qa "first decode pass in two lanes" "$BIN" || end 2 "this build has no decode lanes"
[ "$WHAT" = check ] && end 0 "files are there"

[ "$PVE" != unset ] || end 2 "set SPLIT_FN_PVE=USER@HOST, the host of this container"
flock -n "$LOCKS/gpu.lock" true && end 2 "nobody holds gpu.lock: start it through q.sh"
card=$(grep -l 0x744c "$SYS"/card[0-9]/device/device | head -n 1)
[ -n "$card" ] || end 2 "no RX 7900 XTX"
offset=$(awk '$1 == "OD_VDDGFX_OFFSET:" { getline; print $1; exit }' "${card%/device}/pp_od_clk_voltage")
[ "$offset" = 0mV ] || end 2 "the undervolt of the card is '$offset', not 0mV" # a lower one gives wrong sums
OUT=$T/runs/dlanes-$WHAT-$(date +%m%d-%H%M%S)
mkdir -p "$T/runs" "$T/tmp"
export TMPDIR=$T/tmp XDG_CACHE_HOME=${XDG_CACHE_HOME:-$HOME/.cache}
unset ROCR_VISIBLE_DEVICES HIP_VISIBLE_DEVICES GPU_MAX_HW_QUEUES
echo "out $OUT, engine $(sha256sum "$BIN" | cut -c1-16)"

PID="" WATCH=""
stop() {
  trap '' INT TERM HUP
  if [ -n "$PID" ]; then
    kill -TERM "$PID" 2>/dev/null
    # The engine is a group of its own. It goes first, so the client sees its end.
    for p in $(pgrep -P "$PID"); do kill -KILL -- "-$p" 2>/dev/null; done
    wait "$PID" 2>/dev/null
  fi
  [ -z "$WATCH" ] || kill -- "-$WATCH" 2>/dev/null
}
trap stop EXIT
trap 'exit 143' INT TERM HUP
if [ -n "$PVE" ]; then # the container does not see the free memory of its host
  setsid bash -c "ssh -o BatchMode=yes -o ConnectTimeout=8 $PVE 'while sleep 1; do awk \"/^MemAvailable/{print int(\\\$2 / 1048576)}\" /proc/meminfo; done' </dev/null |
    { while read -r -t 15 f && [ \"\$f\" -ge $FLOOR ]; do :; done; echo \"DLANES memory watch: \${f:-no reading} GiB free on the host, the window ends\"; kill -TERM $$; }" 8>&- 9>&- &
  WATCH=$!
fi
python3 -I "$TOOL" "$WHAT" "$OUT" ${KEYS:+--split "$KEYS"} --bin "$BIN" --ckpt "$CKPT" --ids "$IDS" --limit 540 --enough 470 8>&- 9>&- &
PID=$!
wait "$PID"
rc=$?
PID=""
[ $rc = 0 ] || tail -n 6 "$OUT/engine.err" 2>/dev/null | cut -c1-300
grep "^split: .*lanes" "$OUT/engine.err" 2>/dev/null
end $rc "$WHAT"
