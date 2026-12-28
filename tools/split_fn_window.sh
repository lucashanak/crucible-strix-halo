#!/bin/bash
# GPU windows of the Flash-Next split: one script, one short window per question.
#
#   split_fn_window.sh build NAME LAYERS       copy this tree to the GPU machine and build it there for both GPUs
#                                              (CPU only). LAYERS 48 is the real model, 8 the truncated test model.
#   split_fn_window.sh submit WINDOW NAME [LANES...]     queue a window; it waits for the GPU lock
#   split_fn_window.sh log WINDOW NAME                   the log of that window
#
# Windows, in the order of the plan. The first failed check ends the window.
#   synth  no model: hops against a CPU result, toy lanes, expert launches, the 48-layer loop and its two gates.
#          First on the iGPU alone, then on both devices.                                       limit 5 min
#   loop   truncated build, iGPU only (the XTX services stay up): refused switches, then loopback against the
#          integrated engine, byte for byte. LANES: default 2.                                  limit 10 min
#   two    truncated build, both devices: serial against overlapped, byte for byte, and the logit difference against
#          the integrated engine as a report. LANES: default 2.                                 limit 10 min
#   lanes  truncated build, both devices: lane batches against the same prompts one after the other, byte for byte, alone
#          and beside decoders, with row and chunk hashes and without them. LANES: default 3.  limit 10 min
#   full   full build, both devices, trace on: one stream of code and prose, a 31K prompt, eight streams, with the
#          final gates. LANES: default "2 3", one load for each.                                limit 12 min
#
# A window holds the GPU lock (/opt/split-tools/q.sh: production unloaded, clients blocked) and the build lock, has a hard time
# limit, and in every case ends its own processes and starts the XTX services again if it stopped them.
# Before a window with the card, the card's undervolt must be 0 mV: a lower one gives wrong sums without an error.
set -u
GPU_HOST=${SPLIT_FN_HOST:-}  # ssh name of the GPU machine: build, submit and log need it
ROOT=${SPLIT_FN_ROOT:-/models/split/fn}     # NAME/{src,build}, refs, ids, runs
SLOTS=${SPLIT_FN_SLOTS:-/models/split/slot}  # the build slots of chk-remote.sh
LOCKS=${SPLIT_FN_LOCKS:-/run/lock}
SYS=${SPLIT_FN_SYS:-/sys/class/drm}
PVE=${SPLIT_FN_PVE:-}        # ssh name of its host, where the memory guard runs: submit needs it
CKPT=${SPLIT_FN_CKPT:-/models/swift-flash-next}
PROMPTS=${SPLIT_FN_PROMPTS:-/opt/split-tools/prompts}
TOKENIZERS=${SPLIT_FN_PYTHON:-/opt/split-tools/venv/bin/python}  # a Python with the package tokenizers
FLAKE=${SPLIT_FN_FLAKE:-/opt/rocm-flake}
HOST_FLOOR=9  # GiB of free host memory at which the guard ends the engine

die() { echo "SPLIT-FN FAIL $*"; exit 1; }
usage() { sed -n '2,26s/^# \{0,1\}//p' "$0"; exit 2; }
limit_of() { case $1 in synth) echo 300 ;; loop | two | lanes) echo 600 ;; full) echo 720 ;; *) return 1 ;; esac; }
name_ok() { [[ $1 =~ ^[A-Za-z0-9._-]+$ ]] || die "bad name $1"; }

# ---- On the workstation

build() {
  local name=$1 layers=$2 tree tag
  [ -n "$GPU_HOST" ] || die "set SPLIT_FN_HOST"
  name_ok "$name"
  if ! [[ $layers =~ ^[0-9]+$ ]] || ((layers < 4 || layers > 48 || layers % 4)); then die "LAYERS is a multiple of 4 up to 48"; fi
  tree=$(cd "$(dirname "$0")/.." && pwd) || exit 1
  tag=$(git -C "$tree" rev-parse --short=12 HEAD) || exit 1
  # shellcheck disable=SC2029
  ssh "$GPU_HOST" "mkdir -p $ROOT/$name/src $ROOT/$name/tmp" || exit 1
  rsync -ac --delete --no-times --exclude .git --exclude 'core.*' --exclude __pycache__ "$tree/" "$GPU_HOST:$ROOT/$name/src/" || exit 1
  # shellcheck disable=SC2029
  ssh -o ServerAliveInterval=30 "$GPU_HOST" "bash $ROOT/$name/src/tools/split_fn_window.sh remote-build $name $layers $tag"
}

submit() {
  local window=$1 name=$2 limit lanes
  shift 2
  if [ -z "$GPU_HOST" ] || [ -z "$PVE" ]; then die "set SPLIT_FN_HOST and SPLIT_FN_PVE"; fi
  name_ok "$name"
  limit=$(limit_of "$window") || usage
  for lanes in "$@"; do [[ $lanes =~ ^[1-4]$ ]] || die "LANES are 1 to 4"; done
  # timeout signals its whole process group; the trap of `run` then has 40 s to give the devices back.
  # shellcheck disable=SC2029
  ssh "$GPU_HOST" "test -s $ROOT/$name/tag || { echo no finished build $name; exit 1; }
    bash /opt/split-tools/q.sh split-fn-$window-$name \
      'SPLIT_FN_WINDOW=1 SPLIT_FN_PVE=$PVE timeout -k 40 $limit bash $ROOT/$name/src/tools/split_fn_window.sh run $window $name $*'"
}

# ---- On the GPU machine

remote_build() {
  local name=$1 layers=$2 tag=$3 home=$ROOT/$1 define="" free i
  # shellcheck disable=SC1091
  . /nix/var/nix/profiles/default/etc/profile.d/nix-daemon.sh
  export TMPDIR=$home/tmp
  free=$(df --output=avail -BG "$ROOT" | tail -1 | tr -dc 0-9)
  [ "$free" -ge 100 ] || die "disk: $free GB free, a build needs 100"
  while :; do
    for i in 1 2 3; do exec 8>"$SLOTS$i"; flock -n 8 && break 2; done
    sleep 2
  done
  : > "$home/tag"  # empty until the build ends well
  [ "$layers" = 48 ] || define="-DCRUCIBLE_TEST_LAYERS=$layers"
  # CRUCIBLE_HIP_FLAGS replaces its default -O3, so -O3 stays in it. Host files need the define too.
  cat > "$home/in.sh" <<I
set -e
R=\${ROCM_PATH:-\$(dirname \$(dirname \$(readlink -f \$(which hipcc))))}
cmake -G Ninja -S $home/src -B $home/build -DROCM_PATH=\$R -DHIPCC=\$(which hipcc) -DGPU_ARCH=gfx1151,gfx1100 -DCMAKE_BUILD_TYPE=Release "-DCRUCIBLE_HIP_FLAGS=-O3 $define" "-DCMAKE_CXX_FLAGS=$define"
ninja -C $home/build -j 6 crucible split_fn_gpu_test split_fn_lanes_test
$home/build/split_fn_lanes_test
I
  if nice -n 10 nix develop --accept-flake-config "path:$FLAKE" -c bash "$home/in.sh" > "$home/build.log" 2>&1; then
    echo "$tag-$layers" > "$home/tag"
    echo "BUILD-OK $home, $tag, $layers layers"
  else
    grep -E "error:|undefined|FAILED|CMake Error" -A4 "$home/build.log" | cut -c1-300 | head -40
    tail -5 "$home/build.log" | cut -c1-300
    die "build, log $home/build.log"
  fi
}

card_of() {  # the sysfs folder of the GPU with this PCI device id
  local c
  for c in "$SYS"/card[0-9]; do
    [ "$(cat "$c/device/device" 2>/dev/null)" = "$1" ] && { echo "$c/device"; return; }
  done
  return 1
}
gib() { echo $(($(cat "$1") >> 30)); }

STOPPED_XTX="" GUARDED=""
give_back() {  # runs at every end of `run`
  trap '' INT TERM HUP
  pkill -KILL -f "$BIN/"
  [ -z "$GUARDED" ] || ssh -o BatchMode=yes -o ConnectTimeout=8 "$PVE" "touch /run/split-fn-guard.stop"
  [ -z "$STOPPED_XTX" ] || systemctl start card-models
  echo "devices released, card-models $(systemctl is-active card-models), $(date +%T)"
}

# The container does not see the memory pressure of the host, so the guard runs there. It ends only this build's
# binaries.
start_guard() {
  local limit=$1
  # shellcheck disable=SC2087
  ssh -o BatchMode=yes -o ConnectTimeout=8 "$PVE" "cat > /run/split-fn-guard.new && mv /run/split-fn-guard.new /run/split-fn-guard.sh &&
    { rm -f /run/split-fn-guard.stop; setsid nohup bash /run/split-fn-guard.sh >/run/split-fn-guard.txt 2>&1 </dev/null & }" <<G || die "no guard on the host"
end=\$((SECONDS + $limit + 60)); low=99999
while [ ! -e /run/split-fn-guard.stop ] && ((SECONDS < end)); do
  free=\$(awk '/^MemAvailable/{print int(\$2 / 1048576)}' /proc/meminfo)
  ((free < low)) && { low=\$free; echo "\$(date +%T) lowest \$low GiB"; }
  ((free < $HOST_FLOOR)) && { echo "\$(date +%T) GUARD kill at \$free GiB"; pkill -KILL -f "$BIN/"; }
  sleep 1
done
G
  GUARDED=1
}

take_devices() {  # take_devices one|both
  local igpu card="" offset="" t0=$SECONDS
  igpu=$(card_of 0x1586) || die "no Strix Halo GPU in $SYS"
  if [ "$1" = both ]; then
    card=$(card_of 0x744c) || die "no RX 7900 XTX in $SYS"
    offset=$(awk '$1 == "OD_VDDGFX_OFFSET:" { getline; print $1; exit }' "$card/pp_od_clk_voltage")
    [ "$offset" = 0mV ] || die "the card's undervolt is '$offset', not 0mV: its sums are not reliable"
    STOPPED_XTX=1
    curl -s -m 60 -X POST localhost:8081/api/models/unload >/dev/null
    systemctl stop card-models
  fi
  until (($(gib "$igpu/mem_info_gtt_used") < 2)) && { [ -z "$card" ] || (($(gib "$card/mem_info_vram_used") < 1)); }; do
    ((SECONDS - t0 < 60)) || die "the devices are still in use after 60 s"
    sleep 1
  done
  echo "devices free after $((SECONDS - t0)) s${offset:+, card at $offset}"
}

step() {  # step TEXT COMMAND...: the first failure ends the window
  local text=$1 t0=$SECONDS
  shift
  echo "== $text"
  "$@" || die "$text"
  echo "-- $text: $((SECONDS - t0)) s"
}
tool() { python3 -I "$TOOL" "$@"; }
deck_run() { tool run "$1" "$RUN/$3" "${ENGINE[@]}" --lanes "$2" --split "$4" "${@:5}"; }  # DECK LANES OUT OPTIONS [--solo]
reference() { tool ref "$1" "$ROOT/refs" "${ENGINE[@]}" --lanes "$2"; }           # its last line is the directory
against_reference() {  # DECK LANES OUT [--report]
  tool compare "$(reference "$1" "$2" | tail -1)" "$RUN/$3" "${@:4}"
}
gpu_test() {  # DEVICES OPTIONS ARGUMENTS...
  # --foreground: it stays in the process group that the time limit of the window signals.
  env -u ROCR_VISIBLE_DEVICES HIP_VISIBLE_DEVICES="$1" CRUCIBLE_SPLIT="$2" timeout --foreground -k 5 100 "$BIN/split_fn_gpu_test" "${@:3}"
}

window_synth() {
  take_devices both
  step "one device" gpu_test 0 loopback --passes 5
  step "both devices, serial" gpu_test 1,0 1,serial --only decode,prompt,lanes --passes 5
  step "both devices" gpu_test 1,0 1
}

window_loop() {
  local lanes deck
  [[ $TAG != *-48 ]] || die "this window needs a truncated build"
  take_devices one
  step "refused switches" tool refusals --bin "$BIN/crucible" --ckpt "$CKPT"
  for lanes in "${LANES[@]:-2}"; do
    for deck in gen serve batch; do
      step "reference $deck, $lanes lanes" reference $deck "$lanes"
      step "loopback $deck, $lanes lanes" deck_run $deck "$lanes" "$deck-$lanes" loopback
      step "compare $deck, $lanes lanes" against_reference $deck "$lanes" "$deck-$lanes"
    done
  done
}

window_two() {
  local lanes deck
  [[ $TAG != *-48 ]] || die "this window needs a truncated build"
  take_devices both
  for lanes in "${LANES[@]:-2}"; do
    for deck in gen serve batch; do
      step "serial $deck, $lanes lanes" deck_run $deck "$lanes" "$deck-$lanes-serial" 1,serial
      step "overlapped $deck, $lanes lanes" deck_run $deck "$lanes" "$deck-$lanes" 1
      step "compare $deck, $lanes lanes" tool compare "$RUN/$deck-$lanes-serial" "$RUN/$deck-$lanes"
    done
    step "reference gen, $lanes lanes" reference gen "$lanes"
    step "card against iGPU, $lanes lanes" against_reference gen "$lanes" "gen-$lanes" --report
  done
}

window_lanes() {
  local lanes deck
  take_devices both
  for lanes in "${LANES[@]:-3}"; do
    for deck in lanes lanes-plain; do
      step "one by one $deck, $lanes lanes" deck_run $deck "$lanes" "$deck-$lanes-solo" 1 --solo
      step "together $deck, $lanes lanes" deck_run $deck "$lanes" "$deck-$lanes" 1
      step "compare $deck, $lanes lanes" tool compare "$RUN/$deck-$lanes-solo" "$RUN/$deck-$lanes"
    done
  done
}

window_full() {
  local lanes passed=""
  [[ $TAG == *-48 ]] || die "this window needs the full build (LAYERS 48)"
  take_devices both
  ((${#LANES[@]})) || LANES=(2 3)
  # Every lane count is measured before the verdict. One of them must pass both gates.
  for lanes in "${LANES[@]}"; do
    step "speed, $lanes lanes" deck_run full "$lanes" "full-$lanes" 1
    tool speed "$RUN/full-$lanes" --gate && passed="$passed $lanes"
  done
  [ -n "$passed" ] || die "no lane count passed both gates"
  echo "GATES passed with lanes:$passed"
}

run() {
  local window=$1 name=$2 limit i
  shift 2
  [ -n "$PVE" ] || die "SPLIT_FN_PVE is not set: no memory guard"
  name_ok "$name"
  limit=$(limit_of "$window") || usage
  LANES=("$@")
  BIN=$ROOT/$name/build/bin
  TOOL=$ROOT/$name/src/tools/split_fn_ref.py
  TAG=$(cat "$ROOT/$name/tag" 2>/dev/null)
  RUN=$ROOT/runs/$name-$window-$(date +%m%d-%H%M%S)
  ENGINE=(--bin "$BIN/crucible" --ckpt "$CKPT" --ids "$ROOT/ids" --tag "$TAG" --limit 240)
  [ -n "$TAG" ] || die "no finished build $name"
  [ "${SPLIT_FN_WINDOW:-}" = 1 ] || die "use submit: a window needs the GPU lock"
  if flock -n "$LOCKS/gpu.lock" true; then die "nobody holds the GPU lock: use submit"; fi
  exec 8>"$LOCKS/build.lock"
  flock -w 60 8 || die "the build lock is taken"
  trap give_back EXIT
  trap 'exit 143' INT TERM HUP
  mkdir -p "$RUN"
  if [ "$window" != synth ] && [ ! -s "$ROOT/ids/done" ]; then
    step "prompt ids" "$TOKENIZERS" "$TOOL" ids "$ROOT/ids" --ckpt "$CKPT" --prompts "$PROMPTS"
    date > "$ROOT/ids/done"
  fi
  for i in 1 2 3; do
    flock -n "$SLOTS$i" true || echo "note: a compile check runs beside this window (slot $i), times are not clean"
  done
  start_guard "$limit"
  "window_$window"
  echo "SPLIT-FN PASS $window $name, $SECONDS s, $RUN"
}

(($# >= 1)) || usage
command=$1
shift
case $command in
  build) (($# == 2)) || usage; build "$@" ;;
  submit) (($# >= 2)) || usage; submit "$@" ;;
  log)
    (($# == 2)) || usage
    name_ok "$2"
    limit_of "$1" >/dev/null || usage
    [ -n "$GPU_HOST" ] || die "set SPLIT_FN_HOST"
    # shellcheck disable=SC2029
    ssh "$GPU_HOST" "cat /opt/split-tools/split-fn-$1-$2.win.log"
    ;;
  remote-build) (($# == 3)) || usage; remote_build "$@" ;;
  run) (($# >= 2)) || usage; run "$@" ;;
  *) usage ;;
esac
