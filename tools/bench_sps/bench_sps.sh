#!/usr/bin/env bash
# bench_sps.sh: measure indococo-train steps/s (sps) on this machine, comparably.
#
#   bash tools/bench_sps/bench_sps.sh [--auto] [--mb N] [--threads N] [--games N]
#                                     [--iters N] [--overlap on|off] [--cpu] [--label NAME] [--keep-run]
#                                     [--rebuild] [--build-only] [--work DIR]
#
# Builds indococo-train (cargo, --features torch, no ripple) when needed, seeds a
# TM13 checkpoint, runs ITERS PPO iterations of the TM14 team config in self-play,
# drops iteration 1 (warm-up), prints the medians and appends ONE row to
# tools/bench_sps/results.csv plus a JSON in tools/bench_sps/results/.
# See tools/bench_sps/README.md for setup, timings and what differs from TM14.
# Every path is quoted: the repo path may contain spaces (/mnt/d/Code/Machine Learning/...).
set -euo pipefail

# ---- fixed defaults: identical on every machine so rows compare ----------------
MB=25000; THREADS=24; GAMES=384; ITERS=12; PROFILE=fixed
MB_SET=0; TH_SET=0; GA_SET=0; IT_SET=0
OVERLAP=on; FORCE_CPU=0; LABEL=""; KEEP_RUN=0; REBUILD=0; BUILD_ONLY=0; AUTO=0
SEED_CKPT_NAME="tm13_62386M.bpk"; SEED_STEPS=62386100000
NET_LAYERS="2048,2048,1024,1024"
# TM14 real-run reference (EC2 L4 + 32 logical / 16-core EPYC 7R13, mb 100k, Galactus + Nexto opponents)
EC2_REF="TM14 real run on EC2 (L4, 16-core EPYC 7R13): ~2.2 s collection, ~1.9 s PPO, ~83k overall at mb 100k"

die() { echo "bench_sps: $*" >&2; exit 1; }
need_val() { [[ $# -ge 2 && -n "${2:-}" ]] || die "$1 needs a value"; }

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
BENCH_DIR="$ROOT/tools/bench_sps"
TRAINER_DIR="$ROOT/indococo_ppo_bot"
WORK="${BENCH_WORK:-${XDG_CACHE_HOME:-$HOME/.cache}/indococo-bench-sps}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --mb) need_val "$@"; MB="$2"; MB_SET=1; shift 2;;
    --threads) need_val "$@"; THREADS="$2"; TH_SET=1; shift 2;;
    --games) need_val "$@"; GAMES="$2"; GA_SET=1; shift 2;;
    --iters) need_val "$@"; ITERS="$2"; IT_SET=1; shift 2;;
    --auto) AUTO=1; shift;;
    --overlap) need_val "$@"; OVERLAP="$2"; shift 2;;
    --cpu) FORCE_CPU=1; shift;;
    --label) need_val "$@"; LABEL="$2"; shift 2;;
    --keep-run) KEEP_RUN=1; shift;;
    --rebuild) REBUILD=1; shift;;
    --build-only) BUILD_ONLY=1; shift;;
    --work) need_val "$@"; WORK="$2"; shift 2;;
    -h|--help) sed -n '2,14p' "${BASH_SOURCE[0]}"; exit 0;;
    *) die "unknown flag: $1 (try --help)";;
  esac
done
[[ "$OVERLAP" == on || "$OVERLAP" == off ]] || die "--overlap takes on or off"
for v in "$MB" "$THREADS" "$GAMES" "$ITERS"; do [[ "$v" =~ ^[0-9]+$ ]] || die "numeric flag expected, got: $v"; done

# ---- OS ------------------------------------------------------------------------
case "$(uname -s)" in
  Linux)
    if grep -qi microsoft /proc/version 2>/dev/null; then OS_KIND="WSL"; else OS_KIND="Linux"; fi;;
  MINGW*|MSYS*|CYGWIN*)
    die "native Windows shell detected. Run this inside WSL2 Ubuntu (see tools/bench_sps/README.md).";;
  *) die "unsupported OS $(uname -s): needs Linux or WSL2 Ubuntu";;
esac
OS_DESC="$OS_KIND $(. /etc/os-release 2>/dev/null && echo "${PRETTY_NAME:-linux}")"
[[ "$OS_KIND" == "WSL" ]] && export PATH="$PATH:/usr/lib/wsl/lib"
[[ -r "$HOME/.cargo/env" ]] && . "$HOME/.cargo/env"

# ---- machine ------------------------------------------------------------------
HOST="$(hostname -s 2>/dev/null || hostname)"
CPU_MODEL="$(lscpu 2>/dev/null | sed -n 's/^Model name:[[:space:]]*//p' | head -1)"
[[ -n "$CPU_MODEL" ]] || CPU_MODEL="$(sed -n 's/^model name[[:space:]]*:[[:space:]]*//p' /proc/cpuinfo | head -1)"
NPROC="$(nproc)"
RAM_GB="$(awk '/^MemTotal:/ {printf "%.1f", $2/1048576}' /proc/meminfo)"
GPU_NAME="none"; VRAM_MB=0; DRIVER="-"; CUDA_VER=""
if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -L >/dev/null 2>&1; then
  IFS=',' read -r GPU_NAME VRAM_MB DRIVER < <(nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader,nounits | head -1)
  GPU_NAME="$(echo "$GPU_NAME" | sed 's/^ *//;s/ *$//')"; VRAM_MB="$(echo "$VRAM_MB" | tr -d ' ')"; DRIVER="$(echo "$DRIVER" | tr -d ' ')"
  CUDA_VER="$(nvidia-smi 2>/dev/null | sed -n 's/.*CUDA[A-Za-z ]*Version: *\([0-9][0-9]*\.[0-9][0-9]*\).*/\1/p' | head -1)"
  # Some nvidia-smi builds (seen under WSL) omit the CUDA line; infer from the driver branch.
  # shortcut: driver>=570 -> 12.8, >=560 -> 12.6 (NVIDIA minimums); upgrade if a new libtorch needs CUDA 13.
  if [[ -z "$CUDA_VER" && "$DRIVER" =~ ^([0-9]+)\. ]]; then
    dmaj="${BASH_REMATCH[1]}"
    if (( dmaj >= 570 )); then CUDA_VER="12.8"; elif (( dmaj >= 560 )); then CUDA_VER="12.6"; fi
    [[ -n "$CUDA_VER" ]] && echo "bench_sps: nvidia-smi showed no CUDA version; driver $DRIVER implies CUDA >= $CUDA_VER"
  fi
fi
BACKEND="torch"; VARIANT=""
if [[ "$FORCE_CPU" == 1 || "$GPU_NAME" == "none" ]]; then
  BACKEND="torch_cpu"; VARIANT="cpu"
  [[ "$FORCE_CPU" == 1 ]] || echo "bench_sps: no NVIDIA GPU visible to nvidia-smi: CPU-only run (rows are tagged backend=torch_cpu, do not compare them to GPU rows)"
else
  cmaj="${CUDA_VER%%.*}"; cmin="${CUDA_VER##*.}"
  if [[ -n "$CUDA_VER" ]] && { (( cmaj > 12 )) || { (( cmaj == 12 )) && (( cmin >= 8 )); }; }; then VARIANT="cu128"
  elif [[ -n "$CUDA_VER" ]] && (( cmaj == 12 )) && (( cmin >= 6 )); then VARIANT="cu126"
  else die "NVIDIA driver $DRIVER supports CUDA '${CUDA_VER:-unknown}' (< 12.6). Update the Windows/NVIDIA driver, or pass --cpu."; fi
fi

# ---- config choice -------------------------------------------------------------
if [[ "$AUTO" == 1 ]]; then
  PROFILE=auto
  if [[ "$BACKEND" == torch && "$MB_SET" == 0 ]]; then
    if (( VRAM_MB >= 12000 )); then MB=100000; elif (( VRAM_MB >= 7500 )); then MB=50000; else MB=25000; fi
  fi
  if [[ "$TH_SET" == 0 ]]; then THREADS=$(( (NPROC * 3 / 4 + 1) / 2 * 2 )); (( THREADS >= 4 )) || THREADS=4; fi
  [[ "$GA_SET" == 0 ]] && GAMES=$(( THREADS * 16 ))
fi
if [[ "$MB_SET$TH_SET$GA_SET" != "000" && "$AUTO" == 0 ]]; then PROFILE=custom; fi
[[ "$BACKEND" == torch_cpu && "$IT_SET" == 0 ]] && ITERS=4
(( ITERS >= 2 )) || die "--iters must be >= 2 (iteration 1 is dropped as warm-up)"
(( THREADS % 2 == 0 )) || die "--threads must be even (2 pools)"
(( GAMES % 2 == 0 )) || die "--games must be even (2 pools)"
[[ -n "$LABEL" ]] || LABEL="$HOST"

GIT_SHA="$(git -C "$ROOT" rev-parse --short HEAD 2>/dev/null || echo unknown)"
GIT_DIRTY=""; git -C "$ROOT" diff --quiet -- indococo_ppo_bot checkpoints_to_test 2>/dev/null || GIT_DIRTY="+dirty"

echo "== bench_sps on $HOST ($OS_DESC)"
echo "   CPU  : $CPU_MODEL ($NPROC logical, ${RAM_GB} GB RAM)"
echo "   GPU  : $GPU_NAME ${VRAM_MB} MiB, driver $DRIVER, CUDA $CUDA_VER -> backend $BACKEND ${VARIANT:+(libtorch $VARIANT)}"
echo "   cfg  : profile=$PROFILE mb=$MB threads=$THREADS games=$GAMES iters=$ITERS overlap=$OVERLAP  (git $GIT_SHA$GIT_DIRTY)"
echo "   work : $WORK"
if [[ "$OS_KIND" == "WSL" ]]; then
  WSL_MEM_OK=$(awk '/^MemTotal:/ {print ($2/1048576 >= 11) ? 1 : 0}' /proc/meminfo)
  [[ "$WSL_MEM_OK" == 1 ]] || echo "   WARNING: WSL sees only ${RAM_GB} GB RAM; the trainer needs about 6 GB plus the build. Raise 'memory=' in %UserProfile%\\.wslconfig (README)."
fi

# ---- prerequisites -------------------------------------------------------------
miss=()
for t in cargo rustc git gcc g++ curl unzip tar xz; do command -v "$t" >/dev/null 2>&1 || miss+=("$t"); done
if (( ${#miss[@]} )); then
  echo "bench_sps: missing tools: ${miss[*]}" >&2
  echo "  apt:    sudo apt-get update && sudo apt-get install -y build-essential git curl unzip xz-utils pkg-config" >&2
  echo "  rustup: curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y && . \"\$HOME/.cargo/env\"" >&2
  exit 1
fi
rv="$(rustc --version | sed -n 's/^rustc 1\.\([0-9]*\)\..*/\1/p')"
[[ -n "$rv" && "$rv" -ge 85 ]] || die "rustc >= 1.85 needed (edition 2024), have: $(rustc --version). Run: rustup update stable"
[[ -s "$ROOT/checkpoints_to_test/$SEED_CKPT_NAME" ]] || die "missing $ROOT/checkpoints_to_test/$SEED_CKPT_NAME (git pull on branch indococo-ppo)"
[[ -d "$ROOT/collision_meshes" ]] || die "missing $ROOT/collision_meshes (git checkout is incomplete)"
mkdir -p "$WORK"

# ---- libtorch (tch 0.22 / torch-sys 0.22 want 2.9.0) ----------------------------------
if [[ -n "${LIBTORCH:-}" && -f "$LIBTORCH/lib/libtorch.so" ]]; then
  echo "   using LIBTORCH=$LIBTORCH (set LIBTORCH_BYPASS_VERSION_CHECK=1 yourself if it is not 2.9.0)"
else
  LT_DIR="$WORK/libtorch-$VARIANT"
  if [[ ! -f "$LT_DIR/libtorch/lib/libtorch.so" ]]; then
    case "$VARIANT" in cpu) suffix="%2Bcpu"; sz="0.2 GB";; cu126) suffix="%2Bcu126"; sz="3.2 GB";; cu128) suffix="%2Bcu128"; sz="3.9 GB";; esac
    url="https://download.pytorch.org/libtorch/$VARIANT/libtorch-shared-with-deps-2.9.0$suffix.zip"
    echo ">> downloading libtorch 2.9.0 $VARIANT ($sz) to $LT_DIR"
    mkdir -p "$LT_DIR"
    curl -fL --retry 3 -C - -o "$LT_DIR/libtorch.zip" "$url"
    unzip -q -o "$LT_DIR/libtorch.zip" -d "$LT_DIR"
    rm -f "$LT_DIR/libtorch.zip"
  fi
  export LIBTORCH="$LT_DIR/libtorch"
fi
export LD_LIBRARY_PATH="$LIBTORCH/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
[[ "$OS_KIND" == "WSL" && -d /usr/lib/wsl/lib ]] && export LD_LIBRARY_PATH="/usr/lib/wsl/lib:$LD_LIBRARY_PATH"

# CUDA headers: indococo's build.rs compiles one C++ file against c10/cuda, which needs cuda_runtime_api.h.
if [[ -f "$LIBTORCH/lib/libtorch_cuda.so" ]]; then
  have_hdr=0
  for d in "${RIPPLE_CUDA_INCLUDE:-}" "${CUDA_HOME:+$CUDA_HOME/include}" "${CUDA_PATH:+$CUDA_PATH/include}" /usr/local/cuda/include; do
    [[ -n "$d" && -f "$d/cuda_runtime_api.h" ]] && { have_hdr=1; break; }
  done
  if [[ "$have_hdr" == 0 ]]; then
    CR="$WORK/cudart-12.8.90"
    if [[ ! -f "$CR/include/cuda_runtime_api.h" || ! -f "$CR/include/crt/host_defines.h" ]]; then
      rd="https://developer.download.nvidia.com/compute/cuda/redist"
      echo ">> downloading CUDA runtime headers (1.3 MB) and nvcc's crt/ headers (79 MB download, 0.5 MB kept) to $CR"
      mkdir -p "$CR"
      curl -fL --retry 3 "$rd/cuda_cudart/linux-x86_64/cuda_cudart-linux-x86_64-12.8.90-archive.tar.xz" | tar -xJ -C "$CR" --strip-components=1
      curl -fL --retry 3 "$rd/cuda_nvcc/linux-x86_64/cuda_nvcc-linux-x86_64-12.8.93-archive.tar.xz" \
        | tar -xJ -C "$CR" --strip-components=1 --wildcards '*/include/crt/*'
      curl -fL --retry 3 "$rd/cuda_cccl/linux-x86_64/cuda_cccl-linux-x86_64-12.8.90-archive.tar.xz" | tar -xJ -C "$CR" --strip-components=1
    fi
    export RIPPLE_CUDA_INCLUDE="$CR/include"
  fi
fi

# ---- build ----------------------------------------------------------------------
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$WORK/target-$VARIANT}"
BIN="$CARGO_TARGET_DIR/release/indococo-train"
JOBS="${BENCH_JOBS:-$NPROC}"
[[ "$REBUILD" == 1 ]] && touch "$TRAINER_DIR/src/bin/train.rs"
echo ">> cargo build --release --locked --features torch (no-op when up to date; first build is slow)"
t0=$(date +%s)
( cd "$TRAINER_DIR" && ${BENCH_BUILD_PREFIX:-} cargo build --release --locked --features torch --bin indococo-train -j "$JOBS" )
echo ">> build step took $(( $(date +%s) - t0 )) s"
[[ -x "$BIN" ]] || die "build finished but $BIN is missing"
[[ "$BUILD_ONLY" == 1 ]] && { echo "build only: $BIN"; exit 0; }

# ---- run dir, seed checkpoint, configs --------------------------------------------
STAMP="$(date -u +%Y%m%d-%H%M%S)"
RUN="$WORK/runs/$STAMP-$HOST"
mkdir -p "$RUN/seed_src" "$RUN/checkpoints"
cp "$ROOT/checkpoints_to_test/$SEED_CKPT_NAME" "$RUN/seed_src/actor.bpk"
cat > "$RUN/seed_src/stats.toml" <<STATS
cumulative_timesteps = $SEED_STEPS
cumulative_model_updates = 0
cumulative_epochs = 0
transfer_rounds = 0

[return_stat]
mean = 0.0
mean_sqr = 0.0
count = 0
STATS
cat > "$RUN/tm_rewards.toml" <<REW
extends = "$TRAINER_DIR/experiments/tm14.toml"
[team]
spirit_origin = $SEED_STEPS.0
REW
sed -e "s#@RUN@#$RUN#g" -e "s#@BACKEND@#$BACKEND#" -e "s#@THREADS@#$THREADS#" -e "s#@GAMES@#$GAMES#" \
    -e "s#@MB@#$MB#" -e "s#@ITERS@#$ITERS#" -e "s#@ASYNC@#$([[ "$OVERLAP" == on ]] && echo true || echo false)#" "$BENCH_DIR/train_bench.toml" > "$RUN/train.toml"

export INDOCOCO_OBS_PRED=1 INDOCOCO_OBS_EXT=1 INDOCOCO_OBS_TEAM=1 TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=1
export INDOCOCO_SPEED=1 INDOCOCO_METRICS="$RUN/metrics.jsonl"
unset RIPPLE_WEIGHT INDOCOCO_ASYNC_COLLECT   # the toml (async_collect) decides
cd "$ROOT"   # the trainer finds collision_meshes/ relative to the working directory
echo ">> seeding checkpoint $SEED_CKPT_NAME (actor) + fresh critic"
"$BIN" reinit-critic "$RUN/seed_src" "$RUN/checkpoints/1000000000" "$NET_LAYERS" 1 > "$RUN/reinit.log" 2>&1 \
  || { tail -20 "$RUN/reinit.log" >&2; die "reinit-critic failed (log: $RUN/reinit.log)"; }

# ---- run --------------------------------------------------------------------------
echo ">> running $ITERS iterations ($(( ITERS * 300 )) k steps)"
vram_now() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d ' '; }
VRAM_BASE=0; [[ "$BACKEND" == torch ]] && VRAM_BASE="$(vram_now || echo 0)"
t0=$(date +%s)
${BENCH_RUN_PREFIX:-} timeout "${BENCH_TIMEOUT:-3600}" "$BIN" train "$RUN/train.toml" > "$RUN/stdout" 2> "$RUN/stderr" < /dev/null &
PID=$!
PEAK=0; T_FIRST=""; T_LAST=""; SEEN=0; LOOP=0
while kill -0 "$PID" 2>/dev/null; do
  n=$(grep -c '^SPEED ' "$RUN/stdout" 2>/dev/null || true); n=${n:-0}
  if (( n > SEEN )); then
    now=$(date +%s.%N); [[ -n "$T_FIRST" ]] || T_FIRST=$now; T_LAST=$now; SEEN=$n   # wall-clock stamp of the newest iteration
  fi
  if [[ "$BACKEND" == torch ]] && (( LOOP % 6 == 0 )); then v="$(vram_now || echo 0)"; [[ "$v" =~ ^[0-9]+$ ]] && (( v > PEAK )) && PEAK=$v; fi
  [[ -t 1 ]] && printf '\r   iteration %s/%s ' "$n" "$ITERS"
  LOOP=$((LOOP + 1)); sleep 0.5
done
rc=0; wait "$PID" || rc=$?
[[ -t 1 ]] && printf '\r'; echo ">> trainer exited rc=$rc after $(( $(date +%s) - t0 )) s"
PEAK_DELTA=0; [[ "$BACKEND" == torch ]] && PEAK_DELTA=$(( PEAK > VRAM_BASE ? PEAK - VRAM_BASE : 0 ))
if grep -qiE "out of memory|CUDA error" "$RUN/stderr" "$RUN/stdout" 2>/dev/null; then
  echo "bench_sps: GPU out of memory. Retry with a smaller --mb (e.g. --mb 12500). Log: $RUN/stderr" >&2
fi
(( rc != 124 )) || echo "bench_sps: trainer hit BENCH_TIMEOUT (${BENCH_TIMEOUT:-3600} s)" >&2
(( rc == 0 )) || { tail -15 "$RUN/stderr" >&2; die "trainer failed (rc=$rc). Logs kept in $RUN"; }

# ---- summarize ----------------------------------------------------------------------
median() { sort -g | awk '{a[NR]=$1} END {if (NR==0) {print "nan"} else if (NR%2) {printf "%.4f", a[(NR+1)/2]} else {printf "%.4f", (a[NR/2]+a[NR/2+1])/2}}'; }
spd() { grep '^SPEED ' "$RUN/stdout" | tail -n +2 | sed -n "s/.*[ ]$1=\([0-9.eE+-]*\).*/\1/p"; }
N_ALL=$(grep -c '^SPEED ' "$RUN/stdout" || true)
N_USED=$(( N_ALL > 1 ? N_ALL - 1 : 0 ))
(( N_USED >= 1 )) || die "no usable iterations in $RUN/stdout"
COLLECT="$(spd collect_s | median)"; CONSUME="$(spd update_s | median)"; SPS="$(spd sps | median)"
PPO="$(grep -E '^[[:space:]]*PPO/training time:' "$RUN/stdout" | tail -n +2 | sed 's/.*: *//' | median)"
SPS_MIN="$(spd sps | sort -g | head -1)"; SPS_MAX="$(spd sps | sort -g | tail -1)"
OVL="$(spd overlap_s | median)"; LOGGED="$(printf '%.0f' "$SPS")"
# True overall sps = steps of iterations 2..n over the wall clock from iteration 1's line to iteration n's line.
# With overlap on the per-iteration logged sps (steps / (collect + update - overlap)) reads high, so it is not the headline.
SPS_INT="$LOGGED"
if (( N_ALL >= 2 )) && [[ -n "$T_FIRST" ]]; then
  SPS_INT="$(awk -v n="$N_USED" -v a="$T_FIRST" -v b="$T_LAST" 'BEGIN {d=b-a; if (d>0) printf "%.0f", n*300000/d; else print "0"}')"
  [[ "$SPS_INT" != 0 ]] || SPS_INT="$LOGGED"
fi

echo
echo "================ RESULT (median of $N_USED iterations, iteration 1 dropped) ================"
printf '  machine     : %s | %s | %s %s MiB\n' "$HOST" "$CPU_MODEL" "$GPU_NAME" "$VRAM_MB"
printf '  config      : %s backend=%s mb=%s threads=%s games=%s\n' "$PROFILE" "$BACKEND" "$MB" "$THREADS" "$GAMES"
printf '  collection  : %s s   (CPU: RocketSim + obs + policy inference)\n' "$COLLECT"
printf '  consumption : %s s   (whole PPO update; PPO/training time part: %s s)\n' "$CONSUME" "$PPO"
printf '  overlap     : %s (hidden collection/PPO seconds per iteration: %s)\n' "$OVERLAP" "$OVL"
printf '  overall     : %s sps wall-clock (iteration-logged median %s, min %s, max %s)   peak VRAM above idle: %s MiB\n' "$SPS_INT" "$LOGGED" "$SPS_MIN" "$SPS_MAX" "$PEAK_DELTA"
echo "  compare     : $EC2_REF"
echo "                (this bench has no Galactus/Nexto opponents, so its like-for-like reference is the ec2-* row in results.csv)"
CSV="$BENCH_DIR/results.csv"
if [[ -s "$CSV" ]]; then
  ref="$(awk -F, -v be="$BACKEND" -v mb="$MB" -v th="$THREADS" -v ga="$GAMES" -v ov="$OVERLAP" \
    'NR>1 && $2 ~ /^"?ec2/ && $(NF-14)==be && $(NF-12)==mb && $(NF-11)==th && $(NF-10)==ga && $(NF-2)==ov {r=$(NF-8)" "$(NF-6)" "$(NF-5)} END {print r}' "$CSV")"
  if [[ -n "$ref" ]]; then
    read -r rc rp rs <<< "$ref"
    echo "  vs EC2 bench: EC2 same config = $rc s collection, $rp s PPO, $rs sps -> this machine is $(awk -v a="$SPS" -v b="$rs" 'BEGIN {printf "%.2f", a/b}')x EC2 overall (collection $(awk -v a="$COLLECT" -v b="$rc" 'BEGIN {printf "%.2f", b/a}')x, PPO $(awk -v a="$PPO" -v b="$rp" 'BEGIN {printf "%.2f", b/a}')x as fast)"
  else
    echo "  vs EC2 bench: no ec2-* row with this exact config (backend/mb/threads/games/overlap) in results.csv yet"
  fi
fi

JSON_DIR="$BENCH_DIR/results"; mkdir -p "$JSON_DIR"
csvq() { printf '"%s"' "$(printf '%s' "$1" | sed 's/"/""/g')"; }
jstr() { printf '"%s"' "$(printf '%s' "$1" | sed 's/\\/\\\\/g;s/"/\\"/g')"; }
HDR="date_utc,label,hostname,os,cpu,logical_cpus,ram_gb,gpu,vram_mib,driver,backend,profile,mb,threads,games,iters_used,collect_s,consumption_s,ppo_train_s,overall_sps,peak_vram_delta_mib,git_sha,overlap,overlap_s,logged_sps"
[[ -s "$CSV" ]] || echo "$HDR" > "$CSV"
ROW="$(date -u +%Y-%m-%dT%H:%M:%SZ),$(csvq "$LABEL"),$(csvq "$HOST"),$(csvq "$OS_DESC"),$(csvq "$CPU_MODEL"),$NPROC,$RAM_GB,$(csvq "$GPU_NAME"),$VRAM_MB,$(csvq "$DRIVER"),$BACKEND,$PROFILE,$MB,$THREADS,$GAMES,$N_USED,$COLLECT,$CONSUME,$PPO,$SPS_INT,$PEAK_DELTA,$GIT_SHA$GIT_DIRTY,$OVERLAP,$OVL,$LOGGED"
echo "$ROW" >> "$CSV"
JSON="$JSON_DIR/$STAMP-$HOST.json"
cat > "$JSON" <<J
{
  "date_utc": "$(date -u +%Y-%m-%dT%H:%M:%SZ)", "label": $(jstr "$LABEL"), "hostname": $(jstr "$HOST"), "os": $(jstr "$OS_DESC"),
  "cpu": $(jstr "$CPU_MODEL"), "logical_cpus": $NPROC, "ram_gb": $RAM_GB,
  "gpu": $(jstr "$GPU_NAME"), "vram_mib": $VRAM_MB, "driver": $(jstr "$DRIVER"), "cuda": $(jstr "$CUDA_VER"),
  "backend": "$BACKEND", "profile": "$PROFILE", "overlap": "$OVERLAP", "mb": $MB, "threads": $THREADS, "games": $GAMES,
  "iters_total": $N_ALL, "iters_used": $N_USED, "timesteps_per_iteration": 300000,
  "collect_s": $COLLECT, "consumption_s": $CONSUME, "ppo_train_s": $PPO,
  "overall_sps": $SPS_INT, "logged_sps_median": $LOGGED, "overlap_s": $OVL, "overall_sps_min": $SPS_MIN, "overall_sps_max": $SPS_MAX,
  "peak_vram_delta_mib": $PEAK_DELTA, "git_sha": $(jstr "$GIT_SHA$GIT_DIRTY"), "seed_checkpoint": "$SEED_CKPT_NAME",
  "opponents": "self-play only (no Galactus/Nexto)", "run_dir": $(jstr "$RUN")
}
J
echo ">> appended a row to $CSV"
echo ">> wrote $JSON"
if [[ "$KEEP_RUN" == 1 ]]; then echo ">> kept run dir $RUN"; else
  case "$RUN" in "$WORK"/runs/*) rm -rf "$RUN";; esac   # its own scratch dir only; ~300 MB of checkpoints
fi
