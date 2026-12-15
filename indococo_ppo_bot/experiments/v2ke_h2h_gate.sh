#!/usr/bin/env bash
# V2k-e H2H gate, rev 6 (Emmett 2026-12-14 after the V2k-c start save's own baseline: 3v3 46.3%, 1v1 48.1%, 2v2 49.1% at +-6.7 pts / 216 games,
# so rev 5's single 45% floor stopped a healthy run on noise). This script only MEASURES; the stop rule lives in v2ke_gate_watch.sh.
# Usage: v2ke_h2h_gate.sh <checkpoint dir> [out dir]
# Runs h2h <checkpoint> vs 1797194517 (v2kb_seed), 216 games, 8 threads, nice 19, for EVERY mode (3v3, 1v1, 2v2; no early stop) and prints one
# machine-readable line per mode:
#   RESULT <ck> <n>v<n> wins=W losses=L draws=D wr=<win_rate_decisive = W / (W + L)> <secs>s
# Exit 0 = all three modes have a result; 2 = an h2h run failed or wrote no result (the other modes still run and print). Keeps each mode's
# JSON in the out dir (default $RUN/h2h/<checkpoint name>). Never stops or kills anything.
set -uo pipefail
CK=${1:?usage: v2ke_h2h_gate.sh <checkpoint dir> [out dir]}
RUN=${RUN:-/home/ubuntu/ippo_runs/v2ke7_ts4}
OUT=${2:-$RUN/h2h/$(basename "$CK")}
OPP=${OPP:-/opt/dlami/nvme/v2/v2kb_seed/1797194517}
BIN=${BIN:-$RUN/indococo-train}
MODES=${MODES:-"3 1 2"}
GAL_DIR=/home/ubuntu/eval_bots/galactus/rust
[[ -s $CK/actor.bpk ]] || { echo "v2ke_h2h_gate: no actor.bpk in $CK" >&2; exit 2; }
[[ -s $OPP/actor.bpk ]] || { echo "v2ke_h2h_gate: no actor.bpk in $OPP" >&2; exit 2; }
[[ -x $BIN ]] || { echo "v2ke_h2h_gate: no binary $BIN" >&2; exit 2; }
mkdir -p "$OUT"
source /opt/dlami/nvme/kwi45/src/env.sh
export LD_LIBRARY_PATH="/opt/dlami/nvme/kwi37/cuda128/lib64:${LD_LIBRARY_PATH:-}"
export INDOCOCO_V2E_OBS=0 INDOCOCO_V2E_LINK_TRIGGER=0 INDOCOCO_V2E_CHAIN=1 INDOCOCO_GALACTUS_DIR="$GAL_DIR"
export INDOCOCO_OBS_EXT=1 INDOCOCO_OBS_TEAM=1 INDOCOCO_OBS_PRED=1 INDOCOCO_OBS_WHEELS=1 RLGYMPPO_DASH_MACRO=1 INDOCOCO_V2E_OBS_AUG=0
unset RLGYMPPO_SIM_BACKEND RLGYMPPO_RGPU
cd /home/ubuntu/indonesian_coconut || exit 2
fail=0
for n in $MODES; do
  s=$(date +%s)
  INDOCOCO_TEAM_SIZE=$n H2H_REWARD_CONFIG=$RUN/rewards_v2ke_ts4.toml nice -n 19 "$BIN" h2h "$CK" "$OPP" 216 8 2>"$OUT/err_${n}v${n}.log" | tail -1 > "$OUT/${n}v${n}.json"
  rc=${PIPESTATUS[0]}
  line=$(python3 -c 'import json,sys; d=json.load(open(sys.argv[1])); print("wins=%d losses=%d draws=%d wr=%s" % (d["wins"], d["losses"], d["draws"], d["win_rate_decisive"]))' "$OUT/${n}v${n}.json" 2>/dev/null)
  if [[ $rc -ne 0 || -z $line ]]; then
    echo "v2ke_h2h_gate: $CK ${n}v${n} h2h failed (rc=$rc, see $OUT/err_${n}v${n}.log)" >&2
    fail=1; continue
  fi
  echo "RESULT $(basename "$CK") ${n}v${n} $line $(( $(date +%s) - s ))s"
done
exit $(( fail ? 2 : 0 ))
