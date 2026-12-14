#!/usr/bin/env bash
# V2k-e H2H gate (Emmett 2026-12-14: H2H at every 50M save, stop if any mode drops below 45% vs the rollback checkpoint 1797194517).
# Usage: v2ke_h2h_gate.sh <checkpoint dir> [out dir]
# Runs h2h <checkpoint> vs 1797194517, 216 games, 8 threads, 3v3 first, then 1v1, then 2v2 (3v3 is the main signal: it was 45.4% at
# 76,814M and fell first), and stops at the first mode below the floor (no compute on the rest). Win rate = win_rate_decisive (wins / (wins +
# losses)), as in the V2k-d reports. Exit 0 = every mode >= 45%, 1 = a mode below 45%, 2 = an h2h run failed or wrote no result.
# Prints one line per mode and keeps each mode's JSON in the out dir (default $RUN/h2h/<checkpoint name>). It only reads the checkpoint and
# never stops or kills anything; wiring it to an auto-stop is a separate, approved step.
set -uo pipefail
CK=${1:?usage: v2ke_h2h_gate.sh <checkpoint dir> [out dir]}
RUN=${RUN:-/home/ubuntu/ippo_runs/v2ke_ts4}
OUT=${2:-$RUN/h2h/$(basename "$CK")}
OPP=${OPP:-/opt/dlami/nvme/v2/v2kb_seed/1797194517}
BIN=${BIN:-$RUN/indococo-train}
FLOOR=0.45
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
for n in 3 1 2; do
  s=$(date +%s)
  INDOCOCO_TEAM_SIZE=$n H2H_REWARD_CONFIG=$RUN/rewards_v2ke_ts4.toml nice -n 19 "$BIN" h2h "$CK" "$OPP" 216 8 2>"$OUT/err_${n}v${n}.log" | tail -1 > "$OUT/${n}v${n}.json"
  rc=${PIPESTATUS[0]}
  wr=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["win_rate_decisive"])' "$OUT/${n}v${n}.json" 2>/dev/null)
  if [[ $rc -ne 0 || -z $wr ]]; then
    echo "v2ke_h2h_gate: $CK ${n}v${n} h2h failed (rc=$rc, see $OUT/err_${n}v${n}.log)" >&2
    exit 2
  fi
  pass=$(python3 -c 'import sys; print(int(float(sys.argv[1]) >= float(sys.argv[2])))' "$wr" "$FLOOR")
  echo "$(basename "$CK") ${n}v${n} win_rate_decisive=$wr floor=$FLOOR pass=$pass $(( $(date +%s) - s ))s"
  [[ $pass == 1 ]] || exit 1
done
exit 0
