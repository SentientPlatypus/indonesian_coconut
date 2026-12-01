#!/usr/bin/env bash
# V2 phase 1: BC + DAgger from Ripple, initialized from TM13, KL anchor to TM13 on 2v2/3v3 (EXPERIMENTS.md "V2").
#   nohup bash v2_phase1.sh > $W/phase1.log 2>&1 &      (skips finished steps; every step writes $W/<step>.done)
# Steps: export TM13 -> team anchor states (TM13 self-play, 2v2 + 3v3, normal-obs) -> DAgger rounds
# (v2-dagger 1v1 vs Ripple with beta 1.0 / 0.5 / 0.2, BC on all rounds so far, init = previous round) -> import
# -> gate evals (ripple-h2h, h2h vs TM13 in 1v1/2v2/3v3) -> $W/final/{actor.bpk,critic.bpk,stats.toml}.
# CPU binary (build_v2.sh cpu: torch,ripple); the BC step is the only GPU user and runs alone (checked).
set -uo pipefail
W=${W:-/home/ubuntu/v2/p1}
B=${B:-/home/ubuntu/v2/target_cpu/release/indococo-train}
C=${C:-/home/ubuntu/v2/src/indococo_ppo_bot}
TM13=${TM13:-/home/ubuntu/ippo_runs/exp_TM13/checkpoints/1795863914}
RIPPLE=${RIPPLE:-/home/ubuntu/eval_bots/ripple/bots/v1.1}
PYT=${PYT:-/home/ubuntu/coco-venv/bin/python}
ENV_SH=${ENV_SH:-/opt/dlami/nvme/kwi45/src/env.sh}
THREADS=${THREADS:-24}
STEPS=${STEPS:-"300000 200000 200000"}     # v2-dagger steps per round (2 rows per step in 1v1)
BETAS=${BETAS:-"1.0 0.5 0.2"}
BC_STEPS=${BC_STEPS:-"6000 4000 4000"}
TEAM_STEPS=${TEAM_STEPS:-300000}
GATE_GAMES=${GATE_GAMES:-200}
NOTES=${NOTES:-/opt/dlami/nvme/v2/notes/progress.md}
source "$ENV_SH"
export INDOCOCO_OBS_EXT=1 INDOCOCO_OBS_TEAM=1 INDOCOCO_OBS_PRED=1 RIPPLE_ORT_THREADS=1 TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=1
MESH_REPO=${MESH_REPO:-/home/ubuntu/indonesian_coconut}   # collision_meshes/ (cwd for every binary)
mkdir -p "$W"; cd "$MESH_REPO" || exit 1
note() { echo "- $(date -u +%FT%TZ) phase1: $*" | tee -a "$NOTES"; }
die() { note "FATAL $*"; exit 1; }
step() { [[ -e $W/$1.done ]]; }
done_() { date -u +%FT%TZ > "$W/$1.done"; }
gpu_idle() { (( $(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l) == 0 )); }
disk_ok() { local f; f=$(df -BG --output=avail /opt/dlami/nvme | tail -1 | tr -dc 0-9); (( f >= 20 )) || die "nvme free ${f}G < 20G"; }

if ! step export; then
  nice -n 19 "$B" export "$TM13" "$W/tm13.safetensors" > "$W/export.log" 2>&1 || die "export"
  done_ export; note "exported TM13 actor"
fi
for n in 2 3; do
  if ! step team$n; then
    INDOCOCO_TEAM_SIZE=$n nice -n 19 "$B" normal-obs "$TM13" "$C/experiments/v2_bc_setters.toml" "$TEAM_STEPS" "$THREADS" "$W/team$n.f32" > "$W/team$n.log" 2>&1 || die "team$n"
    done_ team$n; note "team$n anchor states: $(tail -1 "$W/team$n.log")"
  fi
done
read -ra S <<< "$STEPS"; read -ra BE <<< "$BETAS"; read -ra BS <<< "$BC_STEPS"
prev=$W/tm13.safetensors; prev_ck=$TM13; data=()
for r in "${!S[@]}"; do
  R=$W/r$r; mkdir -p "$R"
  if ! step dagger$r; then
    disk_ok
    INDOCOCO_TEAM_SIZE=1 nice -n 19 "$B" v2-dagger "$prev_ck" "$RIPPLE" "${S[$r]}" "$THREADS" "${BE[$r]}" "$R/data" $((r + 1)) > "$R/dagger.log" 2>&1 || die "dagger r$r"
    done_ dagger$r; note "r$r v2-dagger beta ${BE[$r]}: $(tail -1 "$R/dagger.log")"
  fi
  data+=("$R/data")
  if ! step bc$r; then
    gpu_idle || die "GPU busy before bc r$r"
    # venv torch (not env.sh libtorch on LD_LIBRARY_PATH)
    env -u LD_LIBRARY_PATH "$PYT" "$C/tools/v2/bc_dagger.py" --actor "$prev" --teacher "$W/tm13.safetensors" --ripple "${data[@]}" \
      --team "$W/team2.f32" "$W/team3.f32" --out "$R/bc.pt" --steps "${BS[$r]}" > "$R/bc.log" 2>&1 || die "bc r$r"
    [[ -d $R/ck ]] && mv "$R/ck" "$R/ck.old.$(date +%s)"
    nice -n 19 "$B" import "$R/bc.pt" "$R/ck" > "$R/import.log" 2>&1 || die "import r$r"
    nice -n 19 "$B" export "$R/ck/1" "$R/actor.safetensors" > /dev/null 2>&1 || die "export r$r"
    done_ bc$r; note "r$r BC: $(grep val_ce "$R/bc.log" | tail -1)"
  fi
  prev=$R/actor.safetensors; prev_ck=$R/ck/1
done
F=$W/final
if ! step final; then
  mkdir -p "$F"; cp "$prev_ck/actor.bpk" "$F/"; cp "$TM13/critic.bpk" "$F/"
  sed -E "s/^cumulative_model_updates = .*/cumulative_model_updates = 0/" "$TM13/stats.toml" > "$F/stats.toml"
  done_ final; note "final = $prev_ck actor + TM13 critic/stats -> $F"
fi
# Gate: brief, CPU, logged; never blocks phase 2 by itself (the launcher reads gate.jsonl, Gene decides).
G=$W/gate.jsonl
if ! step gate; then
  for who in final tm13; do
    ck=$F; [[ $who == tm13 ]] && ck=$TM13
    INDOCOCO_TEAM_SIZE=1 nice -n 19 "$B" ripple-h2h "$ck" "$RIPPLE" "$GATE_GAMES" "$THREADS" 2>/dev/null | tail -1 | sed "s/^/{\"gate\":\"${who}_vs_ripple_1v1\",\"r\":/; s/$/}/" >> "$G"
  done
  for n in 1 2 3; do
    INDOCOCO_TEAM_SIZE=$n nice -n 19 "$B" h2h "$F" "$TM13" "$GATE_GAMES" "$THREADS" 2>/dev/null | tail -1 | sed "s/^/{\"gate\":\"final_vs_tm13_${n}v${n}\",\"r\":/; s/$/}/" >> "$G"
  done
  done_ gate; note "gate: $(tr '\n' ' ' < "$G" | head -c 1500)"
fi
note "PHASE1 DONE"
