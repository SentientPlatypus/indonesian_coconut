#!/usr/bin/env bash
# V2f (EXPERIMENTS.md "V2f") = v2e_launch.sh with: defaults exp_V2f / train_v2f.toml / v2f.toml / second opponent V2d
# (= START_CK); the windowed link trigger (RocketGPU v2f-window patch; h2h arms only the 348-wide side, V2d / TM13
# play their normal controls); KL anchor held at KL_COEF until START + KL_HOLD (0.5B), then halving every KL_HALF
# (fork: coef x 0.5^((steps - T0) / half), age clamped at 0, so T0 = START + KL_HOLD); a V2d flip baseline (V2d vs
# TM13, 1v1/2v2/3v3, logs/v2d_flip_baseline.json) once; a dodge gate after each mid-eval: dodges per car-minute (side A,
# mean of the three TM13 modes) < GATE_FRAC (0.7) x V2d's -> writes $X/PAUSED with the reason and stops.
# Each mid-eval and the baseline also run 1v1 vs the Rust Galactus port (GAL_GAMES 100; key vs_galactus_1v1).
# Disk: / needs MIN_ROOT_GB (5; the run dir lives on nvme), nvme MIN_FREE_GB.
#   tmux new -d -s v2f "START_CK=<V2d ckpt> X=<run> bash $C/experiments/v2f_launch.sh"   (resumes from the latest ckpt)
# (V2e launcher header follows)
# V2e (STAGED, not launched): V2d + V2e obs columns (INDOCOCO_V2E_OBS=1) + V2e chain-dash changes (INDOCOCO_V2E_CHAIN=1).
# Init + KL anchor = a V2d checkpoint passed as START_CK (required). The 270-wide start is widened to 348 with
# `indococo-train widen-v2e` (zero new input rows). Usage:
#   START_CK=<V2d ckpt> X=/home/ubuntu/ippo_runs/exp_V2e bash $C/experiments/v2e_launch.sh
# V2 phase 2: PPO from TM13 (phase-1 BC/DAgger result is opt-in via START_CK) on RocketGPU KWI-47 CUDA (EXPERIMENTS.md "V2").
#   tmux new -d -s v2 "bash $C/experiments/v2_launch.sh"        (resumes from the latest checkpoint if rerun)
# Chunks of CHUNK (100M) steps: render train_v2.toml -> train -> brief h2h vs TM13 (1v1, 2v2, 3v3; 104 games at EV_THREADS=8) -> logs/mid.jsonl.
# Sim: V2_SIM=rocketgpu_cuda (default, KWI-47 flags) | rocketgpu_cuda_fullgpu (KWI-48: obs/rewards on the GPU;
# its reward kernels are TM13's 53 terms, NOT v2.toml, so it stays off for V2) | rocketsim (CPU, any binary).
# Never writes BEST / team_best / rlbot_submission; never deletes. Stops if / or nvme free < MIN_FREE_GB.
set -u
R=${R:-/home/ubuntu/ippo_runs}; X=${X:-$R/exp_V2f}
C=${C:-/home/ubuntu/v2e/src/indococo_ppo_bot}
B0=${B0:-/opt/dlami/nvme/v2/v2e_bin/indococo-train}          # V2e staging build (build_v2.sh cuda), NOT v2d_bin
BE0=${BE0:-/opt/dlami/nvme/v2/v2e_bin/indococo-train-eval}   # V2e staging eval build (build_v2.sh cpu)
# Init = TM13 (actor + critic): the phase-1 BC/DAgger student lost 1v1 badly (EXPERIMENTS.md "V2", gate.jsonl);
# START_CK=/home/ubuntu/v2/p1/final picks the phase-1 result instead. The KL anchor is always START_CK's actor.
START_CK=${START_CK:?set START_CK to the V2d checkpoint (init + KL anchor)}
TM13=${TM13:-$R/exp_TM13/checkpoints/1795863914}
TM3=${TM3:-$R/exp_TM13/opponents/TM3_final}
# V2c: optional second mid-eval opponent (V2B=<ckpt dir>, e.g. exp_V2/checkpoints/1796211465). Its actor is copied to
# $X/opponents/${OPP2_NAME}_eval at init and evaluated alongside TM13 (keys vs_v2b_1v1/2v2/3v3); unset = V2/V2b behaviour.
V2B=${V2B:-$START_CK}   # V2B_GAMES (default MID_GAMES) games per mode
# V2d: OPP2_NAME labels that second opponent (dir $X/opponents/<OPP2_NAME>_eval, keys vs_<lowercase>_1v1/2v2/3v3).
# Default V2b = the V2c layout; V2d runs OPP2_NAME=V2c with V2B=<V2c ckpt at launch>.
OPP2_NAME=${OPP2_NAME:-V2d}; OPP2_KEY=$(echo "$OPP2_NAME" | tr 'A-Z' 'a-z')
ENV_SH=${ENV_SH:-/opt/dlami/nvme/kwi45/src/env.sh}
CUDA=${CUDA:-/opt/dlami/nvme/kwi37/cuda128}
MESH_REPO=${MESH_REPO:-/home/ubuntu/indonesian_coconut}
PYT=${PYT:-/home/ubuntu/coco-venv/bin/python}
V2_SIM=${V2_SIM:-rocketgpu_cuda}
STEPS=${STEPS:-5000000000}; CHUNK=${CHUNK:-100_000_000}; TPI=${TPI:-300000}; KEEP=${KEEP:-3}
WARM_REL=${WARM_REL:-20000000}; HOLDREL=${HOLDREL:-4000000000}
KL_COEF=${KL_COEF:-0.1}; KL_HALF=${KL_HALF:-200000000}      # KL(phase-1 actor || pi), halves every KL_HALF steps
MID_GAMES=${MID_GAMES:-100}; EV_THREADS=${EV_THREADS:-8}; MIN_FREE_GB=${MIN_FREE_GB:-20}; MIN_ROOT_GB=${MIN_ROOT_GB:-5}
KL_HOLD=${KL_HOLD:-500000000}; GATE_FRAC=${GATE_FRAC:-0.7}
# 1v1 vs the Rust Galactus port at each mid-eval (galactus-h2h: win rate + candidate flip counters), GAL_GAMES=0 skips.
GAL_DIR=${GAL_DIR:-/home/ubuntu/eval_bots/galactus/rust}; GAL_GAMES=${GAL_GAMES:-100}
# V2b knobs (experiments/v2_cutover.sh): config templates under CFG/experiments and the binaries a resumed run uses.
# Defaults = V2 as launched. TRAIN_TMPL with dash_macro / obs_wheels = true also turns them on for the h2h evals.
TRAIN_TMPL=${TRAIN_TMPL:-train_v2f.toml}; REWARD_TMPL=${REWARD_TMPL:-v2f.toml}
# V2e toggles (default on for this launcher; set to 0 to fall back to V2d behaviour).
export INDOCOCO_V2E_OBS=${INDOCOCO_V2E_OBS:-1} INDOCOCO_V2E_CHAIN=${INDOCOCO_V2E_CHAIN:-1}
# V2e in-step link trigger (RocketGPU kernel override for jump + dodge-direction choices).
export INDOCOCO_V2E_LINK_TRIGGER=${INDOCOCO_V2E_LINK_TRIGGER:-1}
mkdir -p $X/logs $X/checkpoints $X/opponents
log() { echo "$(date '+%F %T %Z') $*" | tee -a $X/logs/train.log; }
die() { log "FATAL: $*"; exit 1; }
"$PYT" -c 'import numpy,sys; sys.exit(0 if numpy.__version__=="1.26.4" else 1)' || die "numpy in $PYT is not 1.26.4"
[[ ${CHUNK//_/} == 100000000 ]] || die "CHUNK=$CHUNK (rule: 100M)"
CHUNK=${CHUNK//_/}
source "$ENV_SH"; export LD_LIBRARY_PATH=$CUDA/lib64:$LD_LIBRARY_PATH
export INDOCOCO_OBS_EXT=1 INDOCOCO_OBS_TEAM=1 INDOCOCO_OBS_PRED=1 TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=1 INDOCOCO_METRICS=$X/logs/metrics.jsonl
unset RIPPLE_WEIGHT RLGYMPPO_CARL
steps_in() { sed -nE 's/^cumulative_timesteps = ([0-9]+)/\1/p' $1/stats.toml; }
latest() { ls $X/checkpoints | grep -E '^[0-9]+$' | sort -n | tail -1; }
free_gb() { df -BG --output=avail "$1" | tail -1 | tr -dc 0-9; }
if ! ls $X/checkpoints 2>/dev/null | grep -qE '^[0-9]+$'; then
  for f in actor.bpk critic.bpk stats.toml; do [[ -s $START_CK/$f ]] || die "START_CK $START_CK has no $f"; done
  [[ -x $B0 && -x $BE0 ]] || die "binaries missing ($B0 / $BE0)"
  START=$(steps_in $START_CK); INIT=$(( $(date +%s) - 60 ))
  mkdir -p $X/cfg $X/anchor $X/opponents/TM13 $X/opponents/TM3_final
  cp -r $C/experiments $C/config $X/cfg/; cp $B0 $X/indococo-train; cp $BE0 $X/indococo-train-eval
  mkdir -p $X/checkpoints/$INIT; cp $START_CK/actor.bpk $START_CK/critic.bpk $X/checkpoints/$INIT/
  sed -E "s/^cumulative_timesteps = .*/cumulative_timesteps = $START/" $START_CK/stats.toml > $X/checkpoints/$INIT/stats.toml
  cp $START_CK/actor.bpk $X/anchor/; cp $TM13/actor.bpk $X/opponents/TM13/; cp $TM3/actor.bpk $X/opponents/TM3_final/
  if [[ $INDOCOCO_V2E_OBS == 1 ]]; then
    # 270 -> 348: zero rows for the new input columns (actor + critic); widen-v2e verifies the first-layer rows
    # (WIDEN_V2E line, actor_first_layer_exact / critic_first_layer_exact) and the logit / value parity.
    src_dir=$X/checkpoints/$INIT
    ( cd "$MESH_REPO" && nice -n 19 $B0 widen-v2e $src_dir $X/seed_v2e ) > $X/logs/widen_v2e.log 2>&1 || die "widen-v2e failed"
    grep -q '"actor_first_layer_exact":true' $X/logs/widen_v2e.log && grep -q '"critic_first_layer_exact":true' $X/logs/widen_v2e.log || die "widen-v2e parity check failed"
    cp $X/seed_v2e/actor.bpk $X/seed_v2e/critic.bpk $src_dir/
    # The fork loads the KL anchor with a plain try_load_file at the net's width: give it the widened actor.
    mkdir -p $X/anchor_src; cp $START_CK/actor.bpk $START_CK/critic.bpk $START_CK/stats.toml $X/anchor_src/
    ( cd "$MESH_REPO" && nice -n 19 $B0 widen-v2e $X/anchor_src $X/anchor_v2e ) >> $X/logs/widen_v2e.log 2>&1 || die "widen-v2e anchor failed"
    cp $X/anchor_v2e/actor.bpk $X/anchor/
  fi
  if [[ -n $V2B ]]; then mkdir -p $X/opponents/${OPP2_NAME}_eval; cp $V2B/actor.bpk $V2B/stats.toml $X/opponents/${OPP2_NAME}_eval/; fi
  echo "$START_CK $START" > $X/START
  log "V2 start from $START_CK ($START); anchor = its actor; opponents TM13 + TM3_final"
fi
CFG=${CFG:-$X/cfg}; B=${B_RUN:-$X/indococo-train}; BE=${BE_RUN:-$X/indococo-train-eval}
[[ -x $B && -x $BE && -s $CFG/experiments/$TRAIN_TMPL && -s $CFG/experiments/$REWARD_TMPL ]] || die "missing $B / $BE / $CFG templates"
read _ START0 < $X/START; END=$((START0 + STEPS))
printf 'extends = "%s"\n[team]\nspirit_origin = %s.0\n' "$CFG/experiments/$REWARD_TMPL" "$START0" > $X/v2_rewards.toml
sim_env() {
  unset RLGYMPPO_SIM_BACKEND RLGYMPPO_RGPU KWI45_SHARE_MESH KWI47_NOLOCK KWI47_PIN KWI47_ONE_GROUP KWI47_STREAM KWI47_NOEVENTS
  case $V2_SIM in
    rocketsim) ;;
    rocketgpu_cuda|rocketgpu_cuda_fullgpu)
      export RLGYMPPO_SIM_BACKEND=$V2_SIM RLGYMPPO_RGPU=1 KWI45_SHARE_MESH=1 KWI47_NOLOCK=1 KWI47_PIN=1 KWI47_ONE_GROUP=1 KWI47_STREAM=1 KWI47_NOEVENTS=1 ;;
    *) die "V2_SIM=$V2_SIM" ;;
  esac
  export RLGYMPPO_KL_ANCHOR=$X/anchor/actor.bpk RLGYMPPO_KL_ANCHOR_COEF=$KL_COEF RLGYMPPO_KL_ANCHOR_T0=$((START0 + KL_HOLD)) RLGYMPPO_KL_ANCHOR_HALF_LIFE=$KL_HALF
}
h2h() { # n a b games
  ( cd "$MESH_REPO" && unset RLGYMPPO_SIM_BACKEND RLGYMPPO_RGPU && export INDOCOCO_V2E_OBS_AUG=0 && INDOCOCO_TEAM_SIZE=$1 H2H_REWARD_CONFIG=$X/v2_rewards.toml nice -n 19 "$BE" h2h "$2" "$3" "$4" "$EV_THREADS" 2>>$X/logs/eval_fail.log | tail -1 ); }
gal() { # ckpt -> galactus-h2h JSON (1v1, CPU, same env as h2h)
  (( GAL_GAMES > 0 )) || return 0
  ( cd "$MESH_REPO" && unset RLGYMPPO_SIM_BACKEND RLGYMPPO_RGPU && export INDOCOCO_V2E_OBS_AUG=0 && INDOCOCO_TEAM_SIZE=1 nice -n 19 "$BE" galactus-h2h "$1" "$GAL_DIR" "$GAL_GAMES" "$EV_THREADS" 2>>$X/logs/eval_fail.log | tail -1 ); }
# V2d flip baseline, once: V2d (270-wide -> no trigger, normal controls) vs TM13; the gate compares against side A.
BASE=$X/logs/v2d_flip_baseline.json
if [[ ! -s $BASE ]]; then
  unset RLGYMPPO_DASH_MACRO; grep -qE '^dash_macro = true' $CFG/experiments/$TRAIN_TMPL && export RLGYMPPO_DASH_MACRO=1
  grep -qE '^obs_wheels = true' $CFG/experiments/$TRAIN_TMPL && export INDOCOCO_OBS_WHEELS=1
  log "V2f: V2d flip baseline (V2d vs TM13, $MID_GAMES games per mode, normal controls)"
  v1=$(h2h 1 "$START_CK" "$TM13" "$MID_GAMES"); v2=$(h2h 2 "$START_CK" "$TM13" "$MID_GAMES"); v3=$(h2h 3 "$START_CK" "$TM13" "$MID_GAMES")
  [[ -n $v1 && -n $v2 && -n $v3 ]] || die "V2d flip baseline h2h failed (logs/eval_fail.log)"
  vg=$(gal "$START_CK")
  echo "{\"ckpt\":\"$START_CK\",\"1v1\":$v1,\"2v2\":$v2,\"3v3\":$v3,\"galactus_1v1\":${vg:-null}}" > $BASE.tmp && mv $BASE.tmp $BASE
fi
gate() { # mid.jsonl row -> "ok <ratio>" | "pause <reason>"
  "$PYT" - "$BASE" "$1" "$GATE_FRAC" <<'PY'
import json, sys
b, r, frac = json.load(open(sys.argv[1])), json.loads(sys.argv[2]), float(sys.argv[3])
m = lambda rows: sum(x["dodges_per_car_min_a"] for x in rows) / len(rows)
base = m([b[k] for k in ("1v1", "2v2", "3v3")])
rows = [r[k] for k in ("vs_tm13_1v1", "vs_tm13_2v2", "vs_tm13_3v3") if r.get(k)]
if not rows or base <= 0:
    print("ok nan"); sys.exit()
now = m(rows)
kick = sum(x["kickoff_flip_rate_a"] for x in rows) / len(rows); half = sum(x["half_flips_per_car_min_a"] for x in rows) / len(rows)
ratio = now / base
if ratio < frac:
    print(f"pause dodges/min {now:.2f} < {frac:.0%} of V2d's {base:.2f} (ratio {ratio:.3f}; kickoff flip rate {kick:.3f}, half-flips/min {half:.3f}) at step {r['steps']}")
else:
    print(f"ok {ratio:.3f}")
PY
}
while :; do
  now=$(steps_in $X/checkpoints/$(latest)); (( now >= END )) && break
  [[ -e $X/PAUSED ]] && die "paused: $(cat $X/PAUSED) (remove $X/PAUSED to resume)"
  f=$(free_gb /); (( f >= MIN_ROOT_GB )) || die "low disk: / ${f}G < ${MIN_ROOT_GB}G"
  f=$(free_gb /opt/dlami/nvme); (( f >= MIN_FREE_GB )) || die "low disk: nvme ${f}G < ${MIN_FREE_GB}G"
  stop=$(( now + CHUNK )); (( stop > END )) && stop=$END
  left=$(( (stop - now + TPI - 1) / TPI ))
  sed -e "s|@RUN@|$X|g" -e "s|@ITERATIONS@|$left|" -e "s|@WARM@|$((START0 + WARM_REL))|" -e "s|@HOLD@|$((START0 + HOLDREL))|" -e "s|@KEEP@|$KEEP|" \
      $CFG/experiments/$TRAIN_TMPL > $X/train_v2.toml
  grep -qE '^epochs = 1$' $X/train_v2.toml || die "epochs != 1"
  ! grep -qE '^[a-z_]*bf16 = true' $X/train_v2.toml || die "bf16 on"
  ! grep -q '@' $X/train_v2.toml || die "unrendered placeholder in train_v2.toml"
  sim_env
  unset RLGYMPPO_DASH_MACRO INDOCOCO_OBS_WHEELS
  grep -qE '^dash_macro = true' $X/train_v2.toml && export RLGYMPPO_DASH_MACRO=1
  grep -qE '^obs_wheels = true' $X/train_v2.toml && export INDOCOCO_OBS_WHEELS=1
  # shortcut: "config on rows" = this sidecar line per chunk (keyed by step range) + RewardWeight/* in metrics.jsonl
  "$PYT" - "$X" "$now" "$stop" "$CFG/experiments/$REWARD_TMPL" "$B" <<'PY' >> $X/logs/run_config.jsonl
import json, os, sys, hashlib
x, a, b, rt, bn = sys.argv[1:]
keys = sorted(k for k in os.environ if k.startswith(("RLGYMPPO_", "KWI4", "INDOCOCO_")))
h = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()[:12]
print(json.dumps({"from": int(a), "to": int(b), "env": {k: os.environ[k] for k in keys},
                  "train_toml": h(f"{x}/train_v2.toml"), "reward_toml": h(rt), "reward_tmpl": rt,
                  "bin": h(bn), "bin_path": bn}))
PY
  log "V2 train ($V2_SIM): $left iterations from $now"
  ( cd "$MESH_REPO" && nice -n 19 "$B" train $X/train_v2.toml ) >> $X/logs/train.log 2>&1
  rc=$?; (( rc == 0 )) || die "train exit $rc"
  prev=$now; ck=$X/checkpoints/$(latest); now=$(steps_in $ck)
  (( now > prev )) || die "steps did not advance ($prev -> $now)"
  # 1v1 / 2v2 / 3v3 vs TM13, sequential, CPU (unset rgpu), while the trainer is down. New key vs_tm13_1v1; older rows stay valid without it.
  r1=$(h2h 1 "$ck" "$TM13" "$MID_GAMES"); r2=$(h2h 2 "$ck" "$TM13" "$MID_GAMES"); r3=$(h2h 3 "$ck" "$TM13" "$MID_GAMES")
  vb=""
  if [[ -n $V2B && -s $X/opponents/${OPP2_NAME}_eval/actor.bpk ]]; then
    b1=$(h2h 1 "$ck" "$X/opponents/${OPP2_NAME}_eval" "${V2B_GAMES:-$MID_GAMES}"); b2=$(h2h 2 "$ck" "$X/opponents/${OPP2_NAME}_eval" "${V2B_GAMES:-$MID_GAMES}"); b3=$(h2h 3 "$ck" "$X/opponents/${OPP2_NAME}_eval" "${V2B_GAMES:-$MID_GAMES}")
    vb=",\"vs_${OPP2_KEY}_1v1\":${b1:-null},\"vs_${OPP2_KEY}_2v2\":${b2:-null},\"vs_${OPP2_KEY}_3v3\":${b3:-null}"
  fi
  g1=$(gal "$ck")
  row="{\"steps\":$now,\"ckpt\":\"$ck\",\"vs_tm13_1v1\":${r1:-null},\"vs_tm13_2v2\":${r2:-null},\"vs_tm13_3v3\":${r3:-null}$vb,\"vs_galactus_1v1\":${g1:-null}}"
  echo "$row" >> $X/logs/mid.jsonl
  log "V2 chunk done at $now"
  g=$(gate "$row"); log "V2f dodge gate: $g"
  if [[ $g == pause* ]]; then echo "${g#pause }" > $X/PAUSED; log "V2f PAUSED: ${g#pause }"; exit 0; fi
done
touch $X/TRAIN_DONE; log "V2 finished at $now. No automatic follow-up."
