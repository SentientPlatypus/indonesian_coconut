#!/usr/bin/env bash
# V2g (launched 2026-12-07; EXPERIMENTS.md "V2g") = v2f_launch.sh with: defaults exp_V2g / train_v2g.toml / v2g.toml;
# V2d inputs: INDOCOCO_V2E_OBS=0 and INDOCOCO_V2E_LINK_TRIGGER=0 forced (deploy turns both off for 270-wide models), the
# reward-side V2e chain path stays on (INDOCOCO_V2E_CHAIN=1, v2f.toml's link bonus / clawback need it); the Galactus
# defence drills read the Rust port from INDOCOCO_GALACTUS_DIR=$GAL_DIR. START_CK = a V2d checkpoint dir with actor.bpk +
# critic.bpk + stats.toml (V2g: /opt/dlami/nvme/v2/v2g_init/v2d_74841M_c74750 = v2d_74841M actor + the exp_V2d
# policy_versions/74750000000 critic; optimizers start fresh as for every START_CK; critic-only warm-up WARM_REL).
# Stage 0 guard: refuses to start unless STAGE0_OK=1 (Emmett: no launchable toml with a macro that fails Stage 0; G0
# failed on 2026-12-07, EXPERIMENTS.md "V2g Stage 0").
# Guardrails every GUARD_EVERY (0.5B) steps, after that chunk's mid-eval (Emmett): dodges/car-min >= 0.70 x V2d's and
# kickoff flip rate >= 0.8 x V2d's (side A, vs TM13, the V2d baseline below), win rate vs V2d >= 0.45 (mean of
# 1v1/2v2/3v3), RewardShare/chain_dash <= 0.03. Two failed checks halve the chain setter weights (chain_dash +
# chain_seed) in this run's cfg copy of the train template; never pauses, never deletes.
# Chain progress gates (Emmett, 2026-12-07; side A vs TM13, mean of 1v1/2v2/3v3), on the per-tick link counter (h2h
# tick_* keys, Stage 0 truth): links per car-minute >= 2x V2d's baseline from +0.5B steps and >= 3x from +1B, mean
# chain length (dodges per chain) >= 1.5 from +1B. The 8-tick proxy ratio is logged beside it.
# They are logged ("V2g chain gates") and counted in logs/chain_gate_fails; they never halve the chain weights (too few
# chains is not fixed by less chain training) and never pause the run.
# Mid-eval rows add proxy_links_per_dash_vs_tm13 / proxy_links_per_car_min_vs_tm13 (Chiefs' ReplayProxyDash counter,
# f7ae752: h2h slots wavedashes / chain_dashes per car-minute).
# (V2f launcher header follows)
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
R=${R:-/home/ubuntu/ippo_runs}; X=${X:-$R/exp_V2g}
C=${C:-/home/ubuntu/v2e/src/indococo_ppo_bot}
B0=${B0:-/opt/dlami/nvme/v2/v2g_bin/indococo-train}          # V2g build (build_v2.sh cuda with the v2g drill patch)
BE0=${BE0:-/opt/dlami/nvme/v2/v2g_bin/indococo-train-eval}   # V2g eval build (build_v2.sh cpu)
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
TRAIN_TMPL=${TRAIN_TMPL:-train_v2g.toml}; REWARD_TMPL=${REWARD_TMPL:-v2g.toml}
# V2g: V2d inputs and no link trigger (as deploy for 270-wide); V2e reward chain path on; Galactus port for the drills.
export INDOCOCO_V2E_OBS=0 INDOCOCO_V2E_LINK_TRIGGER=0 INDOCOCO_V2E_CHAIN=${INDOCOCO_V2E_CHAIN:-1} INDOCOCO_GALACTUS_DIR=$GAL_DIR
GUARD_EVERY=${GUARD_EVERY:-500000000}
mkdir -p $X/logs $X/checkpoints $X/opponents
log() { echo "$(date '+%F %T %Z') $*" | tee -a $X/logs/train.log; }
die() { log "FATAL: $*"; exit 1; }
[[ ${STAGE0_OK:-0} == 1 ]] || die "V2g Stage 0 sign-off missing; STAGE0_OK=1 (Emmett approved the launch 2026-12-07: links/armed and gap pass, chains are for training)"
[[ -s $GAL_DIR/galactus_weights.bin ]] || die "no Galactus port weights in $GAL_DIR (the drills need them)"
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
  cp ${ANCHOR_CK:-$START_CK}/actor.bpk $X/anchor/; cp $TM13/actor.bpk $X/opponents/TM13/; cp $TM3/actor.bpk $X/opponents/TM3_final/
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
  if [[ -n ${BASE_SRC:-} ]]; then cp $BASE_SRC $X/logs/v2d_flip_baseline.json || die "BASE_SRC $BASE_SRC"; fi
  if [[ -n $V2B ]]; then mkdir -p $X/opponents/${OPP2_NAME}_eval; cp $V2B/actor.bpk $V2B/stats.toml $X/opponents/${OPP2_NAME}_eval/; fi
  echo "$START_CK $START" > $X/START
  log "V2 start from $START_CK ($START); anchor = ${ANCHOR_CK:-$START_CK} actor; opponents TM13 + TM3_final"
fi
CFG=${CFG:-$X/cfg}; B=${B_RUN:-$X/indococo-train}; BE=${BE_RUN:-$X/indococo-train-eval}
[[ -x $B && -x $BE && -s $CFG/experiments/$TRAIN_TMPL && -s $CFG/experiments/$REWARD_TMPL ]] || die "missing $B / $BE / $CFG templates"
read _ START0 < $X/START
# V2g2: ORIGIN = the parent run's start (a branch keeps its end, lr hold, KL anchor decay, team spirit and gate ages);
# default START0 (V2g behaviour). WARM_REL stays relative to this run's own start.
O=${ORIGIN:-$START0}; END=$((O + STEPS))
printf 'extends = "%s"\n[team]\nspirit_origin = %s.0\n' "$CFG/experiments/$REWARD_TMPL" "$O" > $X/v2_rewards.toml
sim_env() {
  unset RLGYMPPO_SIM_BACKEND RLGYMPPO_RGPU KWI45_SHARE_MESH KWI47_NOLOCK KWI47_PIN KWI47_ONE_GROUP KWI47_STREAM KWI47_NOEVENTS
  case $V2_SIM in
    rocketsim) ;;
    rocketgpu_cuda|rocketgpu_cuda_fullgpu)
      export RLGYMPPO_SIM_BACKEND=$V2_SIM RLGYMPPO_RGPU=1 KWI45_SHARE_MESH=1 KWI47_NOLOCK=1 KWI47_PIN=1 KWI47_ONE_GROUP=1 KWI47_STREAM=1 KWI47_NOEVENTS=1 ;;
    *) die "V2_SIM=$V2_SIM" ;;
  esac
  export RLGYMPPO_KL_ANCHOR=$X/anchor/actor.bpk RLGYMPPO_KL_ANCHOR_COEF=$KL_COEF RLGYMPPO_KL_ANCHOR_T0=$((O + KL_HOLD)) RLGYMPPO_KL_ANCHOR_HALF_LIFE=$KL_HALF
}
h2h() { # n a b games
  ( cd "$MESH_REPO" && unset RLGYMPPO_SIM_BACKEND RLGYMPPO_RGPU && export INDOCOCO_V2E_OBS_AUG=0 && INDOCOCO_TEAM_SIZE=$1 H2H_REWARD_CONFIG=$X/v2_rewards.toml nice -n 19 "$BE" h2h "$2" "$3" "$4" "$EV_THREADS" 2>>$X/logs/eval_fail.log | tail -1 ); }
gal() { # ckpt -> galactus-h2h JSON (1v1, CPU, same env as h2h)
  (( GAL_GAMES > 0 )) || return 0
  ( cd "$MESH_REPO" && unset RLGYMPPO_SIM_BACKEND RLGYMPPO_RGPU && export INDOCOCO_V2E_OBS_AUG=0 && INDOCOCO_TEAM_SIZE=1 nice -n 19 "$BE" galactus-h2h "$1" "$GAL_DIR" "$GAL_GAMES" "$EV_THREADS" 2>>$X/logs/eval_fail.log | tail -1 ); }
drill() { # ckpt set -> galactus-drill JSON (DRILL_EPS episodes, CPU, same env as h2h); DRILL_EPS=0 skips
  (( ${DRILL_EPS:-200} > 0 )) || return 0
  ( cd "$MESH_REPO" && unset RLGYMPPO_SIM_BACKEND RLGYMPPO_RGPU && INDOCOCO_TEAM_SIZE=1 nice -n 19 "$BE" galactus-drill "$1" "$2" "${DRILL_EPS:-200}" "$EV_THREADS" 2>>$X/logs/eval_fail.log | tail -1 ); }
# V2d flip baseline, once: V2d (270-wide -> no trigger, normal controls) vs TM13; the gate compares against side A.
BASE=$X/logs/v2d_flip_baseline.json
if [[ ! -s $BASE ]]; then
  unset RLGYMPPO_DASH_MACRO; grep -qE '^dash_macro = true' $CFG/experiments/$TRAIN_TMPL && export RLGYMPPO_DASH_MACRO=1
  grep -qE '^obs_wheels = true' $CFG/experiments/$TRAIN_TMPL && export INDOCOCO_OBS_WHEELS=1
  log "V2f: V2d flip baseline (V2d vs TM13, $MID_GAMES games per mode, normal controls)"
  v1=$(h2h 1 "$START_CK" "$TM13" "$MID_GAMES"); v2=$(h2h 2 "$START_CK" "$TM13" "$MID_GAMES"); v3=$(h2h 3 "$START_CK" "$TM13" "$MID_GAMES")
  [[ -n $v1 && -n $v2 && -n $v3 ]] || die "V2d flip baseline h2h failed (logs/eval_fail.log)"
  vg=$(gal "$START_CK"); bm=$(drill "$START_CK" musty); bd=$(drill "$START_CK" double_tap)
  echo "{\"ckpt\":\"$START_CK\",\"1v1\":$v1,\"2v2\":$v2,\"3v3\":$v3,\"galactus_1v1\":${vg:-null},\"drill_musty\":${bm:-null},\"drill_double_tap\":${bd:-null}}" > $BASE.tmp && mv $BASE.tmp $BASE
fi
rowf() { # the current mid row to a file, echoes "@path" (a row can exceed the 128 KB single-argument limit)
  printf '%s' "$row" > $X/logs/row_cur.json; echo "@$X/logs/row_cur.json"
}
gate() { # mid.jsonl row -> "ok ..." | "fail <reasons>" (V2g guardrails, Emmett)
  "$PYT" - "$BASE" "$1" "$GATE_FRAC" "$X/logs/metrics.jsonl" "$OPP2_KEY" "$X/logs/mid.jsonl" <<'PY'
import json, sys
a = sys.argv[2]  # "@file" (a mid row is over the 128 KB argv limit since the per-spot drill / split keys)
b, r, frac, mpath, opp = json.load(open(sys.argv[1])), json.load(open(a[1:])) if a[:1] == "@" else json.loads(a), float(sys.argv[3]), sys.argv[4], sys.argv[5]
mids = [json.loads(l) for l in open(sys.argv[6]) if l.strip()] if len(sys.argv) > 6 else []
avg = lambda rows, k: sum(x[k] for x in rows) / len(rows)
base = [b[k] for k in ("1v1", "2v2", "3v3")]
rows = [r[k] for k in ("vs_tm13_1v1", "vs_tm13_2v2", "vs_tm13_3v3") if r.get(k)]
vs = [r[k] for k in (f"vs_{opp}_1v1", f"vs_{opp}_2v2", f"vs_{opp}_3v3") if r.get(k)]
if not rows:
    print("ok no-eval"); sys.exit()
fails = []
d = avg(rows, "dodges_per_car_min_a") / max(avg(base, "dodges_per_car_min_a"), 1e-9)
if d < frac: fails.append(f"dodges {d:.2f}x V2d < {frac}")
k = avg(rows, "kickoff_flip_rate_a") / max(avg(base, "kickoff_flip_rate_a"), 1e-9)
if k < 0.8: fails.append(f"kickoff flips {k:.2f}x V2d < 0.8")
# Emmett (+0.5B, 2026-12-07): vs V2d pooled over the last three mids per mode (wins / decisive games, ~312 games);
# fails only if a pooled mode is under 45%.
last3 = (mids + [r])[-3:] if not mids or mids[-1].get("steps") != r.get("steps") else mids[-3:]
pool = {}
for m in ("1v1", "2v2", "3v3"):
    xs = [x[f"vs_{opp}_{m}"] for x in last3 if x.get(f"vs_{opp}_{m}")]
    wins, dec = sum(x.get("wins", 0) for x in xs), sum(x.get("wins", 0) + x.get("losses", 0) for x in xs)
    if dec:
        pool[m] = wins / dec
w = min(pool.values()) if pool else float("nan")
for m, pw in pool.items():
    if pw < 0.45: fails.append(f"vs V2d {m} pooled {pw:.3f} < 0.45")
share = float("nan")
try:
    last = json.loads(open(mpath).read().strip().splitlines()[-1])
    # shortcut: whole-mix share (chain setters and drills included), not "normal play" only; upgrade with a
    # per-setter RewardShare if the 3% line binds.
    share = float(last.get("RewardShare/chain_dash", "nan"))
except Exception:
    pass
if share == share and share > 0.03: fails.append(f"chain reward share {share:.3f} > 0.03")
msg = f"dodges {d:.3f} kickoff {k:.3f} vs_{opp} pooled {json.dumps({m: round(v, 3) for m, v in pool.items()})} chain_share {share:.4f} at step {r['steps']}"
print(("fail " + "; ".join(fails) + " | " + msg) if fails else "ok " + msg)
PY
}
chain_gate() { # mid.jsonl row, steps since start -> "ok ..." | "fail <reasons>" (Emmett's chain progress gates)
  "$PYT" - "$BASE" "$1" "$2" <<'PY'
import json, sys
a = sys.argv[2]
b, r, rel = json.load(open(sys.argv[1])), json.load(open(a[1:])) if a[:1] == "@" else json.loads(a), int(sys.argv[3])
rows = [r[k] for k in ("vs_tm13_1v1", "vs_tm13_2v2", "vs_tm13_3v3") if r.get(k)]
base = [b[k] for k in ("1v1", "2v2", "3v3")]
if not rows:
    print("ok no-eval"); sys.exit()
avg = lambda xs, k: sum(x[k] for x in xs) / len(xs)
# Per-tick counter (Stage 0 truth, h2h tick_* keys, 2026-12-07); the 8-tick proxy is logged beside it.
ratio = avg(rows, "tick_links_per_car_min_a") / max(avg(base, "tick_links_per_car_min_a"), 1e-9)
l, mean_len = avg(rows, "tick_links_per_car_min_a"), avg(rows, "tick_mean_chain_len_a")
pr = avg(rows, "chain_dashes_per_car_min_a") / max(avg(base, "chain_dashes_per_car_min_a"), 1e-9)
fails = []
need = 3.0 if rel >= 1_000_000_000 else 2.0 if rel >= 500_000_000 else 0.0
if ratio < need: fails.append(f"chains {ratio:.2f}x V2d < {need}x")
if rel >= 1_000_000_000 and mean_len < 1.5: fails.append(f"mean chain length {mean_len:.2f} < 1.5")
msg = f"tick links/car-min {l:.3f} ({ratio:.2f}x V2d) mean chain length {mean_len:.2f} (dodges); proxy {pr:.2f}x V2d at +{rel / 1e9:.2f}B"
print(("fail " + "; ".join(fails) + " | " + msg) if fails else "ok " + msg)
PY
}
halve_chain() { # two failed guard checks: halve chain_dash + chain_seed setter weights in the run's cfg copy
  "$PYT" - "$CFG/experiments/$TRAIN_TMPL" "${HALVE_KINDS:-chain_dash|chain_seed}" <<'PY'
import re, sys
p = sys.argv[1]; t = open(p).read()
blocks = t.split("[[state_setters]]")
for i, blk in enumerate(blocks):
    if re.search(r'^kind = "(%s)"' % sys.argv[2], blk, re.M):
        blocks[i] = re.sub(r'^weight = ([0-9.]+)', lambda m: f"weight = {float(m.group(1)) / 2:.4f}", blk, count=1, flags=re.M)
open(p, "w").write("[[state_setters]]".join(blocks))
PY
}
tandem_tune() { # V2h: keep Team/Within 600 share (mean of @2v2 and @3v3 over the chunk's last $1 metric rows) in 5-8% by scaling the
  # reward template's [weights] tandem x1.5 above 8% / x0.67 below 5% (clamp 0.25..8); applies from the next chunk (re-rendered). TANDEM_TUNE=1.
  [[ ${TANDEM_TUNE:-0} == 1 ]] || return 0
  "$PYT" - "$X/logs/metrics.jsonl" "$CFG/experiments/$REWARD_TMPL" "$X/logs/tandem_tune.jsonl" "$1" <<'PY'
import json, re, sys, time
mp, tp, lp, n = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
rows = []
for l in open(mp).read().splitlines()[-n:]:
    try: rows.append(json.loads(l))
    except ValueError: pass
v = [x[k] for x in rows for k in ("Team/Within 600 share @2v2", "Team/Within 600 share @3v3") if k in x]
if not v:
    sys.exit(0)
share = sum(v) / len(v)
t = open(tp).read()
m = re.search(r'^tandem = ([0-9.]+)', t, re.M)
if not m:
    sys.exit(0)
w = float(m.group(1)); w2 = min(8.0, w * 1.5) if share > 0.08 else max(0.25, w * 0.67) if share < 0.05 else w
if w2 != w:
    open(tp, "w").write(t[:m.start(1)] + f"{w2:.3f}" + t[m.end(1):])
open(lp, "a").write(json.dumps({"time": time.strftime("%F %T"), "rows": len(rows), "within600_share": share, "tandem_from": w, "tandem_to": w2}) + "\n")
print(f"tandem tune: within-600 share {share:.4f}, weight {w} -> {w2}")
PY
}
while :; do
  now=$(steps_in $X/checkpoints/$(latest)); (( now >= END )) && break
  [[ -e $X/PAUSED ]] && die "paused: $(cat $X/PAUSED) (remove $X/PAUSED to resume)"
  f=$(free_gb /); (( f >= MIN_ROOT_GB )) || die "low disk: / ${f}G < ${MIN_ROOT_GB}G"
  f=$(free_gb /opt/dlami/nvme); (( f >= MIN_FREE_GB )) || die "low disk: nvme ${f}G < ${MIN_FREE_GB}G"
  stop=$(( now + CHUNK )); (( stop > END )) && stop=$END
  left=$(( (stop - now + TPI - 1) / TPI ))
  sed -e "s|@RUN@|$X|g" -e "s|@ITERATIONS@|$left|" -e "s|@WARM@|$((START0 + WARM_REL))|" -e "s|@HOLD@|$((O + HOLDREL))|" -e "s|@KEEP@|$KEEP|" \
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
  # V2g Galactus drill eval (scripted playback then the port; Chiefs' seeds, 1v1): concede / touch-first per set.
  dm=$(drill "$ck" musty); dd=$(drill "$ck" double_tap)
  row="{\"steps\":$now,\"ckpt\":\"$ck\",\"vs_tm13_1v1\":${r1:-null},\"vs_tm13_2v2\":${r2:-null},\"vs_tm13_3v3\":${r3:-null}$vb,\"vs_galactus_1v1\":${g1:-null},\"drill_musty\":${dm:-null},\"drill_double_tap\":${dd:-null}}"
  # Chiefs' proxy (h2h slots since f7ae752): links per dash landing and links per car-minute, side A vs TM13.
  px=$("$PYT" -c 'import json,sys; a=sys.argv[1]; r=json.load(open(a[1:])) if a[:1]=="@" else json.loads(a); rows=[r[k] for k in ("vs_tm13_1v1","vs_tm13_2v2","vs_tm13_3v3") if r.get(k)]; w=sum(x["wavedashes_per_car_min_a"] for x in rows); c=sum(x["chain_dashes_per_car_min_a"] for x in rows); t=sum(x.get("tick_links_per_car_min_a",0) for x in rows); n=sum(x.get("tick_mean_chain_len_a",0) for x in rows); print(json.dumps({"proxy_links_per_dash_vs_tm13": c / w if w else None, "proxy_links_per_car_min_vs_tm13": c / len(rows) if rows else None, "tick_links_per_car_min_vs_tm13": t / len(rows) if rows else None, "tick_mean_chain_len_vs_tm13": n / len(rows) if rows else None}))' "$(rowf)")
  [[ -n $px ]] && row="${row%\}},${px#\{}"
  # Dodge split (h2h dodge_split_a: A = link-like floor-pose dodges within 0.6 s of a landing, B = others; the full block
  # stays inside vs_tm13_*; this adds the per-mode n / links / landed / pop-off / fwd-diag share). Needs the eval binary built
  # with src/dodge_split.rs; an older binary has no dodge_split_a and the key comes out {}.
  ds=$("$PYT" "$C/tools/dodge_split_table.py" --row "$(rowf)" 2>>$X/logs/eval_fail.log)
  [[ -n $ds ]] && row="${row%\}},${ds#\{}"
  echo "$row" >> $X/logs/mid.jsonl
  log "V2 chunk done at $now"
  tt=$(tandem_tune $left) && [[ -n $tt ]] && log "V2h: $tt"
  if (( (now - O) / GUARD_EVERY > $(cat $X/logs/guard_last 2>/dev/null || echo 0) )); then
    echo $(( (now - O) / GUARD_EVERY )) > $X/logs/guard_last
    cg=$(chain_gate "$(rowf)" $((now - O))); log "V2g chain gates: $cg"
    [[ $cg == fail* ]] && echo $(( $(cat $X/logs/chain_gate_fails 2>/dev/null || echo 0) + 1 )) > $X/logs/chain_gate_fails
    g=$(gate "$(rowf)"); log "V2g guardrails: $g"
    if [[ $g == fail* ]]; then
      nf=$(( $(cat $X/logs/guard_fails 2>/dev/null || echo 0) + 1 )); echo $nf > $X/logs/guard_fails
      if (( nf >= 2 )); then halve_chain; echo 0 > $X/logs/guard_fails; log "V2g: two guardrail failures -> chain setter weights halved"; fi
    fi
  fi
done
touch $X/TRAIN_DONE; log "V2 finished at $now. No automatic follow-up."
