#!/usr/bin/env bash
# V2h (Emmett's V2h CONSOLIDATED SPEC, 2026-12-11; Gene's go 12:04 AM ET) = V2g's launch from the V2d checkpoint with
# v2h.toml (entry pay halved, guarded two-wheel landing bonus, tandem penalty; on v2g2.toml's phantom-fixed link counter and
# z<=40 hold) and train_v2h.toml (chain_seed at 15%, half the drills vs the live Galactus port, goal-side carry term).
# Everything else as V2g / V2g2 on V2g's clock (ORIGIN = V2d's start 74841200000: end 79841.2M, lr hold, KL anchor decay,
# team spirit origin and the +0.5B / +1B gate ages match V2g2):
#   - init START_CK = the V2d checkpoint (actor + critic + stats; optimizers fresh), critic-only warm-up WARM_REL (V2g default
#     20M, the new reward terms need it), KL anchor = the V2d actor
#   - V2d flip baseline copied from exp_V2g, second opponent V2d (exp_V2g/opponents/V2d_eval)
#   - a failed guard halves only the chain_dash setter (HALVE_KINDS=chain_dash), never chain_seed (V2g2's 15% fell to 9.3% that way)
#   - TANDEM_TUNE=1: per chunk, Team/Within 600 share is steered into 5-8% through the tandem weight (logs/tandem_tune.jsonl)
#   tmux new -d -s v2h "START_CK=<V2d ckpt> STAGE0_OK=1 B0=<cuda bin> BE0=<eval bin> C=<src>/indococo_ppo_bot bash \$C/experiments/v2h_launch.sh"
set -u
R=${R:-/home/ubuntu/ippo_runs}; G=${G:-$R/exp_V2g}
export X=${X:-$R/exp_V2h}
export START_CK=${START_CK:?set START_CK to the V2d checkpoint (init + KL anchor)}
export ORIGIN=${ORIGIN:-74841200000} ANCHOR_CK=${ANCHOR_CK:-$START_CK} BASE_SRC=${BASE_SRC:-$G/logs/v2d_flip_baseline.json}
export V2B=${V2B:-$G/opponents/V2d_eval} OPP2_NAME=${OPP2_NAME:-V2d}
export TRAIN_TMPL=${TRAIN_TMPL:-train_v2h.toml} REWARD_TMPL=${REWARD_TMPL:-v2h.toml}
export HALVE_KINDS=${HALVE_KINDS:-chain_dash} TANDEM_TUNE=${TANDEM_TUNE:-1}
for f in actor.bpk critic.bpk stats.toml; do [[ -s $START_CK/$f ]] || { echo "START_CK $START_CK has no $f"; exit 1; }; done
[[ -s $BASE_SRC && -s $V2B/actor.bpk ]] || { echo "missing V2d baseline / opponent"; exit 1; }
s=$(sed -nE 's/^cumulative_timesteps = ([0-9]+)/\1/p' $START_CK/stats.toml)
[[ $s == "$ORIGIN" ]] || { echo "START_CK is at $s, not V2d's start $ORIGIN"; exit 1; }
exec bash "$(dirname "${BASH_SOURCE[0]}")/v2g_launch.sh"
