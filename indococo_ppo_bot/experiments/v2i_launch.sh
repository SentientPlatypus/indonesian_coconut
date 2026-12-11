#!/usr/bin/env bash
# V2i (Emmett Johnson's distillation spec, 2026-12-11; Gene's go "when ur done just start v2i") = V2h's launch warm-started
# from V2h's latest checkpoint (actor + critic + stats; optimizers fresh) with train_v2i.toml (= train_v2h.toml + [distill])
# and V2h's rewards (v2h.toml). Everything else as V2h on V2g's clock: ORIGIN = V2d's start 74841200000 (end 79841.2M,
# lr hold, KL anchor decay, team spirit, +0.5B / +1B gate ages), KL anchor = the V2d actor (exp_V2h/anchor), second
# opponent V2d, V2d flip baseline, HALVE_KINDS=chain_dash, TANDEM_TUNE=1. WARM_REL=0: V2h's critic already fits these
# rewards. Mid-evals are plain PPO (h2h / galactus / drill evals with the CPU eval binary; no teacher, no search override).
#   tmux new -d -s v2i "START_CK=<V2h ckpt> STAGE0_OK=1 B0=<cuda bin> BE0=<eval bin> C=<src>/indococo_ppo_bot bash \$C/experiments/v2i_launch.sh"
set -u
R=${R:-/home/ubuntu/ippo_runs}; G=${G:-$R/exp_V2g}; H=${H:-$R/exp_V2h}
export X=${X:-$R/exp_V2i}
export START_CK=${START_CK:?set START_CK to the V2h checkpoint (warm start)}
export ORIGIN=${ORIGIN:-74841200000} ANCHOR_CK=${ANCHOR_CK:-$H/anchor} BASE_SRC=${BASE_SRC:-$G/logs/v2d_flip_baseline.json}
export V2B=${V2B:-$G/opponents/V2d_eval} OPP2_NAME=${OPP2_NAME:-V2d}
export TRAIN_TMPL=${TRAIN_TMPL:-train_v2i.toml} REWARD_TMPL=${REWARD_TMPL:-v2h.toml}
export HALVE_KINDS=${HALVE_KINDS:-chain_dash} TANDEM_TUNE=${TANDEM_TUNE:-1} WARM_REL=${WARM_REL:-0}
for f in actor.bpk critic.bpk stats.toml; do [[ -s $START_CK/$f ]] || { echo "START_CK $START_CK has no $f"; exit 1; }; done
[[ -s $ANCHOR_CK/actor.bpk ]] || { echo "ANCHOR_CK $ANCHOR_CK has no actor.bpk"; exit 1; }
[[ -s $BASE_SRC && -s $V2B/actor.bpk ]] || { echo "missing V2d baseline / opponent"; exit 1; }
s=$(sed -nE 's/^cumulative_timesteps = ([0-9]+)/\1/p' $START_CK/stats.toml)
(( s > ORIGIN )) || { echo "START_CK is at $s, not past V2d's start $ORIGIN (expected a V2h checkpoint)"; exit 1; }
exec bash "$(dirname "${BASH_SOURCE[0]}")/v2g_launch.sh"
