#!/usr/bin/env bash
# V2g2 (EXPERIMENTS.md "V2g2"; Emmett 2026-12-07) = V2g continued from a V2g checkpoint with v2g2.toml (2nd+ link
# bonus held until back down, z <= 40) and train_v2g2.toml (= train_v2g.toml). Everything else as V2g, on V2g's clock:
#   - init START_CK = the V2g checkpoint (actor + critic + stats; optimizers fresh as every START_CK; no critic-only
#     warm-up: WARM_REL=0), KL anchor = V2g's anchor (the V2d actor), ORIGIN = V2g's start 74841200000 so the end
#     (79841.2M), lr hold (78841.2M), KL decay start (75341.2M), team spirit origin and the +0.5B / +1B gate ages match V2g
#   - V2d flip baseline copied from exp_V2g (same V2d 74841M), second opponent V2d (exp_V2g/opponents/V2d_eval)
#   - guard_last pre-set so the first guardrail check comes at the next 0.5B boundary after the branch point
#   tmux new -d -s v2g2 "START_CK=<exp_V2g ckpt> STAGE0_OK=1 B0=<cuda bin> BE0=<eval bin> C=<src>/indococo_ppo_bot bash \$C/experiments/v2g2_launch.sh"
set -u
R=${R:-/home/ubuntu/ippo_runs}; G=${G:-$R/exp_V2g}
export X=${X:-$R/exp_V2g2}
export START_CK=${START_CK:?set START_CK to the V2g checkpoint to branch from}
export ORIGIN=${ORIGIN:-74841200000} ANCHOR_CK=${ANCHOR_CK:-$G/anchor} BASE_SRC=${BASE_SRC:-$G/logs/v2d_flip_baseline.json}
export V2B=${V2B:-$G/opponents/V2d_eval} OPP2_NAME=${OPP2_NAME:-V2d} WARM_REL=${WARM_REL:-0}
export TRAIN_TMPL=${TRAIN_TMPL:-train_v2g2.toml} REWARD_TMPL=${REWARD_TMPL:-v2g2.toml}
GUARD_EVERY=${GUARD_EVERY:-500000000}
for f in actor.bpk critic.bpk stats.toml; do [[ -s $START_CK/$f ]] || { echo "START_CK $START_CK has no $f"; exit 1; }; done
[[ -s $ANCHOR_CK/actor.bpk && -s $BASE_SRC && -s $V2B/actor.bpk ]] || { echo "missing anchor / baseline / V2d opponent"; exit 1; }
mkdir -p $X/logs
s=$(sed -nE 's/^cumulative_timesteps = ([0-9]+)/\1/p' $START_CK/stats.toml)
[[ -s $X/logs/guard_last ]] || echo $(( (s - ORIGIN) / GUARD_EVERY )) > $X/logs/guard_last
exec bash "$(dirname "${BASH_SOURCE[0]}")/v2g_launch.sh"
