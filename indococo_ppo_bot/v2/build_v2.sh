#!/usr/bin/env bash
# V2 trainer builds (EC2 defaults; override ENV_SH / CUDA / ARCH / TGT_ROOT on another machine, e.g. ARCH=120 on the 5080):
#   build_v2.sh cuda   RocketGPU CUDA batch backend, features torch,kwi45_cpu_pred -> PPO training (rocketgpu_cuda)
#   build_v2.sh cpu    RocketGPU CPU, features torch,ripple -> v2-dagger collection, ripple-h2h / h2h evals
# ENV_SH must export LIBTORCH, LD_LIBRARY_PATH, LIBTORCH_BYPASS_VERSION_CHECK, the cargo toolchain and
# ROCKETGPU_COLLISION_MESH_DIR (EC2: /opt/dlami/nvme/kwi45/src/env.sh). Run v2/setup_third_party.sh first.
set -uo pipefail
B=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
WHAT=${1:?cuda|cpu}
ENV_SH=${ENV_SH:-/opt/dlami/nvme/kwi45/src/env.sh}
CUDA=${CUDA:-/opt/dlami/nvme/kwi37/cuda128}
ARCH=${ARCH:-89}
TGT_ROOT=${TGT_ROOT:-$HOME/v2}
[[ -e $B/third_party/indococo-ppo/.v2_patched && -e $B/third_party/RocketGPU/.v2_patched ]] || { echo "run v2/setup_third_party.sh first"; exit 1; }
source "$ENV_SH"
unset ROCKETGPU_RS_FORCE_CUDA ROCKETGPU_RS_CUDA_ARCH KWI46_CMAKE_DEFS
case $WHAT in
  cuda) export CARGO_TARGET_DIR=$TGT_ROOT/target_cuda FEATS=${FEATS:-torch,kwi45_cpu_pred}
        export CUDA_PATH=$CUDA CUDA_HOME=$CUDA PATH=$CUDA/bin:$PATH ROCKETGPU_RS_FORCE_CUDA=1 ROCKETGPU_RS_CUDA_ARCH=$ARCH \
               "ROCKETGPU_RS_CUDA_FLAGS=-Xcicc -nvvm-version=nvvm-latest" ROCKETGPU_RS_CUDA_COMPILER=$CUDA/bin/nvcc ROCKETGPU_RS_CUDA_ROOT=$CUDA ;;
  cpu)  export CARGO_TARGET_DIR=$TGT_ROOT/target_cpu FEATS=${FEATS:-torch,ripple} ;;
  *) echo "usage: build_v2.sh cuda|cpu"; exit 1 ;;
esac
cd "$B"
s=$(date +%s)
CMAKE_BUILD_PARALLEL_LEVEL=${JOBS:-12} nice -n 19 cargo build --release --features "$FEATS" --bin indococo-train -j "${JOBS:-12}" 2>&1 \
  | grep -v "^warning\|^ *|\|^ *=\|^$" | grep -B2 -A14 "^error" | head -120
ec=${PIPESTATUS[0]}
echo "BUILD $WHAT EXIT $ec secs=$(( $(date +%s) - s )) $(date -u +%FT%TZ)"
[[ $ec == 0 ]] && md5sum "$CARGO_TARGET_DIR/release/indococo-train"
exit $ec
