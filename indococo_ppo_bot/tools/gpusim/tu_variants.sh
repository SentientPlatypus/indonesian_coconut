#!/bin/bash
cd /opt/dlami/nvme/kwi37/RocketGPU/build_cuda128
NV=/opt/dlami/nvme/kwi37/cuda128/bin/nvcc
base="-forward-unknown-to-host-compiler -DROCKETGPU_USE_CUDA=1 --options-file CMakeFiles/rocketgpu.dir/includes_CUDA.rsp -O3 -DNDEBUG -Xcompiler=-fPIC -ffp-contract=off --fmad=false -x cu -c cuda_split/rocketgpu_cuda_world.cu"
v() { n=$1; shift; s=$(date +%s); nice -n 19 $NV $base "$@" -o /tmp/kwi37_tu_$n.o > ../../tu_$n.log 2>&1; echo "$n exit=$? secs=$(( $(date +%s)-s ))" >> ../../tu_variants.out; }
v sm120 -std=c++17 "--generate-code=arch=compute_120,code=[sm_120]"
v cxx20 -std=c++20 "--generate-code=arch=compute_89,code=[sm_89]"
v sm89_O1dev -std=c++17 "--generate-code=arch=compute_89,code=[sm_89]" -Xcicc -O1
echo ALLDONE >> ../../tu_variants.out
