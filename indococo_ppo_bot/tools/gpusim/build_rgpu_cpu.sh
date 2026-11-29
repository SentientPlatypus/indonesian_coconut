#!/bin/bash
cd /opt/dlami/nvme/kwi37/RocketGPU
export PATH=/opt/dlami/nvme/kwi37/ispc-v1.32.0-linux/bin:/opt/dlami/nvme/kwi37/venv/bin:$PATH
export ROCKETGPU_COLLISION_MESH_DIR=/opt/dlami/nvme/rocketgpu_bench/collision_meshes CMAKE_BUILD_PARALLEL_LEVEL=3
PY=/opt/dlami/nvme/kwi37/venv/bin/python
# 1) plain ISPC build (gcc 13, native arch)
nice -n 19 cmake -S . -B build_cpu_ispc -DCMAKE_BUILD_TYPE=Release -DROCKETGPU_USE_CUDA=OFF -DROCKETGPU_BUILD_PYTHON=ON -DROCKETGPU_BUILD_BENCH=ON -DPython_EXECUTABLE=$PY -Dpybind11_DIR=$($PY -m pybind11 --cmakedir) && nice -n 19 cmake --build build_cpu_ispc -j3
echo ISPC_BUILD_EXIT=$?
# 2) GCC PGO build (README: fastest CPU build is profile-guided; README uses clang, gcc path is supported by the script)
nice -n 19 tools/pgo_build.sh build_cpu_pgo -DROCKETGPU_USE_CUDA=OFF -DROCKETGPU_BUILD_BENCH=ON -DPython_EXECUTABLE=$PY -Dpybind11_DIR=$($PY -m pybind11 --cmakedir)
echo PGO_BUILD_EXIT=$?
