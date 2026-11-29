#!/bin/bash
cd /opt/dlami/nvme/kwi37/RocketGPU
CU=/opt/dlami/nvme/kwi37/cuda128
export PATH=$CU/bin:/opt/dlami/nvme/kwi37/ispc-v1.32.0-linux/bin:$PATH
PY=/opt/dlami/nvme/kwi37/venv/bin/python
nice -n 19 cmake -S . -B build_cuda128_sm120 -DCMAKE_BUILD_TYPE=Release -DROCKETGPU_USE_CUDA=ON -DROCKETGPU_BUILD_PYTHON=ON -DROCKETGPU_BUILD_BENCH=ON -DCMAKE_CUDA_ARCHITECTURES=120 -DCMAKE_CUDA_COMPILER=$CU/bin/nvcc -DCUDAToolkit_ROOT=$CU -DPython_EXECUTABLE=$PY -Dpybind11_DIR=$($PY -m pybind11 --cmakedir) && nice -n 19 cmake --build build_cuda128_sm120 -j3
echo SM120_BUILD_EXIT=$?
