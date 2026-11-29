#!/bin/bash
cd /opt/dlami/nvme/kwi37
export CUDA_HOME=$PWD/cuda128 PATH=$PWD/cuda128/bin:$PATH CARL_CUDA_ARCHITECTURES=89 CMAKE_BUILD_PARALLEL_LEVEL=6 MAX_JOBS=6
[ -d venv ] || python3 -m venv venv
V=venv/bin
nice -n 19 $V/pip install -q torch==2.9.0 --index-url https://download.pytorch.org/whl/cu128
nice -n 19 $V/pip install -q "numpy==1.26.4" "gymnasium>=1.0" pybind11 "cmake>=3.24" "setuptools>=77" wheel
grep -n "CARL_CUDA_ARCH\|CMAKE_CUDA_ARCH" CARL/setup.py | head
nice -n 19 $V/pip install -v --no-build-isolation --no-deps ./CARL > build_carl_pip.log 2>&1
echo CARL_BUILD_EXIT=$?
$V/python -c "import torch,carl;print(torch.__version__, torch.cuda.get_device_name(0), carl.__file__)"
