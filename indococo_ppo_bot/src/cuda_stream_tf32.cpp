// Host-side LibTorch CUDA stream and TF32 helpers for async collection and league forwards.
//
// TF32 is a process-wide cuBLAS/cuDNN flag. League forwards disable it only while
// launching their own kernels, then restore the previous value so learner updates
// keep their configured precision. Streams are per calling thread so collector
// pools can overlap without sharing the default stream.

#include <ATen/Context.h>

#if defined(INDOCOCO_LIBTORCH_CUDA)
#include <c10/cuda/CUDAStream.h>
#endif

extern "C" {

int torch_cuda_allow_tf32_cublas() {
    return at::globalContext().allowTF32CuBLAS() ? 1 : 0;
}

void torch_cuda_set_allow_tf32_cublas(int enabled) {
    at::globalContext().setAllowTF32CuBLAS(enabled != 0);
}

int torch_cuda_allow_tf32_cudnn() {
    return at::globalContext().allowTF32CuDNN() ? 1 : 0;
}

void torch_cuda_set_allow_tf32_cudnn(int enabled) {
    at::globalContext().setAllowTF32CuDNN(enabled != 0);
}

void* torch_cuda_stream_create(int device) {
#if defined(INDOCOCO_LIBTORCH_CUDA)
    if (!at::globalContext().hasCUDA()) {
        return nullptr;
    }
    try {
        auto stream = c10::cuda::getStreamFromPool(false, device);
        return new c10::cuda::CUDAStream(stream);
    } catch (...) {
        return nullptr;
    }
#else
    (void)device;
    return nullptr;
#endif
}

// `high != 0` requests a high-priority stream from the same pool.
void* torch_cuda_stream_create_priority(int device, int high) {
#if defined(INDOCOCO_LIBTORCH_CUDA)
    if (!at::globalContext().hasCUDA()) {
        return nullptr;
    }
    try {
        auto stream = c10::cuda::getStreamFromPool(high != 0, device);
        return new c10::cuda::CUDAStream(stream);
    } catch (...) {
        return nullptr;
    }
#else
    (void)device;
    (void)high;
    return nullptr;
#endif
}

void torch_cuda_stream_set(void* stream) {
#if defined(INDOCOCO_LIBTORCH_CUDA)
    if (stream != nullptr) {
        c10::cuda::setCurrentCUDAStream(*static_cast<c10::cuda::CUDAStream*>(stream));
    }
#else
    (void)stream;
#endif
}

// Put this thread back on the device default stream. League forwards switch
// to a side stream and call this before the collector's own stream is
// reapplied, so a thread that has no collector stream stays on the default.
void torch_cuda_stream_restore_default(int device) {
#if defined(INDOCOCO_LIBTORCH_CUDA)
    if (!at::globalContext().hasCUDA()) {
        return;
    }
    auto stream = c10::cuda::getDefaultCUDAStream(static_cast<c10::DeviceIndex>(device));
    c10::cuda::setCurrentCUDAStream(stream);
#else
    (void)device;
#endif
}

}
