#pragma once

#include <cuda_runtime_api.h>
#include <cuda_runtime.h>
#include <source_location>
#include <stdexcept>
#include <string>


#ifdef __CUDACC__
#define OGU_CUDA_RESTRICT __restrict__
#else
#ifdef _WIN32
#define OGU_CUDA_RESTRICT __restrict
#else
#define OGU_CUDA_RESTRICT __restrict__
#endif
#endif

#ifndef MODE
#define MODE 0
#endif

#if MODE != 0 && MODE != 1
#error "MODE must be either 0 or 1"
#endif

#define OGUML_DEBUG_MODE MODE

#define THREADS_X 256
#define THREADS_Y 1
#define NUMWARPS THREADS_X/32
#define MAXBLOCKS 65535

#define CUDA_CHECK(cond)                                                                           \
    do                                                                                             \
    {                                                                                              \
        const cudaError_t err = (cond);                                                            \
        if (err != cudaSuccess)                                                                    \
        {                                                                                          \
            throw std::runtime_error(std::string("CUDA call '") + #cond + "' failed at line " +    \
            std::to_string(__LINE__) + ": " + cudaGetErrorString(err) + "at function call");\
        }\
    } while (0)\




inline void* allocate_aligned_cuda(std::size_t bytes, std::size_t alignment)
{
    void* ptr;
    const std::size_t aligned_bytes =
        (bytes + alignment - 1) & ~(alignment - 1);
    CUDA_CHECK(cudaMalloc(&ptr, aligned_bytes));

    if (ptr == nullptr)
    {
        throw std::bad_alloc();
    }

    return ptr;
}

inline void aligned_free_cuda(void* ptr)
{

    CUDA_CHECK(cudaFree(ptr));
}

inline void memcpy_gpu_to_cpu(void* cpu_ptr, const void* ptr, size_t size)
{
    CUDA_CHECK(cudaMemcpy(cpu_ptr, ptr, size, cudaMemcpyDeviceToHost));
}

inline void memcpy_cpu_to_gpu(void* gpu_ptr, const void* ptr, size_t size)
{
    CUDA_CHECK(cudaMemcpy(gpu_ptr, ptr, size, cudaMemcpyHostToDevice));
}

