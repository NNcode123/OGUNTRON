#pragma once

#include <cstddef>
#include <cstdint>
#include <cuda/gpu_itr.cuh>
#include <cuda/cuda_utils.hpp>


namespace gpu_itr {



#ifdef __CUDACC__
    template <typename U, typename V, typename R> 

    __global__ void matmul(TensorItr<U> a,
                           TensorItr<V> b,
                           TensorItr<R> out,
                           size_t out_size,
                           size_t M,
                           size_t N,
                           size_t K,
                           int64_t stride_a_1,
                           int64_t stride_a_2,
                           int64_t stride_b_1,
                           int64_t stride_b_2);
#endif

    template <typename U, typename V, typename R>
    void launch_matmul(TensorItr<U> a,
                       TensorItr<V> b,
                       TensorItr<R> out,
                       size_t out_size,
                       size_t M,
                       size_t N,
                       size_t K,
                       int64_t stride_a_1,
                       int64_t stride_a_2,
                       int64_t stride_b_1,
                       int64_t stride_b_2);







} // gpu_itr