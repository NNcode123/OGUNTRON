#pragma once

#include <library/oguntron/cpp/include/cuda/tensor_itr.cuh>


namespace gpu_itr {

    
#ifdef __CUDACC__
    template <typename T, typename ReduceOp> 
    __global__ void reduce_block_accum_impl(
        TensorItr<T> a, 
        TensorItr<T> out,
        size_t a_size,
        size_t out_size,
        ReducePlan plan,
        ReduceOp op
    );

    template <typename T, typename ReduceOp>

    __global__ void reduce_warp_impl(
        TensorItr<T> a, 
        TensorItr<T> out,
        size_t a_size,
        size_t out_size,
        ReducePlan plan,
        ReduceOp op
    );
#endif

    template <typename T,  typename ReduceOp>

    void launch_reduce_kernel(
        TensorItr<T> a, 
        TensorItr<T> out,
        size_t a_size,
        size_t out_size,
        ReducePlan plan,
        ReduceOp op
    );

    struct SumOp
    {
        template <typename T = float>
#ifdef __CUDACC__
        __host__ __device__
#endif
        T identity() const
        {
            return T{0};
        }

        template <typename T>
#ifdef __CUDACC__
        __host__ __device__
#endif
        T combine(T left, T right) const
        {
            return left + right;
        }
    };



}