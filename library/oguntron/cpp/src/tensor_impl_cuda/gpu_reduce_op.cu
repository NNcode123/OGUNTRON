#include <cuda/gpu_itr.cuh>
#include <cuda/reduce.cuh>
#include <cuda/cuda_utils.hpp>

namespace gpu_itr
{

   


    template <typename T, typename ReduceOp> 
    __global__ void reduce_impl(
        TensorItr<T> a, 
        TensorItr<T> out,
        ReducePlan plan,
        size_t a_size,
        size_t out_size,
        ReduceOp op
    ) {


        





    }

    template <typename T,  typename ReduceOp>

    void launch_reduce_kernel(
        TensorItr<T> a, 
        TensorItr<T> out,
        ReducePlan plan,
        size_t a_size,
        size_t out_size,
        ReduceOp op
    ) {


    }

} // namespace gpu_itr
// namespace gpu_itr