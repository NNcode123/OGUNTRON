#include <cuda/gpu_itr.cuh>
#include <cuda/cuda_utils.hpp>


namespace gpu_itr {



    template <typename U, typename V, typename R> 

    __global__ void matmul(TensorItr<U> a, TensorItr<V> b, TensorItr<R> out, size_t out_size, size_t M, size_t N, size_t K);







} // gpu_itr