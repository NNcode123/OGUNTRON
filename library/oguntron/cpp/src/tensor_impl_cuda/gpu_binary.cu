#include <library/oguntron/cpp/include/cuda/tensor_itr.cuh>
#include <library/oguntron/cpp/include/cuda/binary.cuh>
#include <library/oguntron/cpp/include/cuda/cuda_utils.hpp>

namespace gpu_itr {


    template <typename U, typename V, typename R, typename BinaryOp>

    __global__ void binary_impl(TensorItr<U> a, TensorItr<V> b, TensorItr<R> out, size_t output_size, BinaryOp op) {

        size_t pos = blockDim.x * blockIdx.x + threadIdx.x;

        if (pos >= output_size) {

            return;

        }

        U* OGU_CUDA_RESTRICT a_ptr = a.index(pos);

        V* OGU_CUDA_RESTRICT b_ptr = b.index(pos);

        R* OGU_CUDA_RESTRICT out_ptr = out.buffer;

        out_ptr[pos] = op(*a_ptr, *b_ptr);
    }

    template <typename U, typename V, typename BinaryOp>
    cudaError_t launch_binary(TensorItr<U> a,
                              TensorItr<V> b,
                              TensorItr<binary_result_t<U, V>> out,
                              size_t output_size,
                              BinaryOp op)
    {
        if (output_size == 0)
        {
            return cudaSuccess;
        }

        const size_t required_blocks =
            output_size / (THREADS_X * THREADS_Y) +
            static_cast<size_t>(output_size % (THREADS_X * THREADS_Y) != 0);
        if (required_blocks > MAXBLOCKS)
        {
            return cudaErrorInvalidConfiguration;
        }
        const dim3 blocks(static_cast<unsigned int>(required_blocks), 1, 1);
        const dim3 threads(THREADS_X, THREADS_Y, 1);
        binary_impl<<<blocks, threads>>>(a, b, out, output_size, op);
        CUDA_CHECK(cudaGetLastError());
        return cudaSuccess;
    }

}