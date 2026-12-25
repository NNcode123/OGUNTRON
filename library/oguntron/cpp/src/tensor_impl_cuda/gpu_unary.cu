#include <library/oguntron/cpp/include/cuda/tensor_itr.cuh>
#include <library/oguntron/cpp/include/cuda/unary.cuh>
#include <library/oguntron/cpp/include/cuda/cuda_utils.hpp>
#include <library/oguntron/cpp/Tensor/Tensor.hpp>

#include <stdexcept>

namespace gpu_itr
{

   template <typename U>

    __global__ void copy_impl(TensorItr<U> a, TensorItr<U> out, size_t output_size) {
        size_t pos = blockDim.x * blockIdx.x + threadIdx.x;

        if (pos >= output_size) {
            return;
        }

        U* a_ptr = a.offset_at_index(pos, a.dim, a.strides, static_cast<int>(a.ndim));

        out.buffer[pos] = *a_ptr;

    }

    template <typename U>
    void launch_copy(TensorItr<U> input, TensorItr<U> output, size_t output_size)
    {
        if (output_size == 0)
        {
            return;
        }

        const size_t blocks =
            output_size / (THREADS_X * THREADS_Y) +
            static_cast<size_t>(output_size % (THREADS_X * THREADS_Y) != 0);
        if (blocks > MAXBLOCKS)
        {
            throw std::length_error("CUDA copy launch exceeds MAXBLOCKS");
        }
        copy_impl<<<dim3(static_cast<unsigned int>(blocks), 1, 1),
                    dim3(THREADS_X, THREADS_Y, 1)>>>(
            input, output, output_size);
        CUDA_CHECK(cudaGetLastError());
    }

    template <typename U, typename UnaryOp>

    __global__ void unary_op_impl(TensorItr<U> a, TensorItr<U> out, size_t output_size, UnaryOp op) {
        size_t pos = blockDim.x * blockIdx.x + threadIdx.x;

        if (pos >= output_size) {
            return;
        }

        U* a_ptr = a.offset_at_index(pos, a.dim, a.strides, static_cast<int>(a.ndim));

        out.buffer[pos] = op(*a_ptr);

    }

    template <typename U, typename UnaryOp>
    void launch_unary(
        TensorItr<U> input, TensorItr<U> output, size_t output_size, UnaryOp op)
    {
        if (output_size == 0)
        {
            return;
        }

        const size_t blocks =
            output_size / (THREADS_X * THREADS_Y) +
            static_cast<size_t>(output_size % (THREADS_X * THREADS_Y) != 0);
        if (blocks > MAXBLOCKS)
        {
            throw std::length_error("CUDA unary launch exceeds MAXBLOCKS");
        }
        unary_op_impl<<<static_cast<unsigned int>(blocks),
                        dim3(THREADS_X, THREADS_Y, 1)>>>(
            input, output, output_size, op);
        CUDA_CHECK(cudaGetLastError());
    }

template <typename T>
__global__ void fill_kernel(TensorItr<T> output, std::size_t count, T value)
{
    const std::size_t start =
        static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t stride =
        static_cast<std::size_t>(blockDim.x) * gridDim.x;
    for (std::size_t index = start; index < count; index += stride)
    {
        *output.offset_at_index(
            index, output.dim, output.strides, static_cast<int>(output.ndim)) = value;
    }
}

template <typename T>
void launch_fill(TensorItr<T> output, std::size_t count, T value)
{
    if (count == 0)
    {
        return;
    }

    const std::size_t required_blocks =
        count / (THREADS_X * THREADS_Y) +
        static_cast<std::size_t>(count % (THREADS_X * THREADS_Y) != 0);

    const unsigned int blocks = static_cast<unsigned int>(
        required_blocks < MAXBLOCKS ? required_blocks : MAXBLOCKS);

    fill_kernel<<<dim3(blocks, 1, 1), dim3(THREADS_X, THREADS_Y, 1)>>>(
        output, count, value);

    CUDA_CHECK(cudaGetLastError());
}

} // namespace gpu_itr