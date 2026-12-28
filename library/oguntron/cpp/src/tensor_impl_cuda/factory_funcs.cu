#include <library/oguntron/cpp/include/cuda/tensor_itr.cuh>
#include <library/oguntron/cpp/include/cuda/factory_funcs.cuh>
#include <library/oguntron/cpp/include/cuda/cuda_utils.hpp>

#include <cstdint>

namespace gpu_itr
{

template <typename T>
__global__ void fill_kernel(TensorItr<T> output, std::size_t count, T value)
{
    const std::size_t start =
        static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t stride =
        static_cast<std::size_t>(blockDim.x) * gridDim.x;

    #pragma unroll
    for (std::size_t index = start; index < count; index += stride)
    {
        T* OGU_CUDA_RESTRICT out_ptr = output.index(index);
        *out_ptr = value;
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

template <typename T>
void launch_ones(TensorItr<T> output, std::size_t count)
{
    launch_fill(output, count, T{1});
}

template <typename T>
void launch_zeros(TensorItr<T> output, std::size_t count)
{
    launch_fill(output, count, T{});
}

template void launch_fill<int8_t>(TensorItr<int8_t> output, std::size_t count, int8_t value);
template void launch_fill<int16_t>(TensorItr<int16_t> output, std::size_t count, int16_t value);
template void launch_fill<int32_t>(TensorItr<int32_t> output, std::size_t count, int32_t value);
template void launch_fill<int64_t>(TensorItr<int64_t> output, std::size_t count, int64_t value);
template void launch_fill<float>(TensorItr<float> output, std::size_t count, float value);
template void launch_fill<double>(TensorItr<double> output, std::size_t count, double value);

template void launch_ones<int8_t>(TensorItr<int8_t> output, std::size_t count);
template void launch_ones<int16_t>(TensorItr<int16_t> output, std::size_t count);
template void launch_ones<int32_t>(TensorItr<int32_t> output, std::size_t count);
template void launch_ones<int64_t>(TensorItr<int64_t> output, std::size_t count);
template void launch_ones<float>(TensorItr<float> output, std::size_t count);
template void launch_ones<double>(TensorItr<double> output, std::size_t count);

template void launch_zeros<int8_t>(TensorItr<int8_t> output, std::size_t count);
template void launch_zeros<int16_t>(TensorItr<int16_t> output, std::size_t count);
template void launch_zeros<int32_t>(TensorItr<int32_t> output, std::size_t count);
template void launch_zeros<int64_t>(TensorItr<int64_t> output, std::size_t count);
template void launch_zeros<float>(TensorItr<float> output, std::size_t count);
template void launch_zeros<double>(TensorItr<double> output, std::size_t count);

} // namespace gpu_itr
