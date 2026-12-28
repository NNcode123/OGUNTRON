#pragma once

#include <cstddef>
#include <library/oguntron/cpp/include/cuda/tensor_itr.cuh>

namespace gpu_itr
{

template <typename T>
void launch_fill(TensorItr<T> output, std::size_t count, T value);

template <typename T>
void launch_ones(TensorItr<T> output, std::size_t count);

template <typename T>
void launch_zeros(TensorItr<T> output, std::size_t count);

} // namespace gpu_itr
