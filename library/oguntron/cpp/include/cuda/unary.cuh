#pragma once

#include <cstddef>
#include <library/oguntron/cpp/include/cuda/tensor_itr.cuh>

namespace gpu_itr
{

template <typename U>
void launch_copy(TensorItr<U> input, TensorItr<U> output, std::size_t output_size);

template <typename U, typename UnaryOp>
void launch_unary(
    TensorItr<U> input, TensorItr<U> output, std::size_t output_size, UnaryOp op);

} // namespace gpu_itr


