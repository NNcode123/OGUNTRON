#pragma once

#include <cstddef>
#include <cuda_runtime_api.h>
#include <cuda/tensor_itr.cuh>
#include <library/oguntron/cpp/Tensor/ops/include/dtype.hpp>

namespace gpu_itr
{
    template <typename Left, typename Right>
    using binary_result_t = typename RankToType<promote<Left, Right>::rank>::type;

    template <typename Left, typename Right, typename Op>
    cudaError_t launch_binary(TensorItr<Left> left,
                              TensorItr<Right> right,
                              TensorItr<binary_result_t<Left, Right>> output,
                              std::size_t output_size,
                              Op operation);
} // namespace gpu_itr
