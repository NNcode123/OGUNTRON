#pragma once

#include <cuda_runtime_api.h>
#include <cuda/std/array>

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <utility>
#include <vector>

#include <slice.hpp>
#include <cuda/tensor_itr.cuh>

namespace gpu_itr
{
    // The array is passed to the CUDA kernel by value. Each non-null entry is a
    // device pointer to per-coordinate element-offset adjustments for that axis.
    using AdvancedSliceOffsets = cuda::std::array<int64_t*, MAX_DIM>;

    // A view is metadata-only: analyze_slices removes integer-indexed axes,
    // applies each slice step to its stride, and records the initial pointer
    // displacement. Fancy indexing deliberately remains a copy operation.
    template <typename T>
    TensorItr<T> make_slice_view(const TensorItr<T>& input,
                                 const std::vector<AxisInfo>& axes,
                                 std::vector<size_t>& output_dimensions,
                                 std::vector<int64_t>& output_strides)
    {
        if (input.ndim > MAX_DIM)
            throw std::invalid_argument("slice views support at most MAX_DIM axes");

        for (const AxisInfo& axis : axes)
        {
            if (axis.state == AxisInfo::State::Range)
                throw std::invalid_argument(
                    "fancy indexing must be materialized, not represented as a view");
        }

        const std::vector<size_t> input_dimensions(input.dim, input.dim + input.ndim);
        const std::vector<int64_t> input_element_strides(input.strides, input.strides + input.ndim);
        auto [plan, ignored] =
            analyze_slices(input_dimensions, input_element_strides, 0, axes, true);
        (void)ignored;

        output_dimensions = std::move(plan.dim);
        output_strides = std::move(plan.strides);
        return input.view(output_dimensions.data(),
                          output_strides.data(),
                          output_dimensions.size(),
                          plan.start_index);
    }

    // Copy an already analyzed slice. input.buffer must address the logical
    // first element; input.dim/strides are the SlicePlan output metadata.
    // advanced_offsets contains device arrays of element-offset deltas for
    // fancy-index axes, or nullptr for ordinary strided axes.
    template <typename T>
    cudaError_t launch_slice_copy(const TensorItr<const T>& input,
                                        TensorItr<T> outptut,
                                  const AdvancedSliceOffsets& advanced_offsets,                              
                                  std::size_t output_size);

    // Materialize a basic slice described by analyze_slices. The SlicePlan
    // already contains the output shape, strides, and starting element offset.
    template <typename T>
    cudaError_t launch_slice_copy(const TensorItr<const T>& input,
                                  TensorItr<T> output,
                                  const SlicePlan& plan);

    // Full AxisInfo path. Fancy indices are normalized and lowered to device
    // int64_t offset arrays before the TENSORITR-based gather kernel is launched.
    template <typename T>
    cudaError_t launch_advanced_slice_copy(const TensorItr<const T>& input,
                                           TensorItr<T> output,
                                           const std::vector<AxisInfo>& axes,
                                           std::size_t output_size
                                       );

} // namespace gpu_itr
