#include <cuda_runtime.h>
#include <cuda/cuda_utils.hpp>

#include <cuda/slice.cuh>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

namespace gpu_itr
{
    namespace
    {
        template <typename T>
        __global__ void copy_strided_slice(TensorItr<const T> input,
                                           AdvancedSliceOffsets advanced_offsets,
                                           T* output,
                                           std::size_t output_size)
        {
            const std::size_t linear_index =
                static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (linear_index >= output_size)
                return;

            T* OGU_CUDA_RESTRICT out_ptr = output;
            const T* OGU_CUDA_RESTRICT in_ptr =
                input.at_linear(linear_index, advanced_offsets.data());
            out_ptr[linear_index] = *in_ptr;
        }

        inline bool normalize_fancy_index(std::int64_t& index, std::size_t axis_size)
        {
            if (axis_size > static_cast<std::size_t>(std::numeric_limits<std::int64_t>::max()))
                return false;

            const std::int64_t axis_length = static_cast<std::int64_t>(axis_size);
            if (index < 0)
                index = index < -axis_length ? -1 : index + axis_length;
            return index >= 0 && index < axis_length;
        }
    } // namespace

    template <typename T>
    cudaError_t launch_slice_copy(const TensorItr<const T>& input,
                                  const AdvancedSliceOffsets& advanced_offsets,
                                  T* output,
                                  std::size_t output_size,
                                  cudaStream_t stream)
    {
        if (output_size == 0)
            return cudaSuccess;

        const std::size_t required_blocks =
            output_size / (THREADS_X * THREADS_Y) +
            static_cast<std::size_t>(output_size % (THREADS_X * THREADS_Y) != 0);
        if (required_blocks > MAXBLOCKS)
            return cudaErrorInvalidConfiguration;

        copy_strided_slice<T><<<dim3(static_cast<unsigned int>(required_blocks), 1, 1),
                                dim3(THREADS_X, THREADS_Y, 1),
                                0,
                                stream>>>(
            input, advanced_offsets, output, output_size);
        return cudaGetLastError();
    }

    template <typename T>
    cudaError_t launch_slice_copy(const TensorItr<const T>& input,
                                  const SlicePlan& plan,
                                  T* output,
                                  cudaStream_t stream)
    {
        const TensorItr<const T> sliced_input =
            input.view(plan.dim.data(), plan.strides.data(), plan.dim.size(), plan.start_index);
        const AdvancedSliceOffsets no_advanced_offsets{};
        return launch_slice_copy(sliced_input, no_advanced_offsets, output, plan.size, stream);
    }

    template <typename T>
    cudaError_t launch_advanced_slice_copy(const TensorItr<const T>& input,
                                           const std::vector<AxisInfo>& axes,
                                           T* output,
                                           std::vector<size_t>& output_dimensions,
                                           std::size_t& output_size,
                                           cudaStream_t stream)
    {
        output_size = 0;
        output_dimensions.clear();

        if (input.buffer == nullptr || input.ndim > MAX_DIM || axes.size() > input.ndim)
            return cudaErrorInvalidValue;

        try
        {
            const std::vector<size_t> input_dimensions(input.dim, input.dim + input.ndim);
            const std::vector<int64_t> input_strides(input.strides, input.strides + input.ndim);

            // AxisInfo::Range contains host-side index arrays. Normalize and
            // retain those arrays for the complete preprocessing/copy lifetime.
            std::array<std::vector<int64_t>, MAX_DIM> normalized_ranges;
            std::vector<AxisInfo> normalized_axes;
            normalized_axes.reserve(axes.size());

            for (std::size_t axis = 0; axis < axes.size(); ++axis)
            {
                const AxisInfo& descriptor = axes[axis];
                if (descriptor.state != AxisInfo::State::Range)
                {
                    normalized_axes.push_back(descriptor);
                    continue;
                }

                auto& normalized = normalized_ranges[axis];
                normalized.reserve(descriptor.size);
                if (descriptor.size != 0 && descriptor.fancy == nullptr)
                    return cudaErrorInvalidValue;

                for (std::size_t index = 0; index < descriptor.size; ++index)
                {
                    std::int64_t value = descriptor.fancy[index];
                    if (!normalize_fancy_index(value, input.dim[axis]))
                        return cudaErrorInvalidValue;
                    normalized.push_back(value);
                }
                normalized_axes.emplace_back(normalized);
            }

            auto [plan, ignored] =
                analyze_slices(input_dimensions, input_strides, 0, normalized_axes, true);
            (void)ignored;
            output_dimensions = plan.dim;
            output_size = plan.size;
            if (output_size == 0)
                return cudaSuccess;
            if (output == nullptr)
                return cudaErrorInvalidValue;

            AdvancedSliceOffsets device_offsets{};
            std::array<std::vector<int64_t>, MAX_DIM> host_offsets;
            std::array<int64_t*, MAX_DIM> allocated_offsets{};
            std::size_t output_axis = 0;
            cudaError_t status = cudaSuccess;

            for (std::size_t input_axis = 0; input_axis < input.ndim; ++input_axis)
            {
                const AxisInfo* descriptor =
                    input_axis < normalized_axes.size() ? &normalized_axes[input_axis] : nullptr;
                if (descriptor != nullptr && descriptor->state == AxisInfo::State::Index)
                    continue;

                if (descriptor != nullptr && descriptor->state == AxisInfo::State::Range &&
                    descriptor->size != 0)
                {
                    auto& offsets = host_offsets[output_axis];
                    offsets.reserve(descriptor->size);
                    const int64_t first = descriptor->fancy[0];
                    const int64_t stride = input.strides[input_axis];
                    for (std::size_t index = 0; index < descriptor->size; ++index)
                    {
                        offsets.push_back((descriptor->fancy[index] - first) * stride);
                    }

                    const std::size_t bytes = offsets.size() * sizeof(int64_t);
                    status = cudaMalloc(reinterpret_cast<void**>(&allocated_offsets[output_axis]),
                                        bytes);
                    if (status != cudaSuccess)
                        break;

                    status = cudaMemcpy(allocated_offsets[output_axis],
                                        offsets.data(),
                                        bytes,
                                        cudaMemcpyHostToDevice);
                    if (status != cudaSuccess)
                        break;

                    device_offsets[output_axis] = allocated_offsets[output_axis];
                }
                ++output_axis;
            }

            if (status == cudaSuccess && output_axis != plan.dim.size())
                status = cudaErrorInvalidValue;

            if (status == cudaSuccess)
            {
                const TensorItr<const T> sliced_input = input.view(
                    plan.dim.data(), plan.strides.data(), plan.dim.size(), plan.start_index);
                status =
                    launch_slice_copy(sliced_input, device_offsets, output, output_size, stream);
            }

            // cudaFree waits for pending use of each allocation, so the device
            // pointer array never outlives its temporary fancy-offset buffers.
            for (int64_t* allocation : allocated_offsets)
            {
                if (allocation != nullptr)
                {
                    const cudaError_t free_status = cudaFree(allocation);
                    if (status == cudaSuccess && free_status != cudaSuccess)
                        status = free_status;
                }
            }
            return status;
        }
        catch (const std::exception&)
        {
            output_dimensions.clear();
            output_size = 0;
            return cudaErrorInvalidValue;
        }
    }

    template cudaError_t launch_slice_copy<float>(const TensorItr<const float>&,
                                                  const AdvancedSliceOffsets&,
                                                  float*,
                                                  std::size_t,
                                                  cudaStream_t);
    template cudaError_t launch_slice_copy<double>(const TensorItr<const double>&,
                                                   const AdvancedSliceOffsets&,
                                                   double*,
                                                   std::size_t,
                                                   cudaStream_t);
    template cudaError_t launch_slice_copy<int32_t>(const TensorItr<const int32_t>&,
                                                    const AdvancedSliceOffsets&,
                                                    int32_t*,
                                                    std::size_t,
                                                    cudaStream_t);
    template cudaError_t launch_slice_copy<int64_t>(const TensorItr<const int64_t>&,
                                                    const AdvancedSliceOffsets&,
                                                    int64_t*,
                                                    std::size_t,
                                                    cudaStream_t);

    template cudaError_t launch_slice_copy<float>(const TensorItr<const float>&,
                                                  const SlicePlan&,
                                                  float*,
                                                  cudaStream_t);
    template cudaError_t launch_slice_copy<double>(const TensorItr<const double>&,
                                                   const SlicePlan&,
                                                   double*,
                                                   cudaStream_t);
    template cudaError_t launch_slice_copy<int32_t>(const TensorItr<const int32_t>&,
                                                    const SlicePlan&,
                                                    int32_t*,
                                                    cudaStream_t);
    template cudaError_t launch_slice_copy<int64_t>(const TensorItr<const int64_t>&,
                                                    const SlicePlan&,
                                                    int64_t*,
                                                    cudaStream_t);

    template cudaError_t launch_advanced_slice_copy<float>(const TensorItr<const float>&,
                                                           const std::vector<AxisInfo>&,
                                                           float*,
                                                           std::vector<size_t>&,
                                                           std::size_t&,
                                                           cudaStream_t);
    template cudaError_t launch_advanced_slice_copy<double>(const TensorItr<const double>&,
                                                            const std::vector<AxisInfo>&,
                                                            double*,
                                                            std::vector<size_t>&,
                                                            std::size_t&,
                                                            cudaStream_t);
    template cudaError_t launch_advanced_slice_copy<int32_t>(const TensorItr<const int32_t>&,
                                                             const std::vector<AxisInfo>&,
                                                             int32_t*,
                                                             std::vector<size_t>&,
                                                             std::size_t&,
                                                             cudaStream_t);
    template cudaError_t launch_advanced_slice_copy<int64_t>(const TensorItr<const int64_t>&,
                                                             const std::vector<AxisInfo>&,
                                                             int64_t*,
                                                             std::vector<size_t>&,
                                                             std::size_t&,
                                                             cudaStream_t);
} // namespace gpu_itr
