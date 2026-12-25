#include <cuda_runtime.h>
#include <array>
#include <cstddef>
#include <library/oguntron/cpp/include/cuda/gpu_itr.cuh>

namespace gpu_itr
{
    template <std::size_t Rank>
    __device__ cuda::std::array<size_t, Rank> coordinates_from_linear(size_t linear_index,
                                                                      const size_t* dimensions)
    {
        cuda::std::array<size_t, Rank> coordinates{};
        for (std::size_t axis = Rank; axis-- > 0;)
        {
            coordinates[axis] = linear_index % dimensions[axis];
            linear_index /= dimensions[axis];
        }
        return coordinates;
    }

    template <std::size_t Rank>
    __device__ cuda::std::array<Dimension, Rank> coordinates_from_linear(size_t linear_index,
                                                                         const size_t* dim,
                                                                         const bool* reduce_axes)
    {

        cuda::std::array<Dimension, Rank> coordinates{};

        for (std::size_t axis = Rank; axis-- > 0;)
        {
            if (!reduce_axes[Rank])
            {
                auto& dim_info = coordinate[axis];
                dim_info.DIM = dim[axis];
                dim_info.POS = linear_index % sizes[axis];
                linear_index /= sizes[axis]
            }
        }

        return coordinates;
    }

    template <typename Left, typename Right, typename Result, std::size_t Rank, typename BinaryOp>
    __global__ void binary_advance(const TensorInfo<Left, Rank> left,
                                   const TensorInfo<Right, Rank> right,
                                   TensorInfo<Result, Rank> output,
                                   size_t output_size,
                                   BinaryOp operation)
    {
        static_assert(Rank > 0 && Rank <= 8, "Supported tensor rank is 1 through 8");
        const size_t linear_index = blockIdx.x * blockDim.x + threadIdx.x;
        if (linear_index >= output_size)
        {
            return;
        }

        const auto coordinates = coordinates_from_linear<Rank>(linear_index, output.dim);
        output[coordinates] = operation(left[coordinates], right[coordinates]);
    }

    template <typename T, std::size_t Rank>
    __global__ void copy_arbitrary(const TensorInfo<T, Rank> input,
                                   TensorInfo<T, Rank> output,
                                   size_t output_size)
    {
        static_assert(Rank > 0 && Rank <= 8, "Supported tensor rank is 1 through 8");
        const size_t linear_index = blockIdx.x * blockDim.x + threadIdx.x;
        if (linear_index >= output_size)
        {
            return;
        }

        const auto coordinates = coordinates_from_linear<Rank>(linear_index, input.dim);

        output[coordinates] = input[coordinates];
    }

    template <typename T, std::size_t Rank, std::size_t OutRank, typename ReduceOp>
    __global__ void reduce_arbitrary(const TensorInfo<T, Rank> input,
                                     TensorInfo<T, OutRank> output,
                                     std::array<bool, Rank> reduce_axes,
                                     size_t output_size,
                                     size_t reduction_size,
                                     ReduceOp operation)
    {
        static_assert(Rank > 0 && Rank <= 8, "Supported tensor rank is 1 through 8");
        const size_t linear_index = blockIdx.x * blockDim.x + threadIdx.x;
        if (linear_index >= output_size)
        {
            return;
        }

        auto coordinates =
            coordinates_from_linear<Rank>(linear_index, output.dim, reduce_axes.data());

        T accumulated{};

        if constexpr (rank == Outrank)
        {
            accumulated = input[coordinates]
        }

        else
        {
            T accumulated = *(input[coordinates].buffer);
        }

        for (size_t reduction_index = 0; reduction_index < reduction_size; ++reduction_index)
        {
            size_t remaining = reduction_index;
            for (std::size_t axis = Rank; axis-- > 0;)
            {
                if (reduce_axes[axis])
                {
                    coordinates[axis] = remaining % input.dim[axis];
                    remaining /= input.dim[axis];
                }
            }
            accumulated = operation(accumulated, input[coordinates]);
        }

        output[coordinates_from_linear<Rank>(linear_index, output.dim)] = accumulated;
    }

} // namespace gpu_itr
