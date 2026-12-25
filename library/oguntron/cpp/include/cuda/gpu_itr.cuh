#pragma once

#include <array>
#include <cstddef>
#include <cuda/std/array>
#include <library/oguntron/cpp/include/cpp_utils.hpp>
#include <library/oguntron/cpp/Tensor/Tensor.hpp>
#include <library/oguntron/cpp/include/cuda/tensor_itr.cuh>

namespace gpu_itr
{
    struct Dimension
    {
        size_t Dim;
        size_t Pos;
    };

    template <typename T, std::size_t rank> struct TensorInfo
    {
        T* RESTRICT buffer;
        size_t dim[rank];
        int64_t strides[rank];

        __host__ __device__ TensorInfo(T* RESTRICT buff,
                                       const size_t* dimensions,
                                       const int64_t* element_strides)
        {
            buffer = buff;

            for (size_t i = 0; i < rank; ++i)
            {
                dim[i] = dimensions[i];
                strides[i] = element_strides[i];
            }
        }

        __host__ __device__ T& first_item()
        {
            return *buffer;
        }

        __host__ __device__ const T& first_item() const
        {
            return *buffer;
        }

        __host__ __device__ decltype(auto) operator[](size_t index) -> TensorInfo<T, rank - 1>
        {
            return TensorInfo<T, rank - 1>(
                buffer + index * strides[0], (&dim[1]) + 1, (&strides[1]));
        }

        __host__ __device__ const decltype(auto) operator[](const size_t index) const
        {
            return TensorInfo<T, rank - 1>(
                buffer + index * strides[0], (&dim[1]) + 1, (&strides[1]));
        }

        template <std::size_t N>
        __host__ __device__ decltype(auto) operator[](const cuda::std::array<size_t, N>& indices)
        {
            static_assert(N > 0, "TensorInfo requires at least one index");
            static_assert(N <= rank, "Index count cannot exceed TensorInfo rank");
            static_assert(N <= 8, "TensorInfo supports at most eight indices");

            size_t offset = 0;
            for (std::size_t axis = 0; axis < N; ++axis)
            {
                offset += indices[axis] * strides[axis];
            }

            if constexpr (N == rank)
            {
                return buffer[offset];
            }
            else
            {
                return TensorInfo<T, rank - N>(buffer, (&dim[rank]), (&strides[rank]));
            }
        }

        template <std::size_t N>
        __host__ __device__ const decltype(auto) operator[](
            const cuda::std::array<size_t, N>& indices) const
        {
            static_assert(N > 0, "TensorInfo requires at least one index");
            static_assert(N <= rank, "Index count cannot exceed TensorInfo rank");
            static_assert(N <= 8, "TensorInfo supports at most eight indices");

            size_t offset = 0;
            for (std::size_t axis = 0; axis < N; ++axis)
            {
                offset += indices[axis] * strides[axis];
            }

            if constexpr (N == rank)
            {
                return buffer[offset];
            }
            else
            {
                return TensorInfo<T, rank - N>(buffer, (&dim[rank]), (&strides[rank]));
            }
        }

        template <std::size_t N>
        __host__ __device__ decltype(auto) operator[](const cuda::std::array<Dimension, N>& dims)
        {

            bool new_strides[rank] = {true};

            int64_t new_strd[rank - N];

            size_t new_dim[rank - N];

            T* RESTRICT buff = this->buffer;

            for (auto& [dim, dim_size] : dims)
            {

                new_strides[dim] == false;

                buf += strides[dim] * dim_size;
            }

            size_t i = 0;

            for (size_t j = 0; j < rank; ++j)
            {
                if (new_strides[j])
                {
                    new_strd[i] = strides[j];
                    new_dim[i] = dim[j];
                    i += 1;
                }
            }

            return TensorInfo<T, rank - N>(buffer, &new_dim[0], &new_strd[0])
        }

        template <std::size_t N>
        __host__ __device__ const decltype(auto) operator[](
            const cuda::std::array<Dimension, N>& dims) const
        {

            bool new_strides[rank] = {true};

            int64_t new_strd[rank - N];

            size_t new_dim[rank - N];

            T* RESTRICT buff = this->buffer;

            for (auto& [dim, dim_size] : dims)
            {

                new_strides[dim] == false;

                buf += strides[dim] * dim_size;
            }

            size_t i = 0;

            for (size_t j = 0; j < rank; ++j)
            {
                if (new_strides[j])
                {
                    new_strd[i] = strides[j];
                    new_dim[i] = dim[j];
                    i += 1;
                }
            }

            return TensorInfo<T, rank - N>(buffer, &new_dim[0], &new_strd[0])
        }
    };

    template <typename T> struct TensorInfo<T, 1>
    {
        T* RESTRICT buffer;
        size_t* dim;
        int64_t* strides;

        __host__ __device__ TensorInfo(T* RESTRICT buff,
                                       size_t* dimensions,
                                       int64_t* element_strides)
        {
            buffer = buff;
            dim = dimensions;
            strides = element_strides;
        }

        __host__ __device__ T& operator[](size_t index)
        {
            return *(buffer + *strides * index);
        }

        __host__ __device__ const T& operator[](size_t index) const
        {
            return *(buffer + *strides * index);
        }
    };

} // namespace gpu_itr
