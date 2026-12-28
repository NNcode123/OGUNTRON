#pragma once

#include <cstddef>

#include <cstdint>

#include <library/oguntron/cpp/include/cpp_utils.hpp>

#ifndef MAX_DIM

#define MAX_DIM 8

#endif

#include <library/oguntron/cpp/include/cuda/cuda_tensor_geometry.hpp>

namespace gpu_itr
{

    struct ReducePlan {

        size_t free_dims[MAX_DIM];
        int64_t free_strides[MAX_DIM];
        size_t reduce_dims[MAX_DIM];
        int64_t reduce_strides[MAX_DIM];
        size_t reduce_ndim;
        size_t free_ndim;

    };

    
    // Runtime-rank iterator shared by CUDA slicing kernels. A runtime rank lets
    // AxisInfo preprocessing remove integer-indexed axes without a separate
    // kernel instantiation for every input/output rank pair.

    template <typename T> struct TensorItr
    {
        T* RESTRICT buffer;
        size_t dim[MAX_DIM] = {1, 1, 1, 1, 1, 1, 1, 1};
        int64_t strides[MAX_DIM]{};
        size_t ndim = 0;

        __host__ __device__ TensorItr(T* RESTRICT buff,
                                      const size_t* dimensions,
                                      const int64_t* element_strides,
                                      size_t dimensions_count)
            : buffer(buff), ndim(dimensions_count)
        {
            for (size_t axis = 0; axis < ndim; ++axis)
            {
                dim[axis] = dimensions[axis];
                strides[axis] = element_strides[axis];
            }
        }

        // Advanced offsets are element-offset deltas relative to the first
        // selected coordinate. A null slot falls back to ordinary striding.
        __host__ __device__ T* at_linear(size_t linear_index,
                                         int64_t* const* advanced_offsets = nullptr) const
        {
            int64_t physical_offset = 0;
            for (size_t axis = ndim; axis-- > 0;)
            {
                const size_t coordinate = linear_index % dim[axis];

                linear_index /= dim[axis];
                
                physical_offset += advanced_offsets[axis][coordinate];
                
            }
            return buffer + physical_offset;
        }

        __host__ __device__ T* index_impl(size_t linear_idx,
        const size_t* sizes, const int64_t* strides, int ndim) const {

            T* offset_ptr = buffer;

            for (size_t dim = ndim; dim -- > 0;) {

                size_t lin_idx = linear_idx % sizes[dim];

                linear_idx /= sizes[dim];

                offset_ptr += lin_idx * strides[dim];

            }

            return offset_ptr;


        }
        __host__ __device__ T* index(size_t linear_idx) {
            return index_impl(linear_idx, dim, strides, ndim);
        }

        __host__ __device__ TensorItr<T> reduce_tens(size_t linear_idx, ReducePlan plan) {
            T* RESTRICT ptr = index_impl(linear_idx, plan.free_dims, plan.free_strides, plan.free_ndim);
            
            return TensorItr<T>(ptr, plan.reduce_dims, plan.reduce_strides, plan.reduce_ndim);
        }

        // Integer-indexed axes are already absent from the supplied output
        // metadata; offset advances the pointer to the logical first element.
        __host__ __device__ TensorItr<T> view(const size_t* dimensions,
                                              const int64_t* element_strides,
                                              size_t dimensions_count,
                                              int64_t offset) const
        {
            return TensorItr<T>(buffer + offset, dimensions, element_strides, dimensions_count);
        }


        
    };
} // namespace gpu_itr
