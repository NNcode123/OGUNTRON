#include <iostream>
#include <cstdint>
#include <numeric>
#include <library/oguntron/cpp/include/tensor.hpp>
#include <type_traits>

template <typename T> [[nodiscard]] tensor<T> tensor<T>::slice(const std::vector<AxisInfo>& indices)
{
    auto [plan, axis_iters] = analyze_slices(dim_, strides_, offset, indices, false);
    const auto& new_dim = plan.dim;
    int64_t cur_index = plan.start_index;
    const size_t new_data_size = plan.size;
    StorageRef new_data(getAllocator(Device::CPU), new_data_size * sizeof(T));

    T* RESTRICT new_data_ptr = new_data.data_ptr<T>();

    const T* RESTRICT data_ptr = data_.data_ptr<T>();

    for (size_t i = 0; i < new_data_size; ++i)
    {
        new_data_ptr[i] = *data_ptr;
        
        if (!new_dim.empty())
            advance(axis_iters, 0, new_dim.size() - 1, data_ptr);
    }

    return tensor<T>(new_data, new_data_size, new_dim);
}

template <typename T>
[[nodiscard]] tensor<T> tensor<T>::slice_view(const std::vector<AxisInfo>& indices)
{
    auto [plan, ignored] = analyze_slices(dim_, strides_, offset, indices, true);
    (void)ignored;
    tensor<T> out;
    out.data_ = data_;
    out.dim_ = std::move(plan.dim);
    out.offset = plan.start_index;
    out.strides_ = std::move(plan.strides);
    size_t in_size = 1;
    out.t_size = plan.size;

    return out;
}

template <typename T>
template <typename... Axes>
[[nodiscard]] tensor<T> tensor<T>::slice(Axes... indices)
{
    const auto& slices = std::vector<AxisInfo>{indices...};
    return slice(slices);
}

template <typename T>
template <typename... Axes>
[[nodiscard]] tensor<T> tensor<T>::slice_view(Axes... indices)
{
    const auto& slices = std::vector<AxisInfo>{indices...};
    return slice_view(slices);
}

// This helper detects when a tensor can be collapsed into a larger contiguous block and
// reports the collapsed element count together with the axis where the collapse starts.
template <typename T> std::pair<size_t, size_t> tensor<T>::collapse_size() const
{
    if (strides_.back() != 1)
    {
        return {1, 0};
    }
    size_t cur_size = dim_.back();
    size_t offset = dim_.size() - 2;
    for (size_t i = dim_.size() - 1; i > 0; --i)
    {
        if (strides_[i - 1] == (int64_t)dim_[i] * strides_[i])
        {
            cur_size *= dim_[i - 1];
            offset = i - 1;
        }
        else
        {
            break;
        }
    }
    return {cur_size, offset};
}
// This helper checks whether the tensor's current strides match a standard contiguous layout,
// which is important because many operations can be accelerated when that condition holds.
template <typename T> bool tensor<T>::is_contiguous() const
{
    int64_t expect = 1;
    for (size_t i = dim_.size(); i-- > 0;)
    {
        if (strides_[i] != expect)
            return false;
        expect *= dim_[i];
    }
    return true;
}

// This method materializes a contiguous copy of the tensor so callers can safely operate on
// data that may otherwise be represented as a view with non-standard strides.
template <typename T> [[nodiscard]] tensor<T> tensor<T>::copy() const
{
    if (is_contiguous())
    {
        return *this;
    }

    const T* RESTRICT src = data_.data_ptr<T>();
    StorageRef new_data(getAllocator(Device::CPU), size() * sizeof(T));
    T* RESTRICT data = new_data.data_ptr<T>();
    src += offset;
    std::vector<size_t> counts(dim_.size(), 1);
    const auto [cont_size, cont_offset] = collapse_size();
    size_t radix_size = size() / cont_size;
    int64_t radix_dim_pos = cont_offset;
    // int64_t cur_pos = 0;
    // int64_t dest_pos = 0;
    AxisIter iter[NDIM];
    for (size_t i = 0; i < dim_.size(); ++i)
    {
        iter[i].advance = strides_[i];
        iter[i].count = 1;
        iter[i].reset_val = (dim_[i] - 1) * strides_[i];
        iter[i].dim = dim_[i];
    }

    /*

    if (cont_offset == 0)
    {
        if (cont_size > 1)
        {

            const int64_t dstride = strides_[0];
            for (size_t i = 0; i < radix_size; ++i)
            {
                std::memcpy(data,
                            src,
                            cont_size * sizeof(T));
                data += cont_size;
                src += dstride;
            }
        }
        else if (dim_.size() == 1)
        {
            const int64_t dstride = strides_[0];
            for (size_t ind = 0; ind < radix_size; ++ind)
            {
                *data++ = *src;
                src += dstride;
            }
        }

        else if (dim_.size() == 2)
        {
            const ssize_t dim0_len = (ssize_t)dim_[0];
            const ssize_t dim1_len = (ssize_t)dim_[1];

            const ssize_t stride0 = (ssize_t)strides_[0];
            const ssize_t stride1 = (ssize_t)strides_[1];

            for (ssize_t ind = 0; ind < dim0_len; ++ind)
            {

                const T *RESTRICT src_i = src + ind * stride0;

                for (ssize_t j = 0; j < dim1_len; ++j)
                {
                    *data++ = *src_i;
                    src_i += stride1;
                }
            }
        }

        else if (dim_.size() == 3)
        {
            const ssize_t dim0_len = (ssize_t)dim_[0];
            const ssize_t dim1_len = (ssize_t)dim_[1];
            const ssize_t dim2_len = (ssize_t)dim_[2];

            const ssize_t stride0 = (ssize_t)strides_[0];
            const ssize_t stride1 = (ssize_t)strides_[1];
            const ssize_t stride2 = (ssize_t)strides_[2];

            for (ssize_t ind = 0; ind < dim0_len; ++ind)
            {
                const T *RESTRICT src_ind = src + ind * stride0;

                for (ssize_t j = 0; j < dim1_len; ++j)
                {
                    const T *RESTRICT src_ind_j = src_ind + j * stride1;

                    for (ssize_t k = 0; k < dim2_len; ++k)
                    {
                        *data++ = *src_ind_j;
                        src_ind_j += stride2;
                    }
                }
            }
        }
    }

    else if (cont_offset == 1)
    {
        const ssize_t dim0_len = (ssize_t)dim_[0];
        const ssize_t dim1_len = (ssize_t)dim_[1];

        const ssize_t stride0 = (ssize_t)strides_[0];
        const ssize_t stride1 = (ssize_t)strides_[1];

        for (ssize_t ind = 0; ind < dim0_len; ++ind)
        {
            const T *RESTRICT src_ind = src + ind * stride0;

            for (ssize_t j = 0; j < dim1_len; ++j)
            {
                std::memcpy(data,
                            src_ind,
                            cont_size * sizeof(T));
                data += cont_size;
                src_ind += stride1;
            }
        }
    }

    else if (cont_offset == 2)
    {
        const ssize_t dim0_len = (ssize_t)dim_[0];
        const ssize_t dim1_len = (ssize_t)dim_[1];
        const ssize_t dim2_len = (ssize_t)dim_[2];

        const ssize_t stride0 = (ssize_t)strides_[0];
        const ssize_t stride1 = (ssize_t)strides_[1];
        const ssize_t stride2 = (ssize_t)strides_[2];

        for (ssize_t ind = 0; ind < dim0_len; ++ind)
        {
            const T *RESTRICT src_ind = src + ind * stride0;

            for (ssize_t j = 0; j < dim1_len; ++j)
            {
                const T *RESTRICT src_ind_j = src_ind_j + j * stride1;
                for (ssize_t k = 0; k < dim2_len; ++k)
                {
                    std::memcpy(data, src_ind_j, cont_size * sizeof(T));
                    data += cont_size;
                    src_ind_j += stride2;
                }
            }
        }
    }
        */

    // else
    //{
    const size_t copy_size = cont_size * sizeof(T);
    for (size_t i = 0; i < radix_size; ++i)
    {

        std::memcpy(data, src, copy_size);

        advance(iter, 0, radix_dim_pos, src);
        data += cont_size;
    }
    // }

    return tensor<T>(new_data, t_size, dim_);
}
