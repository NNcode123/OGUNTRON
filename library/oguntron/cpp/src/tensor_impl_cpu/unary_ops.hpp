#pragma once
#include <library/oguntron/cpp/include/tensor.hpp>
#include <cmath>
#include <cstring>
#include <type_traits>

// This helper applies a unary function to every element in the tensor and writes the results
// into a new tensor with the same logical shape.
template <typename T, typename ElmOp>
tensor<T> apply_op(const tensor<T>& t, ElmOp&& op)
{
    std::vector<size_t> n_shp = t.dim();
    size_t n_size = t.size();
    StorageRef out(getAllocator(Device::CPU), n_size * sizeof(T));
    T* RESTRICT out_data = out.data_ptr<T>();
    const T* RESTRICT data = t.data();
    if (t.is_contiguous())
    {
        for (size_t i = 0; i < n_size; ++i)
        {
            (*out_data++) = op(*data++);
        }
    }
    else
    {
        const auto strides = t.strides();
        AxisIter itr[tensor<T>::NDIM];
        size_t out_ind = n_shp.size() - 1;
        for (size_t j = 0; j < n_shp.size(); ++j)
        {
            itr[j].advance = strides[j];
            itr[j].reset_val = strides[j] * (n_shp[j] - 1);
            itr[j].dim = n_shp[j];
        }
        for (size_t i = 0; i < n_size; ++i)
        {
            *out_data++ = op(*data);
            advance(itr, 0, out_ind, data);
        }
    }
    return tensor<T>(out, n_size, n_shp);
}

// This helper applies the exponential function to each element and returns a new tensor
// with the same shape as the source tensor.
template <typename T>
tensor<T> exp(const tensor<T>& t)
{
    return apply_op(t,
                    [](const T& val)
                    {
                        return std::exp(static_cast<double>(val));
                    });
}

// This helper converts the tensor values into a new scalar type and stores them in a new
// tensor object, which is useful when callers need a different numeric representation.
template <typename R, typename T>
tensor<R> astype(const tensor<T>& t, [[maybe_unused]] bool copy = false)
{
    const auto dims = t.dim();
    const auto strides = t.strides();
    const size_t t_size = t.size();

    AxisIter itr[tensor<T>::NDIM];
    for (size_t j = 0; j < dims.size(); ++j)
    {
        itr[j].advance = strides[j];
        itr[j].reset_val = strides[j] * (dims[j] - 1);
        itr[j].dim = dims[j];
    }

    StorageRef new_ptr(getAllocator(Device::CPU), t_size * sizeof(R));
    R* RESTRICT raw_new = new_ptr.data_ptr<R>();
    const T* RESTRICT cur_ptr = t.data();
    size_t ind_dim = dims.size() - 1;

    if (t.is_contiguous())
    {
        for (size_t k = 0; k < t_size; ++k)
        {
            *raw_new++ = static_cast<R>(*cur_ptr++);
        }
    }
    else
    {
        for (size_t k = 0; k < t_size; ++k)
        {
            *raw_new++ = static_cast<R>(*cur_ptr);
            advance(itr, 0, ind_dim, cur_ptr);
        }
    }
    return tensor<R>(new_ptr, t_size, dims);
}

// This helper materializes a contiguous copy of the tensor so callers can safely operate on
// data that may otherwise be represented as a view with non-standard strides.
template <typename T>
[[nodiscard]] tensor<T> copy(const tensor<T>& t)
{
    if (t.is_contiguous())
    {
        return t;
    }

    const auto dims = t.dim();
    const auto strides = t.strides();
    const size_t t_size = t.size();
    const T* RESTRICT src = t.data();
    StorageRef new_data(getAllocator(Device::CPU), t_size * sizeof(T));
    T* RESTRICT data = new_data.data_ptr<T>();
    const auto [cont_size, cont_offset] = t.collapse_size();
    size_t radix_size = t_size / cont_size;
    int64_t radix_dim_pos = cont_offset;

    AxisIter iter[tensor<T>::NDIM];
    for (size_t i = 0; i < dims.size(); ++i)
    {
        iter[i].advance = strides[i];
        iter[i].count = 1;
        iter[i].reset_val = (dims[i] - 1) * strides[i];
        iter[i].dim = dims[i];
    }

    const size_t copy_size = cont_size * sizeof(T);
    for (size_t i = 0; i < radix_size; ++i)
    {
        std::memcpy(data, src, copy_size);
        advance(iter, 0, radix_dim_pos, src);
        data += cont_size;
    }

    return tensor<T>(new_data, t_size, dims);
}

template <typename T>
[[nodiscard]] tensor<T> reshape(const tensor<T>& t, const std::vector<size_t>& newshape)
{
    if (t.is_contiguous())
    {
        return tensor<T>(t.owner(), t.size(), newshape);
    }
    tensor<T> cop_tens = copy(t);
    return tensor<T>(cop_tens.owner(), cop_tens.size(), newshape);
}

template <typename T>
[[nodiscard]] tensor<T> slice(const tensor<T>& t, const std::vector<AxisInfo>& indices)
{
    auto [plan, axis_iters] = analyze_slices(t.dim(), t.strides(), t.ofst(), indices, false);
    const auto& new_dim = plan.dim;
    const size_t new_data_size = plan.size;
    StorageRef new_data(getAllocator(Device::CPU), new_data_size * sizeof(T));

    T* RESTRICT new_data_ptr = new_data.data_ptr<T>();
    const T* RESTRICT data_ptr = t.owner().template data_ptr<T>();

    for (size_t i = 0; i < new_data_size; ++i)
    {
        new_data_ptr[i] = *data_ptr;

        if (!new_dim.empty())
            advance(axis_iters, 0, new_dim.size() - 1, data_ptr);
    }

    return tensor<T>(new_data, new_data_size, new_dim);
}

template <typename T, typename... Axes>
    requires (std::is_convertible_v<Axes, AxisInfo> && ...)
[[nodiscard]] tensor<T> slice(const tensor<T>& t, Axes... indices)
{
    const auto slices = std::vector<AxisInfo>{indices...};
    return slice(t, slices);
}

template <typename T>
[[nodiscard]] tensor<T> slice_view(const tensor<T>& t, const std::vector<AxisInfo>& indices)
{
    auto [plan, ignored] = analyze_slices(t.dim(), t.strides(), t.ofst(), indices, true);
    (void)ignored;
    return tensor<T>::tensor_view(
        t.owner(),
        std::move(plan.dim),
        std::move(plan.strides),
        static_cast<int64_t>(plan.start_index),
        plan.size);
}

template <typename T, typename... Axes>
    requires (std::is_convertible_v<Axes, AxisInfo> && ...)
[[nodiscard]] tensor<T> slice_view(const tensor<T>& t, Axes... indices)
{
    const auto slices = std::vector<AxisInfo>{indices...};
    return slice_view(t, slices);
}
