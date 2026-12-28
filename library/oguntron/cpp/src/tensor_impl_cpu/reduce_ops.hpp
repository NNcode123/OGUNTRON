#pragma once
#include <library/oguntron/cpp/include/tensor.hpp>
#include <algorithm>

// This reduction helper collapses one axis of the tensor by applying the supplied operator
// repeatedly across the selected dimension and storing the result in a reduced output tensor.
template <typename T, typename ElmOp>
tensor<T> reduce_op(const tensor<T>& t,
                    const std::vector<int>& axes,
                    ElmOp&& op,
                    bool keepdim = false)
{
    AxisIter free[tensor<T>::NDIM];
    AxisIter contract[tensor<T>::NDIM];
    bool is_free[tensor<T>::NDIM];

    size_t ndims = t.ndim();
    const auto dims = t.dim();
    const auto strides = t.strides();
    const size_t inner_ind = ndims - 1 - axes.size();
    size_t size_output = 1;

    std::vector<size_t> new_dim;
    size_t free_i = 0, cont_i = 0, inner_size = 1;

    for (size_t u = 0; u < ndims; ++u)
    {
        is_free[u] = true;
    }

    for (size_t i = 0; i < axes.size(); ++i)
    {
        is_free[axes[i]] = false;
    }

    for (size_t a = 0; a < ndims; ++a)
    {
        if (!keepdim && !is_free[a])
        {
            continue;
        }
        new_dim.push_back(is_free[a] ? dims[a] : 1);
    }

    for (size_t ind = 0; ind < ndims; ++ind)
    {
        if (is_free[ind])
        {
            free[free_i].advance = strides[ind];
            free[free_i].reset_val = (dims[ind] - 1) * strides[ind];
            free[free_i].dim = dims[ind];
            size_output *= dims[ind];
            free_i++;
        }
        else
        {
            contract[cont_i].advance = strides[ind];
            contract[cont_i].reset_val = (dims[ind] - 1) * strides[ind];
            contract[cont_i].dim = dims[ind];
            inner_size *= dims[ind];
            cont_i += 1;
        }
    }

    StorageRef out(getAllocator(Device::CPU), size_output * sizeof(T));
    T* RESTRICT out_data = out.data_ptr<T>();
    const T* RESTRICT data__ = t.data();

    if (axes.size() == ndims)
    {
        new_dim = {1};

        T res = *data__;

        for (size_t j = 1; j < inner_size; ++j)
        {
            advance(contract, 0, axes.size() - 1, data__);
            res = op(res, *data__);
        }

        *out_data = res;

        return tensor<T>(out, size_output, new_dim);
    }

    T res_val;
    for (size_t j = 0; j < size_output; ++j)
    {
        res_val = *data__;

        advance(contract, 0, axes.size() - 1, data__);

        for (size_t i = 1; i < inner_size; ++i)
        {
            res_val = op(res_val, *data__);
            advance(contract, 0, axes.size() - 1, data__);
        }

        *out_data++ = res_val;

        advance(free, 0, inner_ind, data__);
    }

    return tensor<T>(out, size_output, new_dim);
}

// This scalar-reduction helper walks the tensor and collapses all elements into a single
// value by repeatedly applying the supplied operator, which is used for reductions such as sum and
// mean.
template <typename T, typename ElmOp>
T reduce_op(const tensor<T>& t, ElmOp&& op)
{
    T res = 0;
    const size_t t_size = t.size();
    const T* RESTRICT data = t.data();
    if (t.is_contiguous())
    {
        for (size_t i = 0; i < t_size; ++i)
        {
            res = op(res, *data++);
        }
    }
    else
    {
        const auto dims = t.dim();
        const auto strides = t.strides();
        AxisIter itr[tensor<T>::NDIM];
        size_t out_ind = dims.size() - 1;
        for (size_t j = 0; j < dims.size(); ++j)
        {
            itr[j].advance = strides[j];
            itr[j].reset_val = strides[j] * (dims[j] - 1);
            itr[j].dim = dims[j];
        }
        for (size_t i = 0; i < t_size; ++i)
        {
            res = op(res, *data);
            advance(itr, 0, out_ind, data);
        }
    }
    return res;
}

// This helper reduces the tensor along the requested axis by taking the elementwise maximum
// across that dimension and returns the reduced tensor as a new object.
template <typename T>
tensor<T> max(const tensor<T>& t, const std::vector<int>& axis)
{
    return reduce_op(t,
                     axis,
                     [](const T& a, const T& b)
                     {
                         return std::max(a, b);
                     });
}

// This helper reduces the tensor along the requested axis by taking the elementwise minimum
// across that dimension and returns the reduced tensor as a new object.
template <typename T>
tensor<T> min(const tensor<T>& t, const std::vector<int>& axis)
{
    return reduce_op(t,
                     axis,
                     [](const T& a, const T& b)
                     {
                         return std::min(a, b);
                     });
}

// This helper reduces the tensor along the requested axis by summing the values across that
// dimension and returns the reduced tensor as a new object.
template <typename T>
tensor<T> sum(const tensor<T>& t, const std::vector<int>& axis, bool keepdim = true)
{
    return reduce_op(t,
                     axis,
                     [](const T& a, const T& b)
                     {
                         return a + b;
                     },
                     keepdim);
}
