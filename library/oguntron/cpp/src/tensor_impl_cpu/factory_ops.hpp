#pragma once
#include <library/oguntron/cpp/include/tensor.hpp>
#include <algorithm>

// This factory creates an uninitialized tensor with the requested shape, which is useful for
// allocating storage before filling it through later logic or host-side initialization.
template <typename T>
tensor<T> empty(const std::vector<size_t>& shape)
{
    size_t size = 1;
    for (auto& val : shape)
    {
        size *= val;
    }
    StorageRef data(getAllocator(Device::CPU), size * sizeof(T));
    return tensor<T>(data, size, shape);
}

template <typename T>
tensor<T> typed_fill(const std::vector<size_t>& shape, T value)
{
    size_t n_size = 1;
    for (const auto& val : shape)
    {
        n_size *= val;
    }
    StorageRef data_n(getAllocator(Device::CPU), n_size * sizeof(T));
    T* buf = data_n.data_ptr<T>();
    std::fill(buf, buf + n_size, static_cast<T>(value));
    return tensor<T>(data_n, n_size, shape);
}

template <typename T>
tensor<T> typed_zeroes(const std::vector<size_t>& shape)
{
    T zero{0};
    return typed_fill<T>(shape, zero);
}

template <typename T>
tensor<T> typed_ones(const std::vector<size_t>& shape)
{
    T one{1};
    return typed_fill<T>(shape, one);
}
