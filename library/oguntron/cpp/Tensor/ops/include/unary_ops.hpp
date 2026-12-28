#pragma once
#include <library/oguntron/cpp/Tensor/ops/include/Tensor.hpp>
#include <library/oguntron/cpp/Tensor/ops/include/dispatch_unary.hpp>
#include <library/oguntron/cpp/src/tensor_impl_cpu/unary_ops.hpp>
#include <library/oguntron/cpp/include/cuda/unary.cuh>
#include <type_traits>

Tensor exp(const Tensor& t);

// This function converts the tensor to a different dtype and optionally copies the memory,
// enabling explicit type control when interacting with Python or native code.
Tensor astype(const Tensor& t, DType new_type, [[maybe_unused]] bool copy = true);

// This function reshapes the logical tensor layout without changing the underlying data,
// which is useful when a caller wants to reinterpret a flat buffer with a different shape.
Tensor reshape(const Tensor& t, const std::vector<size_t>& shape);

Tensor unbroadcast(const Tensor& in, const std::vector<size_t>& old_shape);

// This template function extracts a view or copy of the tensor using one or more slice
// specifications, making the wrapper support the same selection patterns as NumPy.
template <typename... Slices>
    requires (std::is_convertible_v<Slices, AxisInfo> && ...)
inline Tensor slice(const Tensor& t, const Slices&... slice_obj)
{
    return t.getTens(
        [&](auto& tens)
        {
            return slice(tens, slice_obj...);
        });
}

inline Tensor slice(const Tensor& t, const std::vector<AxisInfo>& indices)
{
    return t.getTens(
        [&](auto& tens)
        {
            return slice(tens, indices);
        });
}

// This template function produces a lightweight view of the tensor for slicing operations
// that should reuse the underlying storage rather than allocate a fresh copy.
template <typename... Axes>
    requires (std::is_convertible_v<Axes, AxisInfo> && ...)
inline Tensor slice_view(const Tensor& t, const Axes&... slice_obj)
{
    return t.getTens(
        [&](auto& tens)
        {
            return slice_view(tens, slice_obj...);
        });
}

inline Tensor slice_view(const Tensor& t, const std::vector<AxisInfo>& indices)
{
    return t.getTens(
        [&](auto& tens)
        {
            return slice_view(tens, indices);
        });
}
