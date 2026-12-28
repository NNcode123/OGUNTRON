#pragma once
#include <library/oguntron/cpp/Tensor/ops/include/Tensor.hpp>
#include <library/oguntron/cpp/Tensor/ops/include/dispatch_binary.hpp>
#include <library/oguntron/cpp/Tensor/ops/include/factory_ops.hpp>
#include <library/oguntron/cpp/include/cuda/binary.cuh>
#include <type_traits>


// This overload implements elementwise addition between two tensors and returns a new
// tensor that preserves the broadcasted shape of the operands.
Tensor operator+(const Tensor& lhs, const Tensor& rhs);

// This overload implements elementwise subtraction between two tensors and returns the
// result as a new tensor with the broadcasted shape of the inputs.
Tensor operator-(const Tensor& lhs, const Tensor& rhs);

// This overload implements elementwise multiplication between two tensors and returns a
// new tensor that reflects the broadcasted shape of the operands.
Tensor operator*(const Tensor& lhs, const Tensor& rhs);

// This overload implements elementwise division between two tensors and returns the
// quotient as a new tensor while preserving the broadcasted shape semantics.
Tensor operator/(const Tensor& lhs, const Tensor& rhs);

Tensor einsum_(const Tensor& a,
               const Tensor& b,
               const std::vector<int>& axes_a,
               const std::vector<int>& axes_b);

template <typename R>
    requires std::is_arithmetic_v<std::decay_t<R>>
inline Tensor operator+(const Tensor& t, R value)
{
    if (t.get_device() == Device::CUDA)
    {
        OGU_UNARY_DISPATCH(t.type(), return t + fill({}, static_cast<atype>(value), Device::CUDA);)
    }
    return t.getTens(
        [&](auto& inner)
        {
            return inner + value;
        });
}

template <typename R>
    requires std::is_arithmetic_v<std::decay_t<R>>
inline Tensor operator-(const Tensor& t, R value)
{
    if (t.get_device() == Device::CUDA)
    {
        OGU_UNARY_DISPATCH(t.type(), return t - fill({}, static_cast<atype>(value), Device::CUDA);)
    }
    return t.getTens(
        [&](auto& inner)
        {
            return inner - value;
        });
}

template <typename R>
    requires std::is_arithmetic_v<std::decay_t<R>>
inline Tensor operator*(const Tensor& t, R value)
{
    if (t.get_device() == Device::CUDA)
    {
        OGU_UNARY_DISPATCH(t.type(), return t * fill({}, static_cast<atype>(value), Device::CUDA);)
    }
    return t.getTens(
        [&](auto& inner)
        {
            return inner * value;
        });
}

template <typename R>
    requires std::is_arithmetic_v<std::decay_t<R>>
inline Tensor operator/(const Tensor& t, R value)
{
    if (t.get_device() == Device::CUDA)
    {
        OGU_UNARY_DISPATCH(t.type(), return t / fill({}, static_cast<atype>(value), Device::CUDA);)
    }
    return t.getTens(
        [&](auto& inner)
        {
            return inner / value;
        });
}

template <typename R>
    requires std::is_arithmetic_v<std::decay_t<R>>
inline Tensor operator+(R value, const Tensor& t)
{
    if (t.get_device() == Device::CUDA)
    {
        OGU_UNARY_DISPATCH(t.type(), return fill({}, static_cast<atype>(value), Device::CUDA) + t;)
    }
    return t.getTens(
        [&](auto& inner)
        {
            return value + inner;
        });
}

template <typename R>
    requires std::is_arithmetic_v<std::decay_t<R>>
inline Tensor operator-(R value, const Tensor& t)
{
    if (t.get_device() == Device::CUDA)
    {
        OGU_UNARY_DISPATCH(t.type(), return fill({}, static_cast<atype>(value), Device::CUDA) - t;)
    }
    return t.getTens(
        [&](auto& inner)
        {
            return value - inner;
        });
}

template <typename R>
    requires std::is_arithmetic_v<std::decay_t<R>>
inline Tensor operator*(R value, const Tensor& t)
{
    if (t.get_device() == Device::CUDA)
    {
        OGU_UNARY_DISPATCH(t.type(), return fill({}, static_cast<atype>(value), Device::CUDA) * t;)
    }
    return t.getTens(
        [&](auto& inner)
        {
            return value * inner;
        });
}

template <typename R>
    requires std::is_arithmetic_v<std::decay_t<R>>
inline Tensor operator/(R value, const Tensor& t)
{
    if (t.get_device() == Device::CUDA)
    {
        OGU_UNARY_DISPATCH(t.type(), return fill({}, static_cast<atype>(value), Device::CUDA) / t;)
    }
    return t.getTens(
        [&](auto& inner)
        {
            return value / inner;
        });
}
