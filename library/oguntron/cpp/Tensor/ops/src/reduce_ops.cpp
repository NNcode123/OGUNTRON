#include <library/oguntron/cpp/Tensor/ops/include/Tensor.hpp>
#include <library/oguntron/cpp/Tensor/Autograd/attach_grad_reduce.hpp>
#include <library/oguntron/cpp/Tensor/ops/include/dispatch_unary.hpp>
#include <library/oguntron/cpp/Tensor/ops/include/reduce_ops.hpp>
#include <library/oguntron/cpp/src/tensor_impl_cpu/reduce_ops.hpp>

Tensor max(const Tensor& t, const std::vector<int>& axis)
{
    return t.getTens(
        [&](auto& inner)
        {
            return max(inner, axis);
        });
}

Tensor min(const Tensor& t, const std::vector<int>& axis)
{
    return t.getTens(
        [&](auto& inner)
        {
            return min(inner, axis);
        });
}

Tensor sum(const Tensor& t, const std::vector<int>& axis, bool keepdim)
{
    Tensor result = t.getTens(
        [&](auto& inner)
        {
            return sum(inner, axis, keepdim);
        });

    if (grad_helper::is_grad_enabled() && t.requires_grad())
    {
        ATTACH_REDUCE_GRAD(result, Sum, t)
    }

    return result;
}
