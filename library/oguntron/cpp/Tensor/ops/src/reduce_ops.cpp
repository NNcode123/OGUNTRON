#include <library/oguntron/cpp/Tensor/ops/include/Tensor.hpp>
#include <library/oguntron/cpp/Tensor/Autograd/attach_grad_reduce.hpp>
#include <library/oguntron/cpp/Tensor/ops/include/dispatch_unary.hpp>
#include <library/oguntron/cpp/Tensor/ops/include/factory_ops.hpp>
#include <library/oguntron/cpp/Tensor/ops/include/reduce_ops.hpp>
#include <library/oguntron/cpp/src/tensor_impl_cpu/reduce_ops.hpp>
#include <array>
#include <stdexcept>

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
    Tensor result;

    switch (t.get_device())
    {
    case Device::CPU:
        result = t.getTens(
            [&](auto& inner)
            {
                return sum(inner, axis, keepdim);
            });
        break;
    case Device::CUDA:
    {
#ifdef OGU_HAS_CUDA
        const auto& shape = t.shape();
        const auto& strides = t.strides();
        const size_t ndim = shape.size();
        if (ndim > MAX_DIM)
        {
            throw std::invalid_argument("Tensor rank exceeds MAX_DIM");
        }

        std::array<bool, MAX_DIM> is_free{};
        for (size_t i = 0; i < ndim; ++i)
        {
            is_free[i] = true;
        }

        for (int raw_axis : axis)
        {
            const int norm_axis = raw_axis < 0 ? raw_axis + static_cast<int>(ndim) : raw_axis;
            if (norm_axis < 0 || static_cast<size_t>(norm_axis) >= ndim)
            {
                throw std::invalid_argument("Reduction axis out of range");
            }
            if (!is_free[static_cast<size_t>(norm_axis)])
            {
                throw std::invalid_argument("Duplicate reduction axis");
            }
            is_free[static_cast<size_t>(norm_axis)] = false;
        }

        gpu_itr::ReducePlan plan{};
        std::vector<size_t> output_shape;
        size_t reduce_size = 1;

        for (size_t i = 0; i < ndim; ++i)
        {
            if (is_free[i])
            {
                plan.free_dims[plan.free_ndim] = shape[i];
                plan.free_strides[plan.free_ndim] = strides[i];
                ++plan.free_ndim;
                output_shape.push_back(shape[i]);
            }
            else
            {
                plan.reduce_dims[plan.reduce_ndim] = shape[i];
                plan.reduce_strides[plan.reduce_ndim] = strides[i];
                ++plan.reduce_ndim;
                reduce_size *= shape[i];
                if (keepdim)
                {
                    output_shape.push_back(1);
                }
            }
        }

        if (!keepdim && output_shape.empty())
        {
            output_shape.push_back(1);
        }

        result = empty(output_shape, Device::CUDA, t.type());
        const size_t out_size = result.get_size();
        OGU_UNARY_DISPATCH(
            t.type(),
            gpu_itr::launch_reduce_kernel(
                t.get_tensor_itr<atype>(),
                result.get_tensor_itr<atype>(),
                reduce_size,
                out_size,
                plan,
                gpu_itr::SumOp{}););
#else
        throw std::runtime_error("CUDA reduce operation requested, but CUDA support is disabled");
#endif
        break;
    }
    default:
        throw std::invalid_argument("Unsupported tensor device");
    }

    if (grad_helper::is_grad_enabled() && t.requires_grad())
    {
        ATTACH_REDUCE_GRAD(result, Sum, t)
    }

    return result;
}
