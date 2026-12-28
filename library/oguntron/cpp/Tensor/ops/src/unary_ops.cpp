#include <library/oguntron/cpp/Tensor/ops/include/Tensor.hpp>
#include <library/oguntron/cpp/Tensor/ops/include/dispatch_unary.hpp>
#include <library/oguntron/cpp/Tensor/ops/include/factory_ops.hpp>
#include <library/oguntron/cpp/Tensor/ops/include/unary_ops.hpp>
#include <library/oguntron/cpp/src/tensor_impl_cpu/unary_ops.hpp>
#include <library/oguntron/cpp/Tensor/ops/include/reduce_ops.hpp>
#include <cmath>
#include <stdexcept>

#ifdef OGU_HAS_CUDA
#include <library/oguntron/cpp/src/tensor_impl_cuda/gpu_unary.cu>
#endif

std::string Tensor::print_val() const
{
    return getProp(
        [](auto& t)
        {
            return t.get_str();
        });
}

Tensor exp(const Tensor& t)
{
    switch (t.get_device())
    {
    case Device::CPU:
        return t.getTens(
            [](auto& tensor)
            {
                return exp(tensor);
            });
    case Device::CUDA:
#ifdef OGU_HAS_CUDA
        OGU_UNARY_DISPATCH(
            t.type(),
            Tensor output = empty(t.shape(), Device::CUDA, t.type());
            const size_t output_size = output.get_size();
            if (output_size != 0)
            {
                gpu_itr::launch_unary(
                    t.get_tensor_itr<atype>(),
                    output.get_tensor_itr<atype>(),
                    output_size,
                    [] __host__ __device__ (atype input)
                    {
                        return static_cast<atype>(::exp(static_cast<double>(input)));
                    });
            }
            return output;);
#else
        throw std::runtime_error("CUDA unary operation requested, but CUDA support is disabled");
#endif
    }

    throw std::invalid_argument("Unsupported tensor device");
}

Tensor reshape(const Tensor& t, const std::vector<size_t>& shape)
{
    return t.getTens(
        [&](auto& inner)
        {
            return reshape(inner, shape);
        });
}

Tensor unbroadcast(const Tensor& in, const std::vector<size_t>& old_shape)
{
    const auto& original_shape = in.shape();

    if (original_shape == old_shape)
    {
        return in;
    }

    if (old_shape.size() > original_shape.size())
    {
        throw std::invalid_argument("Target unbroadcast shape rank exceeds tensor rank");
    }

    const size_t offset = original_shape.size() - old_shape.size();
    std::vector<int> broadcast_axes;

    for (size_t axis = 0; axis < original_shape.size(); ++axis)
    {
        const size_t old_dim = axis >= offset ? old_shape[axis - offset] : size_t{1};
        if (original_shape[axis] != 1 && old_dim == 1)
        {
            broadcast_axes.push_back(static_cast<int>(axis));
        }
    }

    if (broadcast_axes.empty())
    {
        return in;
    }

    return sum(in, broadcast_axes);
}
