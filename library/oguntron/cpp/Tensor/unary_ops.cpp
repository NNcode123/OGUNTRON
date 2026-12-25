#include <library/oguntron/cpp/Tensor/Tensor.hpp>
#include <library/oguntron/cpp/Tensor/Autograd/attach_grad_binary.hpp>
#include <cmath>

#ifdef OGU_HAS_CUDA
#include <library/oguntron/cpp/src/tensor_impl_cuda/gpu_unary.cu>

namespace gpu_itr
{

void fill(const ::Tensor& output, DType type, const void* value)
{
    OGU_UNARY_DISPATCH(
        type,
        const size_t count = output.get_size();
        if (count != 0)
        {
            launch_fill(
                output.get_tensor_itr<atype>(),
                count,
                *static_cast<const atype*>(value));
        });
}

void ones(const ::Tensor& output)
{
    OGU_UNARY_DISPATCH(
        output.type(),
        const size_t count = output.get_size();
        if (count != 0)
        {
            launch_fill(output.get_tensor_itr<atype>(), count, atype{1});
        });
}

void zeros(const ::Tensor& output)
{
    OGU_UNARY_DISPATCH(
        output.type(),
        const size_t count = output.get_size();
        if (count != 0)
        {
            launch_fill(output.get_tensor_itr<atype>(), count, atype{});
        });
}

} // namespace gpu_itr
#endif

std::string Tensor::print_val() const
{
    return getProp(
        [](auto& t)
        {
            return t.get_str();
        });
}

Tensor Tensor::exp() const
{
    switch (device)
    {
    case Device::CPU:
        return getTens(
            [](auto& tensor)
            {
                return tensor.exp();
            });
    case Device::CUDA:
#ifdef OGU_HAS_CUDA
        OGU_UNARY_DISPATCH(
            dtype,
            Tensor output = Tensor::empty(shape_, Device::CUDA, dtype);
            const size_t output_size = output.get_size();
            if (output_size != 0)
            {
                gpu_itr::launch_unary(
                    get_tensor_itr<atype>(),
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

Tensor Tensor::max(const std::vector<int>& axis) const
{
    return getTens(
        [&](auto& t)
        {
            return t.max(axis);
        });
}

Tensor Tensor::min(const std::vector<int>& axis) const
{
    return getTens(
        [&](auto& t)
        {
            return t.min(axis);
        });
}

Tensor Tensor::sum(const std::vector<int>& axis, bool keepdim) const
{
    Tensor result = getTens(
        [&](auto& t)
        {
            return t.sum(axis, keepdim);
        });

    if (grad_helper::is_grad_enabled() && requires_grad())
    {
        ATTACH_REDUCE_GRAD(result, Sum)
    }

    return result;
}


Tensor Tensor::ones(const std::vector<size_t>& shape, DType type, Device device)
{
    return Tensor::fill(shape, 1, type, device);
}

Tensor Tensor::zeroes(const std::vector<size_t>& shape, DType type, Device device)
{
    return Tensor::fill(shape, 0, type, device);
}

Tensor Tensor::zeros(const std::vector<size_t>& shape, DType type, Device device)
{
    return zeroes(shape, type, device);
}

Tensor Tensor::reshape(const std::vector<size_t>& shape)
{
    return getTens(
        [&](auto& t)
        {
            return t.reshape(shape);
        });
}

Tensor Tensor::unbroadcast(const Tensor& in, const std::vector<size_t>& shape)
{
    const auto& original_shape = in.shape_;

    if (original_shape == shape)
    {
        return in;
    }

    std::vector<int> broadcast_axes;

    for (size_t axis = 0; axis < original_shape.size(); ++axis)
    {
        if (original_shape[axis] != 1 && shape[axis] == 1)
        {
            broadcast_axes.push_back(static_cast<int>(axis));
        }
    }

    return in.sum(broadcast_axes);
}
