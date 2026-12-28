#include <library/oguntron/cpp/Tensor/ops/include/Tensor.hpp>
#include <library/oguntron/cpp/Tensor/Autograd/attach_grad_binary.hpp>
#include <library/oguntron/cpp/Tensor/ops/include/dispatch_binary.hpp>
#include <library/oguntron/cpp/Tensor/ops/include/dispatch.hpp>
#include <library/oguntron/cpp/Tensor/ops/include/dispatch_unary.hpp>
#include <library/oguntron/cpp/Tensor/ops/include/factory_ops.hpp>
#include <library/oguntron/cpp/include/cuda/matmul.cuh>
#include <library/oguntron/cpp/src/tensor_impl_cpu/binary_ops.hpp>
#include <stdexcept>

#ifdef OGU_HAS_CUDA
#include <library/oguntron/cpp/include/cuda/cuda_utils.hpp>
#include <library/oguntron/cpp/src/tensor_impl_cuda/gpu_binary.cu>

#define binary_opp_cuda(left, right, operation)                                                     \
    ([&]() -> Tensor                                                                                \
    {                                                                                               \
        const DType output_type =                                                                   \
            static_cast<int>((left).type()) > static_cast<int>((right).type())                      \
                ? (left).type()                                                                     \
                : (right).type();                                                                   \
        const auto output_shape = resolve_broadcast_shape((left).shape(), (right).shape());         \
        Tensor output = empty(output_shape, Device::CUDA, output_type);                             \
        const size_t output_size = output.get_size();                                               \
        if (output_size == 0)                                                                       \
        {                                                                                           \
            return output;                                                                          \
        }                                                                                           \
        OGU_BINARY_DISPATCH(                                                                        \
            (left),                                                                                 \
            (right),                                                                                \
            auto left_itr = (left).get_tensor_itr<type1>();                                         \
            auto right_itr = (right).get_tensor_itr<type2>();                                       \
            using output_element = gpu_itr::binary_result_t<type1, type2>;                          \
            auto output_itr = output.get_tensor_itr<output_element>();                              \
            broadcast(output_itr, left_itr, right_itr);                                             \
            CUDA_CHECK(gpu_itr::launch_binary(                                                      \
                left_itr, right_itr, output_itr, output_size, operation));                          \
        );                                                                                          \
        return output;                                                                              \
    }())
#endif

Tensor astype(const Tensor& t, DType new_type, [[maybe_unused]] bool h)
{
    if (t.type() == new_type)
    {
        return t;
    }

    TYPE_CAST_DISPATCH(t, new_type)
}

Tensor operator+(const Tensor& lhs, const Tensor& rhs)
{
    if (lhs.get_device() != rhs.get_device())
    {
        throw std::runtime_error("some error");
    }

    Tensor result;

    switch (rhs.get_device())
    {
    case Device::CPU:
    {
        result = bin_op(lhs,
                        rhs,
                        [&](auto& t_1, auto& t_2)
                        {
                            return binary_ops(t_1, t_2, std::plus<>());
                        });
        break;
    }

    case Device::CUDA:
    {
#ifdef OGU_HAS_CUDA
        result = binary_opp_cuda(
            lhs,
            rhs,
            [] __host__ __device__(type1 left, type2 right) { return left + right; });
#else
        throw std::runtime_error("CUDA binary operation requested, but CUDA support is disabled");
#endif
        break;
    }
    }

    if (grad_helper::get_grad_state() && (lhs.requires_grad() || rhs.requires_grad()))
    {
        ATTACH_BINARY_GRAD(result, Add, lhs, rhs)
    }

    return result;
}

Tensor operator-(const Tensor& lhs, const Tensor& rhs)
{
    if (lhs.get_device() != rhs.get_device())
    {
        throw std::runtime_error("some error");
    }

    Tensor result;
    switch (rhs.get_device())
    {
    case Device::CPU:
        result = [&]()
        {
            BINARY_OP_DISPATCH(lhs,
                               rhs,
                               [&](auto& t_1, auto& t_2)
                               {
                                   return binary_ops(t_1, t_2, std::minus<>());
                               });
        }();
        break;
    case Device::CUDA:
#ifdef OGU_HAS_CUDA
        result = binary_opp_cuda(
            lhs,
            rhs,
            [] __host__ __device__(type1 left, type2 right) { return left - right; });
#else
        throw std::runtime_error("CUDA binary operation requested, but CUDA support is disabled");
#endif
        break;
    }

    if (grad_helper::get_grad_state() && (lhs.requires_grad() || rhs.requires_grad()))
    {
        ATTACH_BINARY_GRAD(result, Sub, lhs, rhs)
    }

    return result;
}

Tensor operator*(const Tensor& lhs, const Tensor& rhs)
{
    if (lhs.get_device() != rhs.get_device())
    {
        throw std::runtime_error("some error");
    }

    Tensor result;
    switch (rhs.get_device())
    {
    case Device::CPU:
        result = [&]()
        {
            BINARY_OP_DISPATCH(lhs,
                               rhs,
                               [&](auto& t_1, auto& t_2)
                               {
                                   return binary_ops(t_1, t_2, std::multiplies<>());
                               });
        }();
        break;
    case Device::CUDA:
#ifdef OGU_HAS_CUDA
        result = binary_opp_cuda(
            lhs,
            rhs,
            [] __host__ __device__(type1 left, type2 right) { return left * right; });
#else
        throw std::runtime_error("CUDA binary operation requested, but CUDA support is disabled");
#endif
        break;
    }

    if (grad_helper::get_grad_state() && (lhs.requires_grad() || rhs.requires_grad()))
    {
        ATTACH_BINARY_GRAD(result, Mul, lhs, rhs)
    }

    return result;
}

Tensor operator/(const Tensor& lhs, const Tensor& rhs)
{
    if (lhs.get_device() != rhs.get_device())
    {
        throw std::runtime_error("some error");
    }

    Tensor result;
    switch (rhs.get_device())
    {
    case Device::CPU:
        result = [&]()
        {
            BINARY_OP_DISPATCH(lhs,
                               rhs,
                               [&](auto& t_1, auto& t_2)
                               {
                                   return binary_ops(t_1, t_2, std::divides<>());
                               });
        }();
        break;
    case Device::CUDA:
#ifdef OGU_HAS_CUDA
        result = binary_opp_cuda(
            lhs,
            rhs,
            [] __host__ __device__(type1 left, type2 right) { return left / right; });
#else
        throw std::runtime_error("CUDA binary operation requested, but CUDA support is disabled");
#endif
        break;
    }

    if (grad_helper::get_grad_state() && (lhs.requires_grad() || rhs.requires_grad()))
    {
        ATTACH_BINARY_GRAD(result, Div, lhs, rhs)
    }

    return result;
}

Tensor& Tensor::operator+=(const Tensor& other)
{
    if (!data)
    {
        *this = other;
        return *this;
    }

    *this = *this + other;
    return *this;
}

Tensor einsum_(const Tensor& a,
               const Tensor& b,
               const std::vector<int>& axes_a,
               const std::vector<int>& axes_b)
{
    if (a.get_device() != b.get_device())
    {
        throw std::runtime_error("Tensors must be on the same device");
    }

    switch (a.get_device())
    {
    case Device::CPU:
        return bin_op(a,
                      b,
                      [&](auto& t_1, auto& t_2)
                      {
                          return einsum(t_1, t_2, axes_a, axes_b);
                      });
    case Device::CUDA:
#ifdef OGU_HAS_CUDA
        if (a.ndim() != 2 || b.ndim() != 2 ||
            axes_a != std::vector<int>{1} || axes_b != std::vector<int>{0})
        {
            throw std::invalid_argument(
                "CUDA einsum_ currently supports 2D matrix multiplication only");
        }
        if (a.shape()[1] != b.shape()[0])
        {
            throw std::invalid_argument("Incompatible matrix dimensions for CUDA einsum_");
        }
        {
            const size_t M = a.shape()[0];
            const size_t K = a.shape()[1];
            const size_t N = b.shape()[1];
            const DType output_type =
                static_cast<int>(a.type()) > static_cast<int>(b.type())
                    ? a.type()
                    : b.type();
            Tensor output = empty({M, N}, Device::CUDA, output_type);
            const size_t out_size = output.get_size();
            if (out_size == 0)
            {
                return output;
            }
            OGU_BINARY_DISPATCH(
                a,
                b,
                using output_element = gpu_itr::binary_result_t<type1, type2>;
                gpu_itr::launch_matmul(
                    a.get_tensor_itr<type1>(),
                    b.get_tensor_itr<type2>(),
                    output.get_tensor_itr<output_element>(),
                    out_size,
                    M,
                    N,
                    K,
                    a.strides()[0],
                    a.strides()[1],
                    b.strides()[0],
                    b.strides()[1]););
            return output;
        }
#else
        throw std::runtime_error("CUDA einsum_ requested, but CUDA support is disabled");
#endif
    }

    throw std::invalid_argument("Unsupported tensor device");
}
