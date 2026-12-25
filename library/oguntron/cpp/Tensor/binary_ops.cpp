#include <library/oguntron/cpp/Tensor/Tensor.hpp>
#include <library/oguntron/cpp/Tensor/Autograd/attach_grad_binary.hpp>
#include <library/oguntron/cpp/include/cuda/binary.cuh>
#include <library/oguntron/cpp/Tensor/binary_opp_cuda.hpp>

Tensor Tensor::astype(DType new_type, [[maybe_unused]] bool h) const
{
    if (dtype == new_type)
    {
        return *this;
    }

    TYPE_CAST_DISPATCH((*this), new_type)
}

Tensor Tensor::operator+(const Tensor& other) const
{

    if (this->device != other.device)
    {
        throw std::runtime_error("some error");
    }

    Tensor result;


    switch (other.device) {

        case Device::CPU: {
            result = bin_op(*this,
                         other,
                         [&](auto& t_1, auto& t_2)
                         {
                             return binary_ops(t_1, t_2, std::plus<>());
                         });
            break;
        }

        case Device::CUDA : {
#ifdef OGU_HAS_CUDA

            result = binary_opp_cuda(
                *this,
                other,
                [] __host__ __device__(type1 left, type2 right) { return left + right; });
#else
            throw std::runtime_error("CUDA binary operation requested, but CUDA support is disabled");
#endif
            break;
        }
    }

    if (grad_helper::get_grad_state() && (requires_grad() || other.requires_grad()))
    {
        ATTACH_BINARY_GRAD(result, Add, (*this), other)
    }

   

    return result;
}

Tensor Tensor::operator-(const Tensor& other) const
{
    if (device != other.device)
    {
        throw std::runtime_error("some error");
    }

    Tensor result;
    switch (other.device)
    {
    case Device::CPU:
        result = [&]()
        {
            BINARY_OP_DISPATCH((*this),
                               other,
                               [&](auto& t_1, auto& t_2)
                               {
                                   return binary_ops(t_1, t_2, std::minus<>());
                               });
        }();
        break;
    case Device::CUDA:
#ifdef OGU_HAS_CUDA
        result = binary_opp_cuda(
            *this,
            other,
            [] __host__ __device__(type1 left, type2 right) { return left - right; });
#else
        throw std::runtime_error("CUDA binary operation requested, but CUDA support is disabled");
#endif
        break;
    }

    if (grad_helper::get_grad_state() && (requires_grad() || other.requires_grad()))
    {
        ATTACH_BINARY_GRAD(result, Sub, (*this), other)
    }

    return result;
}

Tensor Tensor::operator*(const Tensor& other) const
{
    if (device != other.device)
    {
        throw std::runtime_error("some error");
    }

    Tensor result;
    switch (other.device)
    {
    case Device::CPU:
        result = [&]()
        {
            BINARY_OP_DISPATCH((*this),
                               other,
                               [&](auto& t_1, auto& t_2)
                               {
                                   return binary_ops(t_1, t_2, std::multiplies<>());
                               });
        }();
        break;
    case Device::CUDA:
#ifdef OGU_HAS_CUDA
        result = binary_opp_cuda(
            *this,
            other,
            [] __host__ __device__(type1 left, type2 right) { return left * right; });
#else
        throw std::runtime_error("CUDA binary operation requested, but CUDA support is disabled");
#endif
        break;
    }

    if (grad_helper::get_grad_state() && (requires_grad() || other.requires_grad()))
    {
        ATTACH_BINARY_GRAD(result, Mul, (*this), other)
    }

    return result;
}

Tensor Tensor::operator/(const Tensor& other) const
{
    if (device != other.device)
    {
        throw std::runtime_error("some error");
    }

    Tensor result;
    switch (other.device)
    {
    case Device::CPU:
        result = [&]()
        {
            BINARY_OP_DISPATCH((*this),
                               other,
                               [&](auto& t_1, auto& t_2)
                               {
                                   return binary_ops(t_1, t_2, std::divides<>());
                               });
        }();
        break;
    case Device::CUDA:
#ifdef OGU_HAS_CUDA
        result = binary_opp_cuda(
            *this,
            other,
            [] __host__ __device__(type1 left, type2 right) { return left / right; });
#else
        throw std::runtime_error("CUDA binary operation requested, but CUDA support is disabled");
#endif
        break;
    }

    if (grad_helper::get_grad_state() && (requires_grad() || other.requires_grad()))
    {
        ATTACH_BINARY_GRAD(result, Div, (*this), other)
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
    return bin_op(a,
                  b,
                  [&](auto& t_1, auto& t_2)
                  {
                      return einsum(t_1, t_2, axes_a, axes_b);
                  });
}
