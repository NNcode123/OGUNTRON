#include <library/oguntron/cpp/Tensor/Tensor.hpp>
#include <library/oguntron/cpp/Tensor/dispatch.hpp>
#include <library/oguntron/cpp/include/cuda/unary.cuh>
#ifdef OGU_HAS_CUDA
#include <library/oguntron/cpp/include/cuda/cuda_utils.hpp>
#endif
#include <algorithm>
#include <stdexcept>
#include <string>

template <typename Prop> auto Tensor::getProp(Prop&& prop) const
{
    return Tensor::dispatch(dtype,
                            [&](auto val)
                            {
                                using T = std::decay_t<decltype(val)>;
                                tensor<T> tens =
                                    tensor<T>::tensor_view(data, shape_, strides_, offset, size);
                                return prop(tens);
                            });
}

template <typename Prop> Tensor Tensor::getTens(Prop&& prop) const
{
    GET_TENSOR_PROP((*this), std::forward<Prop>(prop))
}

template <typename R> Tensor Tensor::operator+(R value) const
{
    return getTens(
        [&](auto& t)
        {
            return t.operator+(value);
        });
}

template <typename R> Tensor Tensor::operator-(R value) const
{
    return getTens(
        [&](auto& t)
        {
            return t.operator-(value);
        });
}

template <typename R> Tensor Tensor::operator*(R value) const
{
    return getTens(
        [&](auto& t)
        {
            return t.operator*(value);
        });
}

template <typename R> Tensor Tensor::operator/(R value) const
{
    return getTens(
        [&](auto& t)
        {
            return t.operator/(value);
        });
}

template <typename R> Tensor operator+(R value, const Tensor& t)
{
    return t.getTens(
        [&](auto& inner)
        {
            return value + inner;
        });
}

template <typename R> Tensor operator-(R value, const Tensor& t)
{
    return t.getTens(
        [&](auto& inner)
        {
            return value - inner;
        });
}

template <typename R> Tensor operator*(R value, const Tensor& t)
{
    return t.getTens(
        [&](auto& inner)
        {
            return value * inner;
        });
}

template <typename R> Tensor operator/(R value, const Tensor& t)
{
    return t.getTens(
        [&](auto& inner)
        {
            return value / inner;
        });
}

inline void fill_cuda_tensor(Tensor& output, DType type, const void* value)
{
#ifdef OGU_HAS_CUDA
    gpu_itr::fill(output, type, value);
    CUDA_CHECK(cudaGetLastError());
#else
    (void)output;
    (void)type;
    (void)value;
    throw std::runtime_error("CUDA fill requested, but CUDA support is disabled");
#endif
}

template <typename T>
Tensor Tensor::fill(
    const std::vector<size_t>& shape,
    T value,
    DType type,
    Device device)
{
    OGU_UNARY_DISPATCH(type,
            
            Tensor result = Tensor::empty(shape, device, type);
            atype* output = result.data_ptr<atype>();
            const size_t count = result.get_size();
            const atype fill_value = static_cast<atype>(value);

            switch (device)
            {
            case Device::CPU:
                if (count != 0)
                {
                    std::fill_n(output, count, fill_value);
                }
                break;
            case Device::CUDA:
                fill_cuda_tensor(result, type, &fill_value);
                break;
            default:
                throw std::invalid_argument("Unsupported tensor device");
            }

            return result;
    );
}

template <typename T> Tensor Tensor::arange(T start, T end, T step, DType dtype)
{
    return Tensor::dispatch(dtype,
                            [&](auto typing)
                            {
                                using R = std::decay_t<decltype(typing)>;
                                size_t size = static_cast<size_t>(std::ceil((end - start) / step));
                                if ((start >= end && step > 0) || (start <= end && step < 0))
                                {
                                    size = 0;
                                }
                                R current = static_cast<R>(start);
                                R increment = static_cast<R>(step);
                                StorageRef out(getAllocator(Device::CPU), size);
                                R* raw = out.data_ptr<R>();
                                for (size_t index = 0; index < size; ++index)
                                {
                                    *raw++ = current;
                                    current += increment;
                                }
                                return Tensor(out, {size}, dtype);
                            });
}

template <typename... Slices> Tensor Tensor::slice(const Slices&... slice_obj) const
{
    return getTens(
        [&](auto& tens)
        {
            return tens.slice(slice_obj...);
        });
}

inline Tensor Tensor::slice(const std::vector<AxisInfo>& indices) const
{
    return getTens(
        [&](auto& tens)
        {
            return tens.slice(indices);
        });
}

template <typename... Axes> Tensor Tensor::slice_view(const Axes&... slice_obj) const
{
    return getTens(
        [&](auto& tens)
        {
            return tens.slice_view(slice_obj...);
        });
}

inline Tensor Tensor::slice_view(const std::vector<AxisInfo>& indices) const
{
    return getTens(
        [&](auto& tens)
        {
            return tens.slice_view(indices);
        });
}
