#pragma once
#include <algorithm>
#include <stdexcept>
#include <library/oguntron/cpp/Tensor/ops/include/Tensor.hpp>
#include <library/oguntron/cpp/include/cuda/factory_funcs.cuh>

Tensor empty(const std::vector<size_t>& shape,
             Device device = Device::CPU,
             DType type = DType::Float32);

// This factory creates a tensor filled with a single scalar value and a requested dtype,
// which is useful for initialization patterns such as ones, zeroes, and constant masks.
template <typename T>
inline Tensor fill(const std::vector<size_t>& shape, T value, Device device = Device::CPU)
{
    constexpr DType type = typeDType<T>::type;
    Tensor result = empty(shape, device, type);
    const size_t count = result.get_size();

    switch (device)
    {
    case Device::CPU:
        if (count != 0)
        {
            std::fill_n(result.data_ptr<T>(), count, value);
        }
        break;
    case Device::CUDA:
#ifdef OGU_HAS_CUDA
        if (count != 0)
        {
            gpu_itr::launch_fill(result.get_tensor_itr<T>(), count, value);
        }
#else
        throw std::runtime_error("CUDA fill requested, but CUDA support is disabled");
#endif
        break;
    default:
        throw std::invalid_argument("Unsupported tensor device");
    }

    return result;
}

template <typename T>
Tensor arange(T start, T end, T step, DType dtype)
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




// This factory constructs a tensor of ones so callers can initialize arrays with a
// simple, explicit baseline value for numerical experiments and tests.
Tensor ones(const std::vector<size_t>& shape, DType type, Device device = Device::CPU);

// This factory constructs a tensor of zeroes so callers can initialize arrays with a
// neutral value before populating them through later operations.
Tensor zeroes(const std::vector<size_t>& shape, DType type, Device device = Device::CPU);


// This factory builds a linearly spaced tensor from a start, end, and step value,
// mirroring NumPy-style range generation for simple numerical utilities.

