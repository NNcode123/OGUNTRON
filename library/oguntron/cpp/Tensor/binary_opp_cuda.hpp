#pragma once

#ifdef OGU_HAS_CUDA

#include <library/oguntron/cpp/Tensor/Tensor.hpp>
#include <library/oguntron/cpp/include/cuda/binary.cuh>
#include <library/oguntron/cpp/include/cuda/cuda_utils.hpp>
#include <library/oguntron/cpp/src/tensor_impl_cuda/gpu_binary.cu>

#define binary_opp_cuda(left, right, operation)                                                     \
    ([&]() -> Tensor                                                                                 \
    {                                                                                               \
        const DType output_type =                                                                   \
            static_cast<int>((left).type()) > static_cast<int>((right).type())                      \
                ? (left).type()                                                                     \
                : (right).type();                                                                   \
        const auto output_shape = resolve_broadcast_shape((left).shape(), (right).shape());         \
        Tensor output = Tensor::empty(output_shape, Device::CUDA, output_type);                      \
        const size_t output_size = output.get_size();                                                \
        if (output_size == 0)                                                                       \
        {                                                                                           \
            return output;                                                                         \
        }                                                                                           \
        OGU_BINARY_DISPATCH(                                                                        \
            (left),                                                                                 \
            (right),                                                                                \
            auto left_itr = (left).get_tensor_itr<type1>();                                          \
            auto right_itr = (right).get_tensor_itr<type2>();                                        \
            using output_element = gpu_itr::binary_result_t<type1, type2>;                           \
            auto output_itr = output.get_tensor_itr<output_element>();                               \
            broadcast(output_itr, left_itr, right_itr);                                              \
            CUDA_CHECK(gpu_itr::launch_binary(                                                       \
                left_itr, right_itr, output_itr, output_size, operation));                            \
        );                                                                                          \
        return output;                                                                              \
    }())

#endif
