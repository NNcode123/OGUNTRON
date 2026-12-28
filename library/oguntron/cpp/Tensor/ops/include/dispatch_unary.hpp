#pragma once
#include <library/oguntron/cpp/Tensor/ops/include/Tensor.hpp>

template <typename Prop> inline auto Tensor::getProp(Prop&& prop) const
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

template <typename Prop> inline Tensor Tensor::getTens(Prop&& prop) const
{
    GET_TENSOR_PROP((*this), std::forward<Prop>(prop))
}
