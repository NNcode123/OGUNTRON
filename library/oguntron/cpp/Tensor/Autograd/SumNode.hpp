#pragma once

#include <library/oguntron/cpp/Tensor/Autograd/Node.hpp>
#include <library/oguntron/cpp/Tensor/ops/include/Tensor.hpp>
#include <library/oguntron/cpp/Tensor/ops/include/factory_ops.hpp>
#include <library/oguntron/cpp/Tensor/ops/include/binary_ops.hpp>
#include <library/oguntron/cpp/Tensor/ops/include/unary_ops.hpp>

struct SumNode : Node
{
    SumNode(std::vector<Edge>&& edges, std::vector<InputMetadata>&& info)
        : Node(std::move(edges), std::move(info))
    {
    }

    std::vector<Tensor> backward(std::vector<Tensor>&& grads) override
    {
        Tensor input_gradient = ones(info[0].shape, info[0].type, info[0].device) * grads[0];
        return {astype(input_gradient, info[0].type)};
    }
};
