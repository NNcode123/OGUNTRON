#pragma once
#include <library/oguntron/cpp/Tensor/Autograd/Node.hpp>
#include <library/oguntron/cpp/Tensor/Autograd/SubNode.hpp>
#include <library/oguntron/cpp/Tensor/Autograd/AddNode.hpp>
#include <library/oguntron/cpp/Tensor/Autograd/MulNode.hpp>
#include <library/oguntron/cpp/Tensor/Autograd/DivNode.hpp>
#include <library/oguntron/cpp/Tensor/Autograd/SumNode.hpp>

#define ATTACH_BINARY_GRAD(result, name, LHS, RHS)                                                 \
    auto lhs_info = InputMetadata{.shape = LHS.shape(), .type = LHS.type()};                       \
    auto rhs_info = InputMetadata{.shape = RHS.shape(), .type = RHS.type()};                       \
    std::vector<InputMetadata> node_info = {lhs_info, rhs_info};                                   \
    std::vector<Edge> edges;                                                                       \
    if (LHS.grad_fn())                                                                             \
        edges.push_back({LHS.grad_fn(), 0});                                                       \
    if (RHS.grad_fn())                                                                             \
        edges.push_back({RHS.grad_fn(), 0});                                                       \
    pyq_intrusive_ptr<Node> node_l;                                                                \
    using NodeType = name##Node;                                                                   \
    if constexpr (std::is_same_v<NodeType, SubNode> || std::is_same_v<NodeType, AddNode>)          \
    {                                                                                              \
        node_l = make_intrusive<NodeType>(std::move(edges), std::move(node_info));                 \
    }                                                                                              \
    else                                                                                           \
    {                                                                                              \
        node_l = make_intrusive<NodeType>(std::move(edges), std::move(node_info), LHS, RHS);       \
    }                                                                                              \
    result.info = pyq_intrusive_ptr<grad_meta>(new grad_meta{/*.grad =*/Tensor(LHS.device),        \
                                                             /*.requires_grad =*/true,             \
                                                             /*.is_leaf = */ false,                \
                                                             /*.retain_grad = */ false,            \
                                                             /*.node = */ node_l});

#define ATTACH_REDUCE_GRAD(TENSOR, name)                                                           \
    std::vector<Edge> edges{{grad_fn(), 0}};                                                       \
    std::vector<InputMetadata> metadata{InputMetadata{.shape = shape_, .type = dtype}};            \
    auto node = make_intrusive<name##Node>(std::move(edges), std::move(metadata));                 \
    TENSOR.info = pyq_intrusive_ptr<grad_meta>(new grad_meta{Tensor(TENSOR.device), true, false, false, node});
