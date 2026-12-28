
#include <library/oguntron/cpp/Tensor/Autograd/Node.hpp>

#include <library/oguntron/cpp/Tensor/Autograd/SumNode.hpp>

#define ATTACH_REDUCE_GRAD(TENSOR, name, INPUT)                                                    \
    std::vector<Edge> edges{{(INPUT).grad_fn(), 0}};                                               \
    std::vector<InputMetadata> metadata{                                                           \
        InputMetadata{.shape = (INPUT).shape(), .type = (INPUT).type(), .device = (INPUT).get_device()}}; \
    auto node = make_intrusive<name##Node>(std::move(edges), std::move(metadata));                 \
    (TENSOR).get_info() = pyq_intrusive_ptr<grad_meta>(                                            \
        new grad_meta{Tensor((TENSOR).get_device()), true, false, false, node});
