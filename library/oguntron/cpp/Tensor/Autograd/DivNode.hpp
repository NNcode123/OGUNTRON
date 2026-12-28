#include <library/oguntron/cpp/Tensor/ops/include/Tensor.hpp>
#include <library/oguntron/cpp/Tensor/Autograd/Node.hpp>
#include <library/oguntron/cpp/Tensor/ops/include/unary_ops.hpp>
#include <library/oguntron/cpp/Tensor/ops/include/binary_ops.hpp>

struct DivNode : public Node
{

    Tensor lhs;

    Tensor rhs;

    DivNode(std::vector<Edge>&& funcs,
            std::vector<InputMetadata>&& info,
            const Tensor& a,
            const Tensor& b)
        : Node(std::move(funcs), std::move(info)), lhs(a), rhs(b)
    {
    }

    std::vector<Tensor> backward(std::vector<Tensor>&& args) override
    {

        Tensor lhs_rw = unbroadcast(1 / rhs * args[0], info[0].shape);
        Tensor rhs_rw = unbroadcast(lhs / (rhs * rhs) * args[0], info[1].shape);

        return {astype(lhs_rw, info[0].type), astype(rhs_rw, info[1].type)};
    }
};
