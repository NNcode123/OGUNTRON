#include <library/oguntron/cpp/Tensor/Autograd/Node.hpp>
#include <library/oguntron/cpp/Tensor/ops/include/Tensor.hpp>
#include <library/oguntron/cpp/Tensor/ops/include/unary_ops.hpp>


struct AddNode : public Node
{

    AddNode(std::vector<Edge>&& func, std::vector<InputMetadata>&& info)
        : Node(std::move(func), std::move(info))
    {
    }

    std::vector<Tensor> backward(std::vector<Tensor>&& grads) override
    {

        /*

        given Node(a,b) = c

        This function will recieve dLeaf/dc in vector of tensor Then compute local dLeaf/da = J_a^T
        @ dLeaf/dc , dLeaf/db = J_b^T @ dLeaf/da where J_b = dc/db, J_a = dc/da

        Then func will return {dLeaf/da, dLeaf/db}

        */

        /*


        Tensor t;
        Tensor v;



        return {a.grad, b.grad};

        */

        auto da = unbroadcast(grads[0], info[0].shape);
        auto db = unbroadcast(grads[0], info[1].shape);

        return {astype(da, info[0].type), astype(db, info[1].type)};
    }
};
