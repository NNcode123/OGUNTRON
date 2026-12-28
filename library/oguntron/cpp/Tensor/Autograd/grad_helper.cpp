#include <library/oguntron/cpp/Tensor/ops/include/Tensor.hpp>
#include <library/oguntron/cpp/Tensor/Autograd/AccumulateGradNode.hpp>
#include <library/oguntron/cpp/Tensor/Autograd/grad_helper.hpp>

namespace manager
{
    thread_local grad_helper grad_context_manager{true};
}

void grad_helper::set_grad_enabled(bool enabled) noexcept
{
    manager::grad_context_manager.requires_grad = enabled;
}

bool grad_helper::is_grad_enabled() noexcept
{
    return manager::grad_context_manager.requires_grad;
}

bool grad_helper::get_grad_state() noexcept
{
    return manager::grad_context_manager.requires_grad;
}

void grad_helper::attach_grad(Tensor& t) noexcept
{
    pyq_intrusive_ptr<AccumulateGradNode> node_l = make_intrusive<AccumulateGradNode>(
        std::vector<Edge>{},
        std::vector<InputMetadata>{InputMetadata{.shape = t.shape(), .type = t.type(), .device = t.get_device()}},
        nullptr);

    t.get_info() = pyq_intrusive_ptr<grad_meta>(new grad_meta{Tensor(t.get_device()), true, true, false, node_l});

    node_l->set_meta_ref(t.get_info());
}

/*
void grad_helper::requires_grad_(Tensor& t) noexcept
{
    if (t.grad_fn()){
        throw std::runtime_error("Cannot keep gradient of non-leaf Tensor through this method. Use
retain_grad_() instead.");
    }
    attach_grad(t);
}
*/

/*
void grad_helper::retain_grad_(Tensor& t) noexcept
{
}
*/
