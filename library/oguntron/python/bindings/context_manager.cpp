#include <library/oguntron/python/bindings/bindings.hpp>
#include <library/oguntron/cpp/Tensor/Autograd/grad_helper.hpp>
#include <memory>

void bind_context_manager(py::module_& m)
{
    py::class_<grad_state, std::unique_ptr<grad_state>>(m, "grad_state")
        .def(py::init<bool>())

        .def(
            "__enter__",
            [](grad_state& state) -> grad_state&
            {
                return state;
            },
            py::return_value_policy::reference)

        .def("__exit__",
             [](grad_state& state, py::object, py::object, py::object)
             {
                 state.restore();
                 return false;
             });

    m.def("no_grad",
          []()
          {
              return std::make_unique<grad_state>(false);
          });

    m.def("thread_local_grad_state",
          []()
          {
              return grad_helper::get_grad_state();
          });
}