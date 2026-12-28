#pragma once
#include <algorithm>
#include <library/oguntron/cpp/Tensor/ops/include/Tensor.hpp>
#include <library/oguntron/cpp/Tensor/ops/include/factory_ops.hpp>
#include <library/oguntron/cpp/Tensor/ops/include/binary_ops.hpp>
#include <library/oguntron/cpp/Tensor/ops/include/unary_ops.hpp>
#include <library/oguntron/cpp/Tensor/ops/include/reduce_ops.hpp>
#include <library/oguntron/python/bindings/python_interop.hpp>
#include <library/oguntron/python/bindings/PyType.hpp>

// This helper registers the Tensor class and the high-level tensor operations with
// the Python module so that native objects can be constructed and manipulated from Python.

void bind_tensor(py::module& m)
{
    py::class_<Tensor>(m, "Tensor")
        .def_static("empty",
                    [](const std::vector<size_t>& shape, Device device, DType dtype)
                    {
                        return empty(shape, device, dtype);
                    },
                    py::arg("shape"),
                    py::arg("device") = Device::CPU,
                    py::arg("dtype") = DType::Float32)
        .def(py::init(
                 [](py::object data,
                    py::object dim = py::none(),
                    py::object type = py::none(),
                    bool requires_grad = false,
                    Device device = Device::CPU)
                 {
                     DType dtype = type.is_none() ? DType::Int32 : type.cast<DType>();
                     py::array vals = py::array::ensure(data);
                     if (!vals)
                         throw py::type_error("Tensor data must be convertible to a NumPy array");
                     auto dt = vals.dtype();

                     DType implied_type =
                         inf_dtyp_python<int8_t, int16_t, int32_t, int64_t, float, double>(dt);

                     DType res_type = type.is_none() ? implied_type : dtype;

                     const auto construct_tensor = [&]<typename R>()
                     {
                         py::array_t<R, py::array::c_style | py::array::forcecast> new_val =
                             vals.cast<py::array_t<R, py::array::c_style | py::array::forcecast>>();

                         if (dim == py::none())
                         {
                             py::list lst(1);
                             lst[0] = vals.size();
                             dim = lst;
                         }

                         else if (!py::isinstance<py::tuple>(dim) && !py::isinstance<py::list>(dim))
                         {
                             throw std::runtime_error("Unsupported type for dimensions. Only list "
                                                      "and tuples are allowed");
                         }
                         return tensor_from_python(
                             new_val,
                             dim.cast<std::vector<size_t>>(),
                             res_type,
                             device,
                             requires_grad);
                     };

                     OGU_UNARY_DISPATCH(res_type,
                                        Tensor res = construct_tensor.template operator()<atype>();
                                        return res;)
                 }),
             py::arg("data"),
             py::arg("dim"),
             py::arg("type") = py::none(),
             py::arg("requires_grad") = false,
             py::arg("device") = Device::CPU)

        .def("__add__",
             [](const Tensor& left, const Tensor& right)
             {
                 return left + right;
             })

        .def("__sub__",
             [](const Tensor& left, const Tensor& right)
             {
                 return left - right;
             })

        .def("__mul__",
             [](const Tensor& left, const Tensor& right)
             {
                 return left * right;
             })

        .def("__truediv__",
             [](const Tensor& left, const Tensor& right)
             {
                 return left / right;
             })

        .def("print_val", &Tensor::print_val)
        .def("__repr__", &Tensor::print_val)
        .def("__getitem__", &tensor_getitem)

        .def(
            "astype",
            [&](const Tensor& a, py::object q, py::bool_ u)
            {
                DType n_type = infer_types(q, false);
                bool u_n = u;
                return astype(a, n_type, u_n);
            },
            py::arg("dtype"),
            py::arg("copy") = false)

        .def_property_readonly("dtype", &Tensor::type)

        .def_property_readonly("shape", &Tensor::shape)
        .def_property_readonly("requires_grad", &Tensor::requires_grad)
        .def_property_readonly("is_leaf", &Tensor::is_leaf)
        .def_property_readonly("grad", &Tensor::const_get_grad)

        .def(
            "sum",
            [](const Tensor& self, const std::vector<int>& axis, bool keepdim)
            {
                return sum(self, axis, keepdim);
            },
            py::arg("axis"),
            py::arg("keepdim") = false)
        .def("exp",
             [](const Tensor& self)
             {
                 return exp(self);
             })
        .def("backward", &Tensor::backward);

    m.def("arange",
          [&](py::object start, py::object step, py::object end)
          {
              DType st_d = infer_types(start, true);
              DType st_s = infer_types(step, true);
              DType st_e = infer_types(end, true);
              DType max_type = std::max({st_d, st_s, st_e});
              OGU_UNARY_DISPATCH(max_type, atype n_st = start.cast<atype>();
                                 atype n_ste = step.cast<atype>();
                                 atype n_end = end.cast<atype>();
                                 return arange(n_st, n_ste, n_end, max_type););
          });
    m.def("to_numpy", &to_numpy);
    m.def("einsum",
          [&](const Tensor& a, const Tensor& b, py::object axes_a, py::object axes_b)
          {
              return einsum_(
                  a, b, axes_a.cast<std::vector<int>>(), axes_b.cast<std::vector<int>>());
          });
}
