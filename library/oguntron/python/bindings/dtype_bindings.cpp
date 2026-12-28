#pragma once
#include <library/oguntron/python/bindings/bindings.hpp>
#include <library/oguntron/cpp/Tensor/ops/include/dtype.hpp>
#include <library/oguntron/cpp/include/Storage/Allocator.hpp>

namespace py = pybind11;

// This binding function exposes the DType enum to Python so tensor construction and
// type conversion logic can be expressed through a consistent public interface.

void bind_dtype(py::module_& m)
{
    py::enum_<DType>(m, "DType")
        .value("int8", DType::Int8)
        .value("int16", DType::Int16)
        .value("int32", DType::Int32)
        .value("int64", DType::Int64)
        .value("float32", DType::Float32)
        .value("float64", DType::Float64)
        .export_values()
        .def("__repr__",
             [](DType d)
             {
                 switch (d)
                 {
                 case DType::Int8:
                     return "int8";
                 case DType::Int16:
                     return "int16";
                 case DType::Int32:
                     return "int32";
                 case DType::Int64:
                     return "int64";
                 case DType::Float32:
                     return "float32";
                 case DType::Float64:
                     return "float64";
                 }
             });

    py::enum_<Device>(m, "Device")
        .value("cpu", Device::CPU)
        .value("cuda", Device::CUDA);
}
