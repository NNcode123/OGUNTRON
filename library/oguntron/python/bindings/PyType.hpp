#pragma once
#include <algorithm>
#include <library/oguntron/python/bindings/bindings.hpp>
#include <library/oguntron/cpp/Tensor/ops/include/Tensor.hpp>
#include <library/oguntron/cpp/Tensor/ops/include/unary_ops.hpp>
#include <limits>

// This helper infers a native DType from a Python dtype object by matching it against
// the supported scalar types and returning the corresponding enum value.

template <typename... Ts>

inline DType inf_dtyp_python(py::dtype dt)
{
    DType result;
    bool found = false;
    (
        [&]()
        {
            if (!found && dt.is(py::dtype::of<Ts>()))
            {
                result = typeDType<Ts>::type;
                found = true;
            }
        }(),
        ...);

    if (found)
        return result;

    throw std::runtime_error("Unsupported object type");
}

// This helper maps Python values and type objects into the internal DType representation
// so arithmetic and tensor construction can choose the correct native storage type.
inline DType infer_types(py::object obj, bool obj_instance)
{
    if (obj_instance)
    {
        if (py::isinstance<py::int_>(obj))
        {
            return DType::Int64;
        }
        if (py::isinstance<py::float_>(obj))
        {
            return DType::Float64;
        }
    }
    else
    {
        if (py::isinstance<py::type>(obj))
        {
            py::object bins = py::module_::import("builtins");
            py::type Ty = py::cast<py::type>(obj);
            if (obj.is(bins.attr("int")))
            {
                return DType::Int64;
            }
            if (obj.is(bins.attr("float")))
            {
                return DType::Float64;
            }
        }
    }
    try
    {
        return py::cast<DType>(obj);
    }
    catch (const py::cast_error& e)
    {
        throw std::runtime_error("Unsupported object type");
    }
    throw std::runtime_error("Unsupported object type");
}

using FancyIndexStorage = std::vector<std::vector<int64_t>>;

inline int64_t python_index(py::handle value)
{
    if (!PyIndex_Check(value.ptr()))
        throw py::index_error("indices must be integers");
    return py::module_::import("operator").attr("index")(value).cast<int64_t>();
}

inline AxisInfo to_axis_info(const Tensor& tensor,
                             const py::object& key,
                             size_t axis,
                             FancyIndexStorage& storage)
{
    if (axis >= tensor.ndim())
        throw py::index_error("too many indices for tensor");
    const size_t axis_size = tensor.shape()[axis];

    if (py::isinstance<py::slice>(key))
    {
        if (axis_size > static_cast<size_t>(std::numeric_limits<py::ssize_t>::max()))
            throw std::overflow_error("tensor axis is too large for Python slicing");
        py::ssize_t start, stop, step, length;
        if (!py::cast<py::slice>(key).compute(axis_size, &start, &stop, &step, &length))
            throw py::error_already_set();
        return AxisInfo(start, stop, step);
    }

    if (py::isinstance<py::bool_>(key))
        throw py::index_error("boolean indexing is not supported; use integer indices");

    if (PyIndex_Check(key.ptr()) && !py::isinstance<py::array>(key))
    {
        int64_t index = python_index(key);
        if (index < 0)
            index += static_cast<int64_t>(axis_size);
        if (index < 0 || static_cast<uint64_t>(index) >= axis_size)
            throw py::index_error("tensor index is out of range");
        return AxisInfo(index);
    }

    py::array array = py::array::ensure(key);
    if (!array || array.ndim() != 1)
        throw py::index_error("fancy indices must be a one-dimensional integer list or array");
    const std::string kind = py::str(array.dtype().attr("kind")).cast<std::string>();
    const bool empty_python_sequence =
        (py::isinstance<py::list>(key) || py::isinstance<py::tuple>(key)) && array.size() == 0;
    if ((kind != "i" && kind != "u") && !empty_python_sequence)
        throw py::index_error("fancy indices must have an integer dtype");

    std::vector<int64_t> indices;
    const py::list values = array.attr("tolist")().cast<py::list>();
    indices.reserve(values.size());
    for (py::handle value : values)
    {
        int64_t index = python_index(value);
        if (index < 0)
            index += static_cast<int64_t>(axis_size);
        if (index < 0 || static_cast<uint64_t>(index) >= axis_size)
            throw py::index_error("fancy index is out of range");
        indices.push_back(index);
    }

    storage.emplace_back(std::move(indices));
    return AxisInfo(storage.back());
}

inline std::vector<AxisInfo> process_slices(const Tensor& tensor,
                                            py::handle key,
                                            FancyIndexStorage& storage)
{
    std::vector<py::object> keys;

    if (py::isinstance<py::tuple>(key))
    {
        const py::tuple tuple = py::cast<py::tuple>(key);

        for (py::handle item : tuple)
            keys.push_back(py::cast<py::object>(item));
    }
    else
    {
        keys.push_back(py::cast<py::object>(key));
    }

    const size_t ndim = tensor.ndim();
    size_t ellipses = 0, consumed = 0;
    for (const py::object& item : keys)
    {
        ellipses += item.ptr() == Py_Ellipsis;
        consumed += item.ptr() != Py_Ellipsis;
    }
    if (ellipses > 1)
        throw py::index_error("an index can only have a single ellipsis");
    if (consumed > ndim)
        throw py::index_error("too many indices for tensor");

    std::vector<AxisInfo> axes;
    axes.reserve(ndim);
    storage.reserve(keys.size());
    size_t axis = 0;
    for (const py::object& item : keys)
    {
        if (item.ptr() == Py_Ellipsis)
        {
            for (size_t fill = ndim - consumed; fill > 0; --fill, ++axis)
            {
                if (tensor.shape()[axis] > static_cast<size_t>(std::numeric_limits<int64_t>::max()))
                    throw std::overflow_error("tensor axis is too large for Python slicing");
                axes.emplace_back(0, static_cast<int64_t>(tensor.shape()[axis]), 1);
            }
        }

        else
        {
            if (item.is_none())
                throw py::index_error("newaxis indexing is not supported");
            axes.push_back(to_axis_info(tensor, item, axis++, storage));
        }
    }

    return axes;
}

inline Tensor tensor_getitem(const Tensor& tensor, py::object key)
{
    FancyIndexStorage storage;
    auto indices = process_slices(tensor, key, storage);
    const bool has_fancy_index = std::any_of(indices.begin(),
                                             indices.end(),
                                             [](const AxisInfo& axis)
                                             {
                                                 return axis.state == AxisInfo::State::Range;
                                             });
    return has_fancy_index ? slice(tensor, indices) : slice_view(tensor, indices);
}
