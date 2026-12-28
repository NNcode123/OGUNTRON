#include <library/oguntron/cpp/Tensor/ops/include/Tensor.hpp>
#include <library/oguntron/python/bindings/bindings.hpp>
#include <library/oguntron/cpp/Tensor/ops/include/dispatch.hpp>

template <typename T>
Tensor tensor_from_python(const py::array_t<T, py::array::c_style | py::array::forcecast>& array,
                          const std::vector<size_t>& dim,
                          DType type,
                          Device device,
                          bool requires_grad = false)
{
    auto arr_info = array.request();

    T* ptr = static_cast<T*>(arr_info.ptr);
    const auto bytes = static_cast<size_t>(arr_info.size) * sizeof(T);

    switch (device)
    {
    case Device::CPU:
    {
        auto owner = std::make_shared<py::object>(array);
        StorageRef storage(make_DataPtr(
                               ptr,
                               [owner = std::move(owner)](void*) mutable
                               {
                                   py::gil_scoped_acquire gil;
                                   owner.reset();
                               },
                               bytes,
                               Device::CPU),
                           bytes);
        return Tensor(storage, dim, type, requires_grad);
    }
    case Device::CUDA:
    {
        StorageRef storage(getAllocator(device), bytes);
        memcpy_cpu_to_gpu(storage.data_ptr<T>(), ptr, bytes);
        return Tensor(storage, dim, type, requires_grad);
    }
    default:
        throw std::invalid_argument("Unsupported tensor device");
    }
}

py::array to_numpy(const Tensor& tens)
{
    return Tensor::dispatch(tens.type(),
                            [&](auto val) -> py::array
                            {
                                using R = std::decay_t<decltype(val)>;

                                auto shape = tens.shape();
                                std::vector<py::ssize_t> n_shape;
                                n_shape.reserve(shape.size());
                                for (auto val : shape)
                                    n_shape.push_back(static_cast<py::ssize_t>(val));

                                switch (tens.get_device())
                                {
                                case Device::CPU:
                                {
                                    std::vector<int64_t> numpy_strides = tens.strides();
                                    std::transform(numpy_strides.begin(),
                                                   numpy_strides.end(),
                                                   numpy_strides.begin(),
                                                   [](auto s)
                                                   {
                                                       return s * sizeof(R);
                                                   });
                                    auto owner = new Tensor(tens);
                                    py::capsule base(owner,
                                                     [](void* p)
                                                     {
                                                         delete static_cast<Tensor*>(p);
                                                     });
                                    return py::array(py::dtype::of<R>(),
                                                     n_shape,
                                                     numpy_strides,
                                                     tens.void_data(),
                                                     base);
                                }
                                case Device::CUDA:
                                {
                                    py::array_t<R> result(n_shape);
                                    if (tens.get_size() != 0)
                                    {
                                        memcpy_gpu_to_cpu(result.mutable_data(),
                                                          tens.data_ptr<R>(),
                                                          tens.get_size() * sizeof(R));
                                    }
                                    return result;
                                }
                                default:
                                    throw std::invalid_argument("Unsupported tensor device");
                                }
                            });
}
