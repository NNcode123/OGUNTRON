#include <library/oguntron/cpp/Tensor/ops/include/Tensor.hpp>
#include <library/oguntron/cpp/Tensor/ops/include/dispatch_unary.hpp>
#include <library/oguntron/cpp/Tensor/ops/include/factory_ops.hpp>
#include <cmath>
#include <cstdint>

Tensor empty(const std::vector<size_t>& shape, Device device, DType type)
{
    OGU_UNARY_DISPATCH(
        type,
        const size_t count = calc_size(shape);
        StorageRef storage = count == 0
                                 ? StorageRef(nullptr)
                                 : StorageRef(getAllocator(device), count * sizeof(atype));
        return Tensor(storage, shape, type);)
}

Tensor ones(const std::vector<size_t>& shape, DType type, Device device)
{
    OGU_UNARY_DISPATCH(type, return fill(shape, atype{1}, device);)
}

Tensor zeroes(const std::vector<size_t>& shape, DType type, Device device)
{
    OGU_UNARY_DISPATCH(type, return fill(shape, atype{0}, device);)
}

Tensor zeros(const std::vector<size_t>& shape, DType type, Device device)
{
    return zeroes(shape, type, device);
}


