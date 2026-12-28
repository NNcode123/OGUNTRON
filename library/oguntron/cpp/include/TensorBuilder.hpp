#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include <library/oguntron/cpp/include/VectorRef.hpp>
#include <library/oguntron/cpp/Tensor/ops/include/Tensor.hpp>
#include "function_ref.hpp"

enum class DType;
enum class Device;

struct OperandInfo
{
    void* data = nullptr;

    // Byte strides, one per dimension.
    std::vector<std::int64_t> strides;

    std::vector<size_t> dims;

    DType dtype;
    Device device;

    bool is_output = false;
    bool is_read_write = false;

  public:
    OperandInfo(const Tensor& tens)
    {

        data = tens.void_data();

        strides = tens.strides();

        dims = tens.shape();
    }

    bool is_output() const
    {
        return is_output;
    }

    Tensor cast_output() const
    {

        const auto& storage = StorageRef(data, calc_size(dims));

        return Tensor(storage, dims, dtype);
    }
};

class TensorBuilder
{
  public:
    TensorBuilder() = default;

    using loop1d = func_ref<void(char** operands, int64_t* strides, size_t dim1)>;

    using loop2d = func_ref<void(char** operands, int64_t* strides, size_t dim0, size_t dim1)>;

    using reduceloop =
        func_ref<void(char** operands, int64_t* strides, AxisIter* free_itr, AxisIter* red_itr)>;

    void add_input(Tensor& tensor);
    void add_output(Tensor& tensor);

    // Validate operands and prepare iteration metadata.
    void build();
    void reset();

    // Shape and operand information.
    std::size_t ndim() const noexcept;
    std::size_t numel() const noexcept;
    std::size_t operand_count() const noexcept;
    std::size_t output_count() const noexcept;

    const std::vector<std::size_t>& shape() const noexcept;

    const OperandInfo& operand(std::size_t index) const;
    OperandInfo& operand(std::size_t index);

    DType common_dtype() const noexcept;
    Device common_device() const noexcept;

    // Iteration metadata construction.
    void compute_output_shape()
    {
        std::vector<std::size_t> shape;

        for (auto& operand : operands_)
        {
        }
    }
    void compute_broadcast_strides();

    void promote_common_dtype();
    void promote_common_device();

    bool is_contiguous() const noexcept;
    bool is_trivial_1d() const noexcept;

  private:
    VectorRef<OperandInfo, 4> operands_;
    std::vector<std::size_t> shape_;

    std::size_t numel_ = 0;
    std::size_t num_outputs_ = 0;

    DType common_dtype_;
    Device common_device_;

    bool built_ = false;
};
