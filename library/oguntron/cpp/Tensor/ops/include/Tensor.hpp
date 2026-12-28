#pragma once

#include <library/oguntron/cpp/Tensor/ops/include/dtype.hpp>
#include <library/oguntron/cpp/Tensor/ops/include/dispatch.hpp>
#include <library/oguntron/cpp/include/Storage/Allocator.hpp>
#include <memory>
#include <stdexcept>
#include <type_traits>
#include <library/oguntron/cpp/include/tensor.hpp>
#include <library/oguntron/cpp/include/cuda/cuda_utils.hpp>
#include <library/oguntron/cpp/include/cuda/tensor_itr.cuh>
#include <library/oguntron/cpp/Tensor/Autograd/Node.hpp>
#include <library/oguntron/cpp/Tensor/Autograd/grad_helper.hpp>


// class grad_meta;
//clas node;


class grad_meta;
class Node;


class Tensor
{

    StorageRef data;
    
    std::vector<size_t> shape_;

    std::vector<int64_t> strides_;

    size_t size;

    size_t offset;

    DType dtype;

    Device device;

    pyq_intrusive_ptr<grad_meta> info;

public:
    

    // This helper resolves a runtime DType into a concrete C++ scalar type and executes
    // the supplied callback with that type so the same tensor logic can be reused across dtypes.
    template <typename F>
    static auto dispatch(DType dt, F &&f)
    {
        switch (dt)
        {
        case DType::Int8:
            return f(int8_t{});
        case DType::Int16:
            return f(int16_t{});
        case DType::Int32:
            return f(int32_t{});
        case DType::Int64:
            return f(int64_t{});
        case DType::Float32:
            return f(float{});
        case DType::Float64:
            return f(double{});
        }
        throw std::runtime_error("Unsupported DType");
    }

    // This overload dispatches two runtime dtypes at once, which is useful when a tensor
    // operation needs to combine the storage types of both operands before producing a result.
    template <typename F>
    static auto disp_2(DType a, DType b, F &&f)
    {
        return dispatch(a, [&](auto ta)
                        { return dispatch(b, [&](auto tb)
                                          { return f(ta, tb); }); });
    }

    template <typename T>
    tensor<T> get_typed_tensor() const
    {
        return tensor<T>::tensor_view(data, shape_, strides_, offset, size);
        
    }

    template <typename T>
    gpu_itr::TensorItr<T> get_tensor_itr() const
    {
        if (shape_.size() > MAX_DIM)
        {
            throw std::invalid_argument("Tensor iterator rank exceeds MAX_DIM");
        }
        return gpu_itr::TensorItr<T>(
            data_ptr<T>(), shape_.data(), strides_.data(), shape_.size());
    }

    Tensor(): data(nullptr), device(Device::CPU) {}

    Tensor(std::nullptr_t): data(nullptr), device(Device::CPU) {}

    explicit Tensor(Device d): data(nullptr), device(d) {}

 
    // This constructor wraps an existing buffer with a logical tensor shape and dtype so
    // Python-visible tensor objects can reference shared storage without copying the data.
    Tensor(const StorageRef&   owner, const std::vector<size_t>& dim, 
        DType type, bool requires_grad = false) : shape_(dim),
                                                 strides_(), size(calc_size(dim)), offset(0), dtype(type), device(owner.device())
    {

        fill_size_vec(dim, strides_);

        data = owner;

        if (requires_grad && grad_helper::is_grad_enabled()) {
           
            grad_helper::attach_grad(*this);

        }
      
    }


    // This constructor creates a view over an existing buffer with explicit strides and an
    // optional offset, which lets the wrapper represent slices and broadcasted views efficiently.
    Tensor(const StorageRef& owner, const std::vector<size_t> &dim, const std::vector<int64_t> &stride, 
    DType type, size_t off = 0) : shape_(dim), strides_(stride), size(calc_size(dim)), offset(off), dtype(type), device(owner.device())
    {
        data = owner;
    }

    // This constructor imports a pybind11 NumPy array into a Tensor wrapper while preserving
    // the requested logical shape and attached dtype metadata for downstream operations.

    
    

    // This constructor materializes a tensor from a standard vector and shape description,
    // making it straightforward to build native tensors from Python lists or other host data.
    template <typename T>
    Tensor(const std::vector<T> &val, const std::vector<size_t> &dim, DType type,
           bool requires_grad = false)
        : Tensor(val, dim, type, Device::CPU, requires_grad)
    {
    }

    template <typename T>
    Tensor(const std::vector<T>& val,
           const std::vector<size_t>& dim,
           DType type,
           Device target_device,
           bool requires_grad = false)
        : shape_(dim),
          strides_(),
          size(calc_size(dim)),
          offset(0),
          dtype(type),
          device(target_device)
    {
        data = StorageRef(getAllocator(device), val.size() * sizeof(T));

        switch (device)
        {
        case Device::CPU:
            std::copy(val.begin(), val.end(), data.data_ptr<T>());
            break;
        case Device::CUDA:
            memcpy_cpu_to_gpu(
                data.data_ptr<T>(),
                static_cast<const void*>(val.data()),
                val.size() * sizeof(T));
            break;
        default:
            throw std::invalid_argument("Unsupported tensor device");
        }

        fill_size_vec(dim, strides_);



        if (requires_grad && grad_helper::is_grad_enabled()){
            grad_helper::attach_grad(*this);
        }
    }


    // This helper dispatches elementwise operations by matching the runtime dtypes of both
    // inputs and then delegating to the core tensor implementation with the appropriate scalar types.


    // This helper provides a bridge from the wrapper tensor to the core tensor engine by
    // constructing a concrete tensor view with the current dtype and running a probe operation on it.
    template <typename Prop>
    auto getProp(Prop &&prop) const;
    // This helper mirrors the data into the core tensor representation, applies a transform
    // to produce a new tensor, and then re-wraps the result as a Python-facing Tensor object.
    template <typename Prop>
    Tensor getTens(Prop &&prop) const;
    // This convenience method converts the tensor contents into a printable string so the
    // Python binding can expose a readable representation through __repr__.
    std::string print_val() const;

    Tensor& operator+=(const Tensor& other);

    Tensor& operator-=(const Tensor& other);

    Tensor& operator*=(const Tensor& other) const;

    Tensor& operator/=(const Tensor& other);

    // This accessor returns the logical dtype of the tensor so callers can inspect how the
    // data is represented before performing additional operations.
    DType type() const
    {
        return dtype;
    }

    Device get_device() const noexcept
    {
        return device;
    }

    void backward() const;

    // This accessor returns the tensor shape so Python and C++ callers can inspect the
    // logical dimensions that describe the data layout.
    const std::vector<size_t>& shape() const { return shape_; }

    const std::vector<int64_t>& strides() const {return strides_;}

    size_t get_size() const {return size;}

    size_t ndim() const {return shape_.size(); }

    size_t get_offset() const{return offset;}

    template <typename T>

    T* data_ptr() const { return data.data_ptr<T>() + offset; }

    void *void_data() const
    {
       return static_cast<char*>( data.void_data()) + offset;
                      
    }


    template <typename T>
    T& item() {
        return *(data.data_ptr<T>());
    }

    template <typename T>
    const T& item() const {
        return *(data.data_ptr<T>());
    }

    Tensor& get_grad();
    
    const Tensor& const_get_grad() const;

    pyq_intrusive_ptr<Node> grad_fn() const;

    bool is_leaf() const;

    bool requires_grad() const;

    void retain_grad();

    pyq_intrusive_ptr<grad_meta>& get_info();






    
};


struct grad_meta: public refcount{

    Tensor grad;

    bool requires_grad = false;

    bool is_leaf = false;

    bool retain_grad = false;

    pyq_intrusive_ptr<Node> node;

    public:
          grad_meta(Tensor grad_value,
                bool requires_grad_value,
                bool is_leaf_value,
                bool retain_grad_value,
                const pyq_intrusive_ptr<Node>& node_value)
            : grad(std::move(grad_value)),
              requires_grad(requires_grad_value),
              is_leaf(is_leaf_value),
              retain_grad(retain_grad_value),
              node(std::move(node_value))
          {
          }


    protected:
    
    ~grad_meta() = default;

};

