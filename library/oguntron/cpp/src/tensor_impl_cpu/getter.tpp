#include <library/oguntron/cpp/include/tensor.hpp>
#include <sstream>

// This helper renders a tensor recursively to an output stream so the contents can be
// inspected in a readable nested form that mirrors the tensor's logical shape.
template <typename T>
void printTens(
    std::ostream& out, const tensor<T>& tensor, int64_t start, size_t depth = 1, int width = 0)
{

    std::vector<int64_t> stride = tensor.strides();
    std::vector<size_t> dim = tensor.dim();
    const T* RESTRICT data = tensor.data();

    if (tensor.size() == 1)
    {
        out << "[" << data[start] << "]";
        return;
    }

    if (width == 0)
    {
        width = 1;
        for (size_t ind = 0; ind < tensor.size(); ++ind)
        {
            width = std::max(width, static_cast<int>(std::to_string(data[ind]).size()));
        }
    }

    if (depth == dim.size())
    {
        int64_t cur_stride = stride[depth - 1];
        size_t last_dim = dim[depth - 1];
        out << "[";

        if (last_dim >= 7)
        {
            for (size_t times = 0; times < 3; times++)
            {
                out << std::setw(width) << data[start] << " ";
                start += cur_stride;
            }

            out << " ... " << " ";
            start += (last_dim - 6) * cur_stride;

            for (size_t times = last_dim - 3; times < last_dim; times++)
            {
                out << std::setw(width) << data[start] << " ";
                start += cur_stride;
            }
        }
        else
        {
            for (size_t times = 0; times < last_dim; times++)
            {
                out << std::setw(width) << data[start] << " ";
                start += cur_stride;
            }
        }

        out << "]";
        return;
    }

    int64_t cur_stride = stride[depth - 1];
    size_t num_sub_tensors = dim[depth - 1];
    out << "[";

    if (num_sub_tensors >= 7)
    {
        for (size_t i = 0; i < 3; i++)
        {
            if (i > 0)
                out << std::string(depth, ' ');

            printTens(out, tensor, start + i * cur_stride, depth + 1, width);
            out << "\n\n";
        }

        out << std::string(depth, ' ') << "..." << "\n\n";

        for (size_t i = num_sub_tensors - 3; i < num_sub_tensors; i++)
        {
            if (i > 0)
                out << std::string(depth, ' ');

            printTens(out, tensor, start + i * cur_stride, depth + 1, width);
            if (i != num_sub_tensors - 1)
                out << "\n\n";
        }
    }
    else
    {
        for (size_t i = 0; i < num_sub_tensors; i++)
        {
            if (i > 0)
                out << std::string(depth, ' ');

            printTens(out, tensor, start + i * cur_stride, depth + 1, width);
            if (i != num_sub_tensors - 1)
                out << "\n\n";
        }
    }

    out << "]";
}

// This helper builds a string representation of a tensor by reusing the recursive printer
// and returning the resulting text in a form that is easy to display or debug.
template <typename T> std::string tensor<T>::get_str() const
{
    std::stringstream out;
    printTens(out, *this, 0);
    return out.str();
}

template <typename T>
tensor<T> tensor<T>::tensor_view(const StorageRef& buffer,
                                 const std::vector<size_t>& dims,
                                 const std::vector<int64_t>& strides,
                                 int64_t ofst,
                                 size_t te_size)
{
    tensor<T> u;
    u.data_ = buffer;
    u.dim_ = dims;
    u.strides_ = strides;
    u.offset = ofst;
    u.t_size = te_size;
    return u;
}

// This helper detects when a tensor can be collapsed into a larger contiguous block and
// reports the collapsed element count together with the axis where the collapse starts.
template <typename T> std::pair<size_t, size_t> tensor<T>::collapse_size() const
{
    if (strides_.back() != 1)
    {
        return {1, 0};
    }
    size_t cur_size = dim_.back();
    size_t collapse_offset = dim_.size() - 2;
    for (size_t i = dim_.size() - 1; i > 0; --i)
    {
        if (strides_[i - 1] == (int64_t)dim_[i] * strides_[i])
        {
            cur_size *= dim_[i - 1];
            collapse_offset = i - 1;
        }
        else
        {
            break;
        }
    }
    return {cur_size, collapse_offset};
}

// This helper checks whether the tensor's current strides match a standard contiguous layout,
// which is important because many operations can be accelerated when that condition holds.
template <typename T> bool tensor<T>::is_contiguous() const
{
    int64_t expect = 1;
    for (size_t i = dim_.size(); i-- > 0;)
    {
        if (strides_[i] != expect)
            return false;
        expect *= dim_[i];
    }
    return true;
}
