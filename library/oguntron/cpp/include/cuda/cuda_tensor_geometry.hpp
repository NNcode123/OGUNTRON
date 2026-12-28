#include "tensor_itr.cuh"
#include <initializer_list>
#include <algorithm>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

template <typename Arg, typename... Args>
void broadcast(Arg& output, Args&&... args) {

    size_t output_dim[MAX_DIM];

    size_t cur_dim = std::max({(args.ndim)...});

    ([&](auto& tensor) {
        if (tensor.ndim < cur_dim) {
            const size_t offset = cur_dim - tensor.ndim;
            for (size_t i = tensor.ndim; i-- > 0;) {
                tensor.dim[i + offset] = tensor.dim[i];
                tensor.strides[i + offset] = tensor.strides[i];
            }
            for (size_t i = 0; i < offset; ++i) {
                tensor.dim[i] = 1;
                tensor.strides[i] = 0;
            }
            tensor.ndim = cur_dim;
        }
    }(std::forward<Args>(args)), ...);

     for (size_t dim_idx = cur_dim; dim_idx -- > 0; ) {

            size_t dim_size = std::max({(args.dim[dim_idx])...});

            output_dim[dim_idx] = dim_size;

            ([&](auto& tensor) {


                size_t& tens_dim_size = tensor.dim[dim_idx];


                if (tens_dim_size != dim_size) {

                    if (dim_size > 1 && tens_dim_size > 1) {
                        throw std::runtime_error("mismatching dimension");
                    }

                    else  {

                        tens_dim_size = dim_size;
                        tensor.strides[dim_idx] = 0;

                    }

                    

                    
                }

            }(std::forward<Args>(args)), ...);


    }

    size_t cur_stride = 1;

    for (size_t u = 0; u < cur_dim; ++u) {

        output.dim[u] = output_dim[u];

        output.strides[u] = cur_stride;

        cur_stride *= output_dim[u];


    }

}

template <typename... Args>
std::vector<size_t> resolve_broadcast_shape(const Args&... shapes)
{
    static_assert((std::is_same_v<std::decay_t<Args>, std::vector<size_t>> && ...),
                  "resolve_broadcast_shape expects vectors of dimensions");

    std::vector<size_t> output_dim;
    size_t cur_dim = std::max({shapes.size()...});
    output_dim.resize(cur_dim);

    for (size_t dim_idx = cur_dim; dim_idx-- > 0;)
    {
        auto dim_at = [&](const auto& vec) -> size_t
        {
            const size_t offset = cur_dim - vec.size();
            return dim_idx >= offset ? vec[dim_idx - offset] : size_t{1};
        };

        size_t dim_size = std::max({dim_at(shapes)...});
        
        output_dim[dim_idx] = dim_size;

        ([&](const auto& vec)
         {
             const size_t tens_dim_size = dim_at(vec);
             if (tens_dim_size != dim_size && dim_size > 1 && tens_dim_size > 1)
             {
                 throw std::runtime_error("mismatching dimension");
             }
         }(shapes),
         ...);
    }

    return output_dim;
}