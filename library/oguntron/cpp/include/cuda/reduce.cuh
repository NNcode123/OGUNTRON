#include <tensor_itr.cuh>


namespace gpu_itr {

    struct ReducePlan {

        size_t free_dims[MAX_DIM];
        int64_t free_strides[MAX_DIM];
        size_t reduce_dims[MAX_DIM];
        int64_t reduce_strides[MAX_DIM];
        size_t reduce_ndim;
        size_t free_ndim;

    };


    template <typename T, typename ReduceOp> 
    __global__ void reduce_impl(
        TensorItr<T> a, 
        TensorItr<T> out,
        ReducePlan plan,
        size_t a_size,
        size_t out_size,
        ReduceOp op
    );

    template <typename T,  typename ReduceOp>

    void launch_reduce_kernel(
        TensorItr<T> a, 
        TensorItr<T> out,
        ReducePlan plan,
        size_t a_size,
        size_t out_size,
        ReduceOp op
    );



}