#include <cuda/gpu_itr.cuh>
#include <cuda/reduce.cuh>
#include <cuda/cuda_utils.hpp>

namespace gpu_itr
{

   


    template <typename T, typename ReduceOp> 

    __global__ void reduce_block_accum_impl(
        TensorItr<T> a, 
        TensorItr<T> out,
        size_t a_size,
        size_t out_size,
        ReducePlan plan,
        ReduceOp op
    ) {


        /*
        
        This method is the one where each block is reponsible for computing a value in
        the output operand
        
        
        
        */

        extern __shared__ T inter_accum [];

        size_t output_idx = blockIdx.x;

        if (output_idx >= out_size) 

            return;

        T* OGU_CUDA_RESTRICT out_ptr = out.buffer;

        
        size_t thread_idx = threadIdx.x;

        auto begin = a.reduce_tens(output_idx, plan);

        auto result = op.identity();

        
        for (size_t thread_idx  = threadIdx.x; thread_idx < a_size; thread_idx += blockDim.x) {

            T* OGU_CUDA_RESTRICT cur = begin.index(thread_idx);

            result = op.combine(*cur, result);

        }

        inter_accum[thread_idx] = result;

        __syncthreads();

        for (size_t stride = blockDim.x/2; stride > 0; stride >>= 1) {

            if (thread_idx < stride) {

            inter_accum[thread_idx] = op.combine(inter_accum[thread_idx], inter_accum[thread_idx + stride]);
            

            }

            __syncthreads(); 

        }



        if (thread_idx == 0) {

            out_ptr[output_idx] = inter_accum[0];


        }



    }

    template <typename T, typename ReduceOp>

    __global__ void reduce_warp_impl(
        TensorItr<T> a, 
        TensorItr<T> out,
        size_t a_size,
        size_t out_size,
        ReducePlan plan,
        ReduceOp op
    ) {


        __shared__ T accum_reduce[32];

        T* OGU_CUDA_RESTRICT out_ptr = out.buffer;

        size_t warp = threadIdx.x/32;

        size_t lane = threadIdx.x % 32;

        size_t output_idx = blockIdx.x * NUMWARPS  + lane;

        T total = op.identity();

        auto reduce_tens = a.reduce_tens(output_idx, plan);

        for (size_t starting_idx = lane; starting_idx < a_size; starting_idx += 32) {

            T* OGU_CUDA_RESTRICT cur = reduce_tens.index(starting_idx);

            total = op.combine(total, *cur);

        }

        accum_reduce[lane] = total;


        __syncthreads();

        #pragma unroll
        for (size_t stride = 16; stride > 0; stride >>= 1) {


            if (lane < stride) {

                accum_reduce[lane] = op.combine(accum_reduce[lane], accum_reduce[lane + stride]);

                
            }

            __syncthreads();
            

            
        }

        if (lane == 0) {
            out_ptr[output_idx] = accum_reduce[lane];
        }










    }

    template <typename T,  typename ReduceOp>

    void launch_reduce_kernel(
        TensorItr<T> a, 
        TensorItr<T> out,
        size_t reduce_size,
        size_t out_size,
        ReducePlan plan,
        ReduceOp op
    ) {


    }

    template __global__ void reduce_block_accum_impl<float, SumOp>(
        TensorItr<float> a,
        TensorItr<float> out,
        size_t a_size,
        size_t out_size,
        ReducePlan plan,
        SumOp op);

    template __global__ void reduce_warp_impl<float, SumOp>(
        TensorItr<float> a,
        TensorItr<float> out,
        ReducePlan plan,
        size_t a_size,
        size_t out_size,
        SumOp op);

} // namespace gpu_itr
// namespace gpu_itr