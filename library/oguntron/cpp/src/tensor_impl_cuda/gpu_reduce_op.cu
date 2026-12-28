#include <algorithm>
#include <cstdint>
#include <stdexcept>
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

        extern __shared__ unsigned long long inter_accum_raw[];
        T* inter_accum = reinterpret_cast<T*>(inter_accum_raw);

        size_t output_idx = blockIdx.x;

        if (output_idx >= out_size) 

            return;

        T* OGU_CUDA_RESTRICT out_ptr = out.buffer;

        
        size_t thread_idx = threadIdx.x;

        auto begin = a.reduce_tens(output_idx, plan);

        T result = op.template identity<T>();

        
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


        __shared__ T accum_reduce[NUMWARPS][32];

        T* OGU_CUDA_RESTRICT out_ptr = out.buffer;

        const size_t warps_per_block = blockDim.x / 32;
        const size_t warp = threadIdx.x / 32;
        const size_t lane = threadIdx.x % 32;
        const size_t warp_stride = static_cast<size_t>(gridDim.x) * warps_per_block;

        for (size_t output_base = static_cast<size_t>(blockIdx.x) * warps_per_block;
             output_base < out_size;
             output_base += warp_stride)
        {
            const size_t output_idx = output_base + warp;
            T total = op.template identity<T>();

            if (output_idx < out_size)
            {
                auto reduce_tens = a.reduce_tens(output_idx, plan);

                for (size_t starting_idx = lane; starting_idx < a_size; starting_idx += 32)
                {
                    T* OGU_CUDA_RESTRICT cur = reduce_tens.index(starting_idx);
                    total = op.combine(total, *cur);
                }
            }

            accum_reduce[warp][lane] = total;
            __syncthreads();

            #pragma unroll
            for (size_t stride = 16; stride > 0; stride >>= 1)
            {
                if (lane < stride)
                {
                    accum_reduce[warp][lane] =
                        op.combine(accum_reduce[warp][lane], accum_reduce[warp][lane + stride]);
                }
                __syncthreads();
            }

            if (lane == 0 && output_idx < out_size)
            {
                out_ptr[output_idx] = accum_reduce[warp][0];
            }
            __syncthreads();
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
        if (out_size == 0)
        {
            return;
        }

        if (out_size >= 8 || reduce_size <= 1024)
        {
            constexpr size_t warps_per_block = THREADS_X / 32;
            const size_t required_blocks = (out_size + warps_per_block - 1) / warps_per_block;
            const size_t blocks = std::min<size_t>(required_blocks, MAXBLOCKS);
            const dim3 grid(static_cast<unsigned int>(blocks), 1, 1);
            const dim3 block(THREADS_X, 1, 1);
            reduce_warp_impl<T, ReduceOp><<<grid, block>>>(a, out, reduce_size, out_size, plan, op);
        }
        else
        {
            if (out_size > MAXBLOCKS)
            {
                throw std::runtime_error("CUDA reduce block launch exceeds MAXBLOCKS");
            }
            const dim3 grid(static_cast<unsigned int>(out_size), 1, 1);
            const dim3 block(THREADS_X, 1, 1);
            const size_t shared_mem = THREADS_X * sizeof(T);
            reduce_block_accum_impl<T, ReduceOp><<<grid, block, shared_mem>>>(
                a, out, reduce_size, out_size, plan, op);
        }

        CUDA_CHECK(cudaGetLastError());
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
        size_t a_size,
        size_t out_size,
        ReducePlan plan,
        SumOp op);

    template void launch_reduce_kernel<int8_t, SumOp>(
        TensorItr<int8_t> a,
        TensorItr<int8_t> out,
        size_t reduce_size,
        size_t out_size,
        ReducePlan plan,
        SumOp op);

    template void launch_reduce_kernel<int16_t, SumOp>(
        TensorItr<int16_t> a,
        TensorItr<int16_t> out,
        size_t reduce_size,
        size_t out_size,
        ReducePlan plan,
        SumOp op);

    template void launch_reduce_kernel<int32_t, SumOp>(
        TensorItr<int32_t> a,
        TensorItr<int32_t> out,
        size_t reduce_size,
        size_t out_size,
        ReducePlan plan,
        SumOp op);

    template void launch_reduce_kernel<int64_t, SumOp>(
        TensorItr<int64_t> a,
        TensorItr<int64_t> out,
        size_t reduce_size,
        size_t out_size,
        ReducePlan plan,
        SumOp op);

    template void launch_reduce_kernel<float, SumOp>(
        TensorItr<float> a,
        TensorItr<float> out,
        size_t reduce_size,
        size_t out_size,
        ReducePlan plan,
        SumOp op);

    template void launch_reduce_kernel<double, SumOp>(
        TensorItr<double> a,
        TensorItr<double> out,
        size_t reduce_size,
        size_t out_size,
        ReducePlan plan,
        SumOp op);

} // namespace gpu_itr
// namespace gpu_itr