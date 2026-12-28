#include <cuda/matmul.cuh>



namespace gpu_itr {


    /*
    template <typename U, typename V, typename R>
    __device__ R dot_impl(TensorItr<U> a, TensorItr<V> b, size_t i, size_t j, size_t k) {

        R result {}; 

        U* RESTRICT a_buff = a.buffer;

        V* RESTRICT b_buff = b.buffer;



        

        for (size_t  i = 0; i < k; ++i) {

            result += a_buff[i*]

        }

        return result;

    }
        */



    template <typename U, typename V, typename R> 

    __global__ void matmul(TensorItr<U> a, TensorItr<V> b, TensorItr<R> out, size_t out_size, size_t M, size_t N, size_t K,
    int64_t stride_a_1, int64_t stride_a_2, int64_t stride_b_1, int64_t stride_b_2) {

        __shared__ U A[16][32];

        __shared__ V B[16][32];

        R thread_accum[8] = {0};

        const U* OGU_CUDA_RESTRICT a_ptr = a.buffer;
        
        const V* OGU_CUDA_RESTRICT b_ptr = b.buffer;

        R* OGU_CUDA_RESTRICT out_ptr = out.buffer;


        size_t x = 32 * blockIdx.x;

        size_t y = 32 * blockIdx.y;

        size_t warp = threadIdx.x / 32;

        size_t lane = threadIdx.x % 32; 

    
        for (size_t j = 0; j < K; j += 16)  {

                #pragma unroll
                for (size_t q = 0; q < 4; ++q) {


                    size_t inter_dim = j + 4*warp + q;

                    size_t a_row = x + lane;


                    if (a_row < M && inter_dim < K) {

                        A[4*warp+q][lane] = a_ptr[a_row * stride_a_1 + inter_dim * stride_a_2];

                    }

                    else {
                        A[4*warp+q][lane] = 0;
                    }

                    
                    
                    size_t b_col= y + lane;

                    if (b_col < N && inter_dim < K ) {

                        B[4*warp+q][lane] = b_ptr[inter_dim*stride_b_1 + b_col*stride_b_2];

                    }

                    else {
                        B[4*warp+q][lane] = 0;
                    }

                    
                }

                __syncthreads();

                #pragma unroll
                for (size_t elm = 0; elm < 8; ++ elm) {

                #pragma unroll

                for (size_t q = 0; q < 16; ++q) {
                    
                    thread_accum[elm] += A[q][lane] * B[q][8*warp + elm];

                }

            }

            __syncthreads();

            }

            #pragma unroll

             for (size_t elm = 0; elm < 8; ++ elm) {


                size_t accum_row = x + lane;

                size_t accum_col = y + 8*warp+elm;

            if (accum_row < M && accum_col < N) {

                out_ptr[accum_row*N+accum_col] = thread_accum[elm];

            }

            }


            




        }


    
    template <typename U, typename V, typename R> 

    __global__ void matmul_v2(TensorItr<U> a, TensorItr<V> b, TensorItr<R> out, size_t out_size, size_t M, size_t N, size_t K,
    int64_t stride_a_1, int64_t stride_a_2, int64_t stride_b_1, int64_t stride_b_2) {

        __shared__ U A[128][32];

        __shared__ V B[32][64];

        R thread_accum[8][8] = {0};

        const U* OGU_CUDA_RESTRICT a_ptr = a.buffer;
        
        const V* OGU_CUDA_RESTRICT b_ptr = b.buffer;

        R* OGU_CUDA_RESTRICT out_ptr = out.buffer;


        size_t x = 32 * blockIdx.x;

        size_t y = 32 * blockIdx.y;

        size_t warp = threadIdx.x / 32;

        size_t lane = threadIdx.x % 32; 

    
        for (size_t j = 0; j < K; j += 32)  {

                #pragma unroll
                for (size_t q = 0; q < 4; ++q) {


                    size_t inter_dim = j + 4*warp + q;

                    size_t a_row = x + lane;


                    if (a_row < M && inter_dim < K) {

                        A[4*warp+q][lane] = a_ptr[a_row * stride_a_1 + inter_dim * stride_a_2];

                    }

                    else {
                        A[4*warp+q][lane] = 0;
                    }

                    
                    
                    size_t b_col= y + lane;

                    if (b_col < N && inter_dim < K ) {

                        B[4*warp+q][lane] = b_ptr[inter_dim*stride_b_1 + b_col*stride_b_2];

                    }

                    else {
                        B[4*warp+q][lane] = 0;
                    }

                    
                }

                __syncthreads();

                #pragma unroll
                for (size_t elm = 0; elm < 8; ++ elm) {

                #pragma unroll

                for (size_t q = 0; q < 16; ++q) {
                    
                    thread_accum[elm] += A[q][lane] * B[q][8*warp + elm];

                }

            }

            __syncthreads();

            }

            #pragma unroll

             for (size_t elm = 0; elm < 8; ++ elm) {


                size_t accum_row = x + lane;

                size_t accum_col = y + 8*warp+elm;

            if (accum_row < M && accum_col < N) {

                out_ptr[accum_row*N+accum_col] = thread_accum[elm];

            }

            }


            




        }





        

        /*
        
        given all threads from warp 0 are responsible for what row come on .... 

        the row that threafd is respoisnble for is threadIdx.x/4 or 8*warp

        and col is 8*lane, ..., 8*lane+7
        
        
        
        */









        
        

    template __global__ void matmul<float, float, float>(
        TensorItr<float> a,
        TensorItr<float> b,
        TensorItr<float> out,
        size_t out_size,
        size_t M,
        size_t N,
        size_t K,
        int64_t stride_a_1,
        int64_t stride_a_2,
        int64_t stride_b_1,
        int64_t stride_b_2);

    }







