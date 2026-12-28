#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <vector>

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <library/oguntron/cpp/include/cuda/tensor_itr.cuh>
#include <library/oguntron/cpp/include/cuda/matmul.cuh>
#include <library/oguntron/cpp/include/cuda/reduce.cuh>

namespace gpu_itr
{
    template <typename U, typename V, typename R>
    __global__ void matmul(TensorItr<U> a,
                           TensorItr<V> b,
                           TensorItr<R> out,
                           size_t out_size,
                           size_t M,
                           size_t N,
                           size_t K,
                           int64_t stride_a_1,
                           int64_t stride_a_2,
                           int64_t stride_b_1,
                           int64_t stride_b_2);

    template <typename T, typename ReduceOp>
    __global__ void reduce_block_accum_impl(TensorItr<T> a,
                                             TensorItr<T> out,
                                             size_t a_size,
                                             size_t out_size,
                                             ReducePlan plan,
                                             ReduceOp op);

    template <typename T, typename ReduceOp>
    __global__ void reduce_warp_impl(TensorItr<T> a,
                                      TensorItr<T> out,
                                      size_t a_size,
                                      size_t out_size,
                                      ReducePlan plan,
                                      ReduceOp op);
}

namespace
{

#define CUDA_CHECK(call)                                                       \
    do                                                                         \
    {                                                                          \
        cudaError_t error = (call);                                            \
        if (error != cudaSuccess)                                              \
        {                                                                      \
            std::fprintf(stderr, "CUDA error %s: %s\n", #call,                 \
                          cudaGetErrorString(error));                           \
            std::exit(EXIT_FAILURE);                                           \
        }                                                                      \
    } while (0)

#define CUBLAS_CHECK(call)                                                     \
    do                                                                         \
    {                                                                          \
        cublasStatus_t status = (call);                                        \
        if (status != CUBLAS_STATUS_SUCCESS)                                  \
        {                                                                      \
            std::fprintf(stderr, "cuBLAS error %d: %s\n", status, #call);     \
            std::exit(EXIT_FAILURE);                                           \
        }                                                                      \
    } while (0)

using gpu_itr::SumOp;

float elapsed_ms(cudaEvent_t start, cudaEvent_t stop)
{
    float elapsed = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&elapsed, start, stop));
    return elapsed;
}

template <typename Fn>
float run_benchmark(cudaEvent_t start,
                    cudaEvent_t stop,
                    int warmups,
                    int runs,
                    Fn&& launch)
{
    for (int i = 0; i < warmups; ++i)
    {
        launch();
        CUDA_CHECK(cudaGetLastError());
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    float total_ms = 0.0f;
    for (int i = 0; i < runs; ++i)
    {
        CUDA_CHECK(cudaEventRecord(start));
        launch();
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaEventRecord(stop));
        CUDA_CHECK(cudaEventSynchronize(stop));
        total_ms += elapsed_ms(start, stop);
    }
    return total_ms / static_cast<float>(runs);
}

struct ReduceCheck
{
    float actual = 0.0f;
    float rel_err = 0.0f;
    float expected_rel_err = 0.0f;
    bool ok = false;
};

template <typename Fn>
ReduceCheck verify_reduce(float* reduce_out,
                          float cublas_ref,
                          float expected,
                          Fn&& launch)
{
    CUDA_CHECK(cudaMemset(reduce_out, 0, sizeof(float)));
    launch();
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    ReduceCheck res {};
    CUDA_CHECK(cudaMemcpy(&res.actual, reduce_out, sizeof(float),
                          cudaMemcpyDeviceToHost));
    const float abs_err = std::fabs(res.actual - cublas_ref);
    res.rel_err = abs_err / std::max(std::fabs(cublas_ref), 1e-6f);
    res.expected_rel_err =
        std::fabs(res.actual - expected) / std::max(std::fabs(expected), 1e-6f);
    res.ok = std::isfinite(res.actual) && std::isfinite(cublas_ref) &&
             res.rel_err <= 1e-4f && res.expected_rel_err <= 1e-4f;
    return res;
}

} // namespace

int main()
{
    constexpr int n = 1024;
    constexpr std::uint64_t reduce_n = 32ull * 1024ull * 1024ull;
    constexpr int matmul_warmups = 10;
    constexpr int matmul_runs = 100;
    constexpr int reduce_warmups = 10;
    constexpr int reduce_runs = 100;

    cudaDeviceProp prop {};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    std::printf("GPU: %s\n", prop.name);
    CUDA_CHECK(cudaFree(0));

    float *a = nullptr, *b = nullptr, *matmul_out = nullptr, *cublas_out = nullptr;
    CUDA_CHECK(cudaMalloc(&a, n * n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&b, n * n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&matmul_out, n * n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&cublas_out, n * n * sizeof(float)));

    std::vector<float> host_a(n * n);
    std::vector<float> host_b(n * n);
    for (int i = 0; i < n * n; ++i)
    {
        host_a[i] = 0.001f * ((i * 37) % 101 - 50);
        host_b[i] = 0.001f * ((i * 73) % 101 - 50);
    }
    CUDA_CHECK(cudaMemcpy(a, host_a.data(), host_a.size() * sizeof(float),
                          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(b, host_b.data(), host_b.size() * sizeof(float),
                          cudaMemcpyHostToDevice));

    const size_t dims_a[] = {static_cast<size_t>(n), static_cast<size_t>(n)};
    const int64_t strides_a[] = {static_cast<int64_t>(n), 1};
    const size_t dims_b[] = {static_cast<size_t>(n), static_cast<size_t>(n)};
    const int64_t strides_b[] = {static_cast<int64_t>(n), 1};
    const size_t dims_out[] = {static_cast<size_t>(n), static_cast<size_t>(n)};
    const int64_t strides_out[] = {static_cast<int64_t>(n), 1};

    gpu_itr::TensorItr<float> a_itr(a, dims_a, strides_a, 2);
    gpu_itr::TensorItr<float> b_itr(b, dims_b, strides_b, 2);
    gpu_itr::TensorItr<float> out_itr(matmul_out, dims_out, strides_out, 2);

    dim3 matmul_grid((n + 31) / 32, (n + 31) / 32);
    dim3 matmul_block(128);

    cudaEvent_t start {}, stop {};
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    cublasHandle_t handle {};
    CUBLAS_CHECK(cublasCreate(&handle));
    const float alpha = 1.0f;
    const float beta = 0.0f;

    CUDA_CHECK(cudaMemset(matmul_out, 0, n * n * sizeof(float)));
    CUDA_CHECK(cudaMemset(cublas_out, 0, n * n * sizeof(float)));
    gpu_itr::matmul<float, float, float><<<matmul_grid, matmul_block>>>(
        a_itr, b_itr, out_itr, n * n,
        n, n, n, n, 1, n, 1);
    CUDA_CHECK(cudaGetLastError());
    CUBLAS_CHECK(cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N,
                             n, n, n, &alpha, b, n, a, n,
                             &beta, cublas_out, n));
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> host_matmul(n * n);
    std::vector<float> host_cublas(n * n);
    CUDA_CHECK(cudaMemcpy(host_matmul.data(), matmul_out,
                          host_matmul.size() * sizeof(float),
                          cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(host_cublas.data(), cublas_out,
                          host_cublas.size() * sizeof(float),
                          cudaMemcpyDeviceToHost));

    float max_abs_err = 0.0f;
    float max_rel_err = 0.0f;
    std::size_t matmul_mismatches = 0;
    int first_row = -1;
    int first_col = -1;
    float first_actual = 0.0f;
    float first_ref = 0.0f;
    for (int i = 0; i < n * n; ++i)
    {
        const float actual = host_matmul[i];
        const float ref = host_cublas[i];
        const float abs_err = std::fabs(actual - ref);
        const float rel_err = abs_err / std::max(std::fabs(ref), 1e-6f);
        if (std::isfinite(abs_err))
        {
            max_abs_err = std::max(max_abs_err, abs_err);
        }
        if (std::isfinite(rel_err))
        {
            max_rel_err = std::max(max_rel_err, rel_err);
        }
        if (!std::isfinite(actual) || !std::isfinite(ref) || abs_err > 1e-2f)
        {
            if (matmul_mismatches == 0)
            {
                first_row = i / n;
                first_col = i % n;
                first_actual = actual;
                first_ref = ref;
            }
            ++matmul_mismatches;
        }
    }
    const bool matmul_ok = (matmul_mismatches == 0);

    const float matmul_ms = run_benchmark(start, stop, matmul_warmups, matmul_runs, [&]() {
        gpu_itr::matmul<float, float, float><<<matmul_grid, matmul_block>>>(
            a_itr, b_itr, out_itr, n * n,
            n, n, n, n, 1, n, 1);
    });

    const float cublas_ms = run_benchmark(start, stop, matmul_warmups, matmul_runs, [&]() {
        CUBLAS_CHECK(cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N,
                                 n, n, n, &alpha, b, n, a, n,
                                 &beta, cublas_out, n));
    });

    float *reduce_input = nullptr, *reduce_out = nullptr;
    CUDA_CHECK(cudaMalloc(&reduce_input, reduce_n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&reduce_out, sizeof(float)));

    std::vector<float> host_reduce(reduce_n, 1.0f);
    CUDA_CHECK(cudaMemcpy(reduce_input, host_reduce.data(),
                          reduce_n * sizeof(float), cudaMemcpyHostToDevice));

    const size_t reduce_dims[] = {reduce_n};
    const int64_t reduce_strides[] = {1};
    gpu_itr::TensorItr<float> reduce_itr(reduce_input, reduce_dims,
                                         reduce_strides, 1);
    gpu_itr::TensorItr<float> reduce_out_itr(reduce_out, nullptr, nullptr, 0);

    gpu_itr::ReducePlan reduce_plan {};
    reduce_plan.free_dims[0] = 1;
    reduce_plan.free_strides[0] = 0;
    reduce_plan.reduce_dims[0] = reduce_n;
    reduce_plan.reduce_strides[0] = 1;
    reduce_plan.reduce_ndim = 1;
    reduce_plan.free_ndim = 1;

    SumOp sum_op {};
    dim3 reduce_grid(1);
    dim3 reduce_block(1024);
    dim3 reduce_warp_grid(1);
    dim3 reduce_warp_block(32);
    float *ones = nullptr;
    CUDA_CHECK(cudaMalloc(&ones, reduce_n * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(ones, host_reduce.data(),
                          reduce_n * sizeof(float), cudaMemcpyHostToDevice));

    float reduce_cublas_ref = 0.0f;
    CUBLAS_CHECK(cublasSdot(handle, static_cast<int>(reduce_n),
                            reduce_input, 1, ones, 1, &reduce_cublas_ref));
    CUDA_CHECK(cudaDeviceSynchronize());

    const float expected_reduce = static_cast<float>(reduce_n);
    const ReduceCheck reduce_check = verify_reduce(
        reduce_out, reduce_cublas_ref, expected_reduce, [&]() {
            gpu_itr::reduce_block_accum_impl<float, SumOp><<<reduce_grid, reduce_block,
                                                              reduce_block.x * sizeof(float)>>>(
                reduce_itr, reduce_out_itr, reduce_n, 1, reduce_plan, sum_op);
        });
    const ReduceCheck reduce_warp_check = verify_reduce(
        reduce_out, reduce_cublas_ref, expected_reduce, [&]() {
            gpu_itr::reduce_warp_impl<float, SumOp><<<reduce_warp_grid, reduce_warp_block>>>(
                reduce_itr, reduce_out_itr, reduce_n, 1, reduce_plan, sum_op);
        });

    const float reduce_ms = run_benchmark(start, stop, reduce_warmups, reduce_runs, [&]() {
        gpu_itr::reduce_block_accum_impl<float, SumOp><<<reduce_grid, reduce_block,
                                                          reduce_block.x * sizeof(float)>>>(
            reduce_itr, reduce_out_itr, reduce_n, 1, reduce_plan, sum_op);
    });

    const float reduce_warp_ms = run_benchmark(start, stop, reduce_warmups, reduce_runs, [&]() {
        gpu_itr::reduce_warp_impl<float, SumOp><<<reduce_warp_grid, reduce_warp_block>>>(
            reduce_itr, reduce_out_itr, reduce_n, 1, reduce_plan, sum_op);
    });

    float dot_result = 0.0f;
    const float cublas_reduce_ms = run_benchmark(start, stop, reduce_warmups, reduce_runs, [&]() {
        CUBLAS_CHECK(cublasSdot(handle, static_cast<int>(reduce_n),
                                reduce_input, 1, ones, 1, &dot_result));
    });

    const double matmul_gflops =
        2.0 * n * n * n / 1e9;
    std::printf("\nMatmul (%d x %d x %d), average over %d runs\n",
                n, n, n, matmul_runs);
    std::printf("  correctness: %s  max_abs_err=%.6e  max_rel_err=%.6e  mismatches=%zu\n",
                matmul_ok ? "PASS" : "FAIL",
                max_abs_err,
                max_rel_err,
                matmul_mismatches);
    if (!matmul_ok)
    {
        std::printf("  first_mismatch: (%d, %d) actual=%.6f ref=%.6f\n",
                    first_row, first_col, first_actual, first_ref);
    }
    std::printf("  matmul.cu:  %8.3f ms  %8.1f GFLOPS\n",
                matmul_ms, matmul_gflops / (matmul_ms / 1000.0));
    std::printf("  cuBLAS:     %8.3f ms  %8.1f GFLOPS\n",
                cublas_ms, matmul_gflops / (cublas_ms / 1000.0));

    std::printf("\nReduce (%llu floats), average over %d runs\n",
                static_cast<unsigned long long>(reduce_n), reduce_runs);
    std::printf("  correctness (block_accum): %s  actual=%.1f  cublas_ref=%.1f  expected=%.1f  rel_err=%.6e  expected_rel_err=%.6e\n",
                reduce_check.ok ? "PASS" : "FAIL",
                reduce_check.actual,
                reduce_cublas_ref,
                expected_reduce,
                reduce_check.rel_err,
                reduce_check.expected_rel_err);
    std::printf("  correctness (warp):        %s  actual=%.1f  cublas_ref=%.1f  expected=%.1f  rel_err=%.6e  expected_rel_err=%.6e\n",
                reduce_warp_check.ok ? "PASS" : "FAIL",
                reduce_warp_check.actual,
                reduce_cublas_ref,
                expected_reduce,
                reduce_warp_check.rel_err,
                reduce_warp_check.expected_rel_err);
    std::printf("  reduce_block_accum_impl: %8.3f ms\n", reduce_ms);
    std::printf("  reduce_warp_impl:        %8.3f ms\n", reduce_warp_ms);
    std::printf("  cuBLAS SDOT:             %8.3f ms\n", cublas_reduce_ms);

    CUBLAS_CHECK(cublasDestroy(handle));
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    CUDA_CHECK(cudaFree(a));
    CUDA_CHECK(cudaFree(b));
    CUDA_CHECK(cudaFree(matmul_out));
    CUDA_CHECK(cudaFree(cublas_out));
    CUDA_CHECK(cudaFree(reduce_input));
    CUDA_CHECK(cudaFree(reduce_out));
    CUDA_CHECK(cudaFree(ones));
    return EXIT_SUCCESS;
}
