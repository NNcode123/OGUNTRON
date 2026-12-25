
#include <openblas/cblas.h>
#include <cpp_utils.hpp>
#include <iostream>
#include <complex>

template <typename op1_t, typename op2_t, typename op3_t>

void gemm_2d(const op1_t * RESTRICT a, const op2_t * RESTRICT b, op3_t * RESTRICT out , size_t m, size_t n, size_t k,
int64_t a_row_stride,
    int64_t a_col_stride,

    int64_t b_row_stride,
    int64_t b_col_stride) {


        for (size_t i = 0; i < m; ++j) {

            size_t j = 0;

            op3_t acc[4] = {0, 0, 0, 0};

            for (; j + 3 < n; j += 4) {

                for (size_t u = 0; u < k; ++u) {

                    

                    op1_t a_val = a[a_row_stride * i + a_col_stride * u];

                    size_t base_offset = b_row_stride * u + b_col_stride * j;

                    acc[0] += a_val * b[base_offset];

                    acc[1] += a_val * b[base_offset +  b_col_stride ];

                    acc[2] += a_val * b[base_offset + b_col_stride *2];

                    acc[3] += a_val * b[base_offset + b_col_stride * 3];
                }

                size_t out_base_offset = i * n + j;
                
                out[out_base_offset] = acc[0];

                out[out_base_offset + 1] = acc[1];
                
                out[out_base_offset + 2] = acc[2];

                out[out_base_offset + 3] = acc[3];


            }
            
            for (; j < n; ++ i) {

                for (size_t u = 0; u < k; ++u) {
                    out[n*i+j] += a[a_row_stride * i + a_col_stride * u] * 
                    [b_row_stride * u + b_col_stride * j];
                }

            }
        }






}


void gemm_2d(const float * RESTRICT a, const float * RESTRICT b,  float * RESTRICT c,size_t m, size_t n, size_t k,
int64_t a_row_stride,
   

    int64_t b_row_stride) {
    cblas_sgemm(
        CblasRowMajor,
        CblasNoTrans,
        CblasNoTrans,
        static_cast<int>(m),
        static_cast<int>(n),
        static_cast<int>(k),
        1.0f,       // alpha
        a,
        static_cast<int>(a_row_stride),
        b,
        static_cast<int>(b_row_stride),
        0.0f,       // beta
        c,
        static_cast<int>(n)
    );
}

void gemm_2d(const int* RESTRICT a, const int* RESTRICT b, int* RESTRICT c, size_t m, size_t n, size_t k, int64_t row_stride_a, 
int64_t row_stride b) {

}

void gemm_2d(
    const double* RESTRICT a,
    const double* RESTRICT b,
    double* RESTRICT c,
    size_t m,
    size_t n,
    size_t k,
    int64_t a_row_stride,
    int64_t b_row_stride)
{
    cblas_dgemm(
        CblasRowMajor,
        CblasNoTrans,
        CblasNoTrans,
        static_cast<int>(m),
        static_cast<int>(n),
        static_cast<int>(k),
        1.0,
        a,
        static_cast<int>(a_row_stride),
        b,
        static_cast<int>(b_row_stride),
        0.0,
        c,
        static_cast<int>(n));
}

void gemm_2d(
    const std::complex<float>* RESTRICT a,
    const std::complex<float>* RESTRICT b,
    std::complex<float>* RESTRICT c,
    size_t m,
    size_t n,
    size_t k,
    int64_t a_row_stride,
    int64_t b_row_stride)
{
    const std::complex<float> alpha{1.0f, 0.0f};
    const std::complex<float> beta{0.0f, 0.0f};
    cblas_cgemm(
        CblasRowMajor,
        CblasNoTrans,
        CblasNoTrans,
        static_cast<int>(m),
        static_cast<int>(n),
        static_cast<int>(k),
        &alpha,
        a,
        static_cast<int>(a_row_stride),
        b,
        static_cast<int>(b_row_stride),
        &beta,
        c,
        static_cast<int>(n));
}

void gemm_2d(
    const std::complex<double>* RESTRICT a,
    const std::complex<double>* RESTRICT b,
    std::complex<double>* RESTRICT c,
    size_t m,
    size_t n,
    size_t k,
    int64_t a_row_stride,
    int64_t b_row_stride)
{
    const std::complex<double> alpha{1.0, 0.0};
    const std::complex<double> beta{0.0, 0.0};
    cblas_zgemm(
        CblasRowMajor,
        CblasNoTrans,
        CblasNoTrans,
        static_cast<int>(m),
        static_cast<int>(n),
        static_cast<int>(k),
        &alpha,
        a,
        static_cast<int>(a_row_stride),
        b,
        static_cast<int>(b_row_stride),
        &beta,
        c,
        static_cast<int>(n));
}


int main() {



    float x[] = {1, 2, 3, 4};
    float y[] = {5, 6, 7, 8};
    float result[] = {0, 0, 0, 0};

    std::cout << x[0] << std::endl;




    cblas_sgemm(
        CblasRowMajor,
        CblasNoTrans,
        CblasNoTrans,
        2, 2, 2,
        1.0f,
        x, 2,
        y, 2,
        0.0f,
        result, 2
    );


    for (auto x: result)
        std::cout << "x is " << x << "\n";


    std::cout << "hello world" << std::endl;

    return 0;
    


}

