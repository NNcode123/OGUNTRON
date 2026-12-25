

#if defined(__AVX512F__) || defined(_M_AVX512F)

    #define AVX512

    #define AVX2

#elif defined(__AVX2__) || defined(_M_AVX2__)

    #define AVX2

#endif



#include <immintrin.h>



void avx2_load_256() {
    
}








