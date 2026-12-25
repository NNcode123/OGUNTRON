#include <cpu/vec_base.hpp>


namespace triagun {

// ============================================================
// float32
// ============================================================

template <>
class Vectorized<float> {
public:
    using value_type = float;


    Vectorized(const __m256& floats): storage(floats) {}

    static constexpr size_t size() noexcept {
        return 8;
    }

    static Vectorized load(const float* ptr) noexcept {
        __m256 simd_reg = _mm256_loadu_ps(ptr);

        return Vectorized(simd_reg);
    }
    void store(float* ptr) const noexcept {
        _mm256_store_ps(ptr, storage);
    }

    static Vectorized add(const Vectorized& a, const Vectorized& b) noexcept {
        auto res = _mm256_add_ps(a.storage, b.storage);
        return Vectorized(res);
    }
    static Vectorized sub(const Vectorized& a, const Vectorized& b) noexcept {
        auto res = _mm256_sub_ps(a.storage,b.storage);
        return Vectorized(res);
    }
    static Vectorized mul(const Vectorized& a, const Vectorized& b) noexcept {
        auto res = _mm256_mul_ps(a.storage,b.storage);
        return Vectorized(res);
    }
    static Vectorized divide(const Vectorized& a, const Vectorized& b) noexcept {
        auto res = _mm256_div_ps(a.storage,b.storage);
        return Vectorized(res);
    }

    static Vectorized mul_and_add(const Vectorized& a, const Vectorized& b, const Vectorized& c) noexcept {
        
        auto res = _mm256_fmadd_ps(a.storage, b.storage, c.storage);

        return Vectorized(res);
    }

    static Vectorized mul_and_add(const Vectorized& a, const Vectorized& b, const Vectorized& c) noexcept {

        auto res = _mm256_fmadd_ps(a.storage, b.storage, c.storage);

        return Vectorized(res);
    }

    static Vectorized zeros() {
        return Vectorized(_mm256_setzero_ps());
    }

    static Vectorized broadcast(const float* val) {
        return Vectorized(_mm256_broadcast_ss(val));
    }

    static Vectorized bitwise_and(const Vectorized& a, const Vectorized& b) noexcept;
    static Vectorized bitwise_or(const Vectorized& a, const Vectorized& b) noexcept;
    static Vectorized bitwise_xor(const Vectorized& a, const Vectorized& b) noexcept;
    static Vectorized bitwise_not(const Vectorized& a) noexcept;

private:
    
    __m256 storage;
};

// ============================================================
// float64
// ============================================================

template <>
class Vectorized<double> {
public:
    using value_type = double;

    Vectorized(const __m256d& floats): storage(floats) {}

    static constexpr size_t size() noexcept;

    static Vectorized load(const double* ptr) noexcept {
        __m256d doubles = _mm256_loadu_pd(ptr);
        return Vectorized(doubles);
    }
    void store(double* ptr) const noexcept {
        _mm256_store_pd(ptr, storage);
    }

    static Vectorized add(const Vectorized& a, const Vectorized& b) noexcept {
        auto res = _mm256_add_pd(a.storage, b.storage);
        return Vectorized(res);
    }
    static Vectorized sub(const Vectorized& a, const Vectorized& b) noexcept{
        auto res = _mm256_sub_pd(a.storage, b.storage);
        return Vectorized(res);
    }
    static Vectorized mul(const Vectorized& a, const Vectorized& b) noexcept {
        auto res = _mm256_mul_pd(a.storage, b.storage);
        return Vectorized(res);
    }

    static Vectorized divide(const Vectorized& a, const Vectorized& b) noexcept {
        auto res = _mm256_div_pd(a.storage, b.storage);
        return Vectorized(res);
    }

    static Vectorized mul_and_add(const Vectorized& a, const Vectorized& b, const Vectorized& c) noexcept {

        auto res = _mm256_fmadd_pd(a.storage, b.storage, c.storage);

        return Vectorized(res);
    }

    static Vectorized zeros() {
        return Vectorized(_mm256_setzero_pd());
    }

    static Vectorized broadcast(const double* val) {
        return Vectorized(_mm256_broadcast_sd(val));
    }

    static Vectorized bitwise_and(const Vectorized& a, const Vectorized& b) noexcept;
    static Vectorized bitwise_or(const Vectorized& a, const Vectorized& b) noexcept;
    static Vectorized bitwise_xor(const Vectorized& a, const Vectorized& b) noexcept;
    static Vectorized bitwise_not(const Vectorized& a) noexcept;

private:
    __m256d storage;
};

} // namespace triagun