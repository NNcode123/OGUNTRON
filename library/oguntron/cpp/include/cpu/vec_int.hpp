#include <cpu/vec_base.hpp>

namespace triagun {

template <>
class Vectorized<std::int32_t> {
public:
    using value_type = std::int32_t;

    Vectorized(const __m512i& integers) : storage(integers) {}

    static constexpr size_t size() noexcept {
        return 16;
    }

    static Vectorized load(const std::int32_t* ptr) noexcept {
        return Vectorized(_mm512_loadu_si512(static_cast<const void*>(ptr)));
    }

    void store(std::int32_t* ptr) const noexcept {
        _mm512_storeu_si512(static_cast<void*>(ptr), storage);
    }

    static Vectorized add(const Vectorized& a, const Vectorized& b) noexcept {
        return Vectorized(_mm512_add_epi32(a.storage, b.storage));
    }

    static Vectorized sub(const Vectorized& a, const Vectorized& b) noexcept {
        return Vectorized(_mm512_sub_epi32(a.storage, b.storage));
    }

    static Vectorized mul(const Vectorized& a, const Vectorized& b) noexcept {
        return Vectorized(_mm512_mullo_epi32(a.storage, b.storage));
    }

    static Vectorized divide(const Vectorized& a, const Vectorized& b) noexcept;

    static Vectorized mul_and_add(
        const Vectorized& a,
        const Vectorized& b,
        const Vectorized& c) noexcept;

    static Vectorized zeros() noexcept {
        return Vectorized(_mm512_setzero_si512());
    }

    static Vectorized broadcast(const std::int32_t* val) noexcept {
        return Vectorized(_mm512_set1_epi32(*val));
    }

    static Vectorized bitwise_and(const Vectorized& a, const Vectorized& b) noexcept {
        return Vectorized(_mm512_and_si512(a.storage, b.storage));
    }

    static Vectorized bitwise_or(const Vectorized& a, const Vectorized& b) noexcept {
        return Vectorized(_mm512_or_si512(a.storage, b.storage));
    }

    static Vectorized bitwise_xor(const Vectorized& a, const Vectorized& b) noexcept {
        return Vectorized(_mm512_xor_si512(a.storage, b.storage));
    }

    static Vectorized bitwise_not(const Vectorized& a) noexcept {
        return Vectorized(_mm512_ternarylogic_epi32(a.storage, a.storage, a.storage, 0x55));
    }

private:
    __m512i storage;
};

} // namespace triagun