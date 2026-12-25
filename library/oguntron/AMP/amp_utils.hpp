#include <cstdint>
#include <memory>

uint32_t fp32_to_bits(float value){

    uint32_t bits;

    std::memcpy(&bits, &value, sizeof(bits));

    return bits;

} 