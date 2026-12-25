#pragma once
#include <cstdint>
#include <iostream>
#include "amp_utils.hpp"


struct alignas(2) bfloat {
    uint16_t bits;

    bfloat() {}

    uint16_t float_to_bfloat(float val) {

        uint32_t bits = fp32_to_bits(val);

        uint32_t sign = bits >> 31;

        uint8_t exp = (bits >> 23) & (0xFF);

        uint32_t mantissa = (bits) & 0x7FFFFF;


    }

    bfloat(float val): bits(float_to_bfloat(val)) {}

    
};