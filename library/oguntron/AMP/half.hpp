#pragma once
#include <cstdint>
#include <iostream>

struct alignas(1) half {
    uint8_t bits;
};
