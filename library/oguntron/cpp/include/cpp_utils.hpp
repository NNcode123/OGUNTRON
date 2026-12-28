#pragma once
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <new>

#include <utility>

#ifdef _WIN32
#include <malloc.h>
#endif


#ifdef _WIN32
#define RESTRICT __restrict

#else
#define RESTRICT __restrict__
#endif

#define OGU_ALIGN_UP(value, alignment) (((value) + ((alignment) - 1)) & ~((alignment) - 1))



inline void* allocate_aligned_cpu(std::size_t bytes, std::size_t alignment)
{

#ifdef _WIN32
    void* ptr = _aligned_malloc(bytes, alignment);
#else
    bytes = OGU_ALIGN_UP(bytes, alignment);
    void* ptr = std::aligned_alloc(alignment, bytes);
#endif

    if (ptr == nullptr)
    {
        throw std::bad_alloc();
    }

    return ptr;
}

inline void free_aligned_cpu(void* ptr) noexcept
{
#ifdef _WIN32
    _aligned_free(ptr);
#else
    std::free(ptr);
#endif
}

inline bool is_aligned(const void* ptr, std::size_t alignment) noexcept
{
    if (ptr == nullptr || alignment == 0)
    {
        return false;
    }

    return reinterpret_cast<std::uintptr_t>(ptr) % alignment == 0;
}
