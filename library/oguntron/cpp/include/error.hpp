#pragma once
#include <exception>
#include <stdexcept>
#include <string>
#include <sstream>
#include <utility>
#include <vector>
#include <limits>
#include "cpp_utils.hpp"

inline std::string pyq_shape_string(const std::vector<std::size_t>& shape)
{
    std::ostringstream out;
    out << '[';
    for (std::size_t i = 0; i < shape.size(); ++i)
    {
        if (i != 0)
        {
            out << ", ";
        }
        out << shape[i];
    }
    out << ']';
    return out.str();
}

template <typename T> inline std::string pyq_indices_string(const std::vector<T>& indices)
{
    std::ostringstream out;
    out << '[';
    for (std::size_t i = 0; i < indices.size(); ++i)
    {
        if (i != 0)
        {
            out << ", ";
        }
        out << indices[i];
    }
    out << ']';
    return out.str();
}

template <typename... Args> inline std::string pyq_build_message(Args&&... args)
{
    std::ostringstream out;
    (out << ... << std::forward<Args>(args));
    return out.str();
}

#define OGU_DETAIL_BUILD_MESSAGE(...) pyq_build_message(__VA_ARGS__)

#define OGU_CHECK(condition, ...)                                                                  \
    do                                                                                             \
    {                                                                                              \
        if (!(condition))                                                                          \
        {                                                                                          \
            throw std::runtime_error(OGU_DETAIL_BUILD_MESSAGE(__VA_ARGS__));                       \
        }                                                                                          \
    } while (0)

inline std::size_t pyq_checked_shape_size(const std::vector<std::size_t>& shape,
                                          const char* operation)
{
    std::size_t size = 1;
    for (std::size_t axis = 0; axis < shape.size(); ++axis)
    {
        OGU_CHECK(shape[axis] == 0 || size <= std::numeric_limits<std::size_t>::max() / shape[axis],
                  operation,
                  " shape ",
                  pyq_shape_string(shape),
                  " overflows size_t at index ",
                  axis);
        size *= shape[axis];
    }
    return size;
}

#define OGU_CHECK_NOT_NULL(ptr) OGU_CHECK((ptr) != nullptr, "Unexpected null pointer: " #ptr)

#define OGU_CHECK_INDEX(index, size)                                                               \
    OGU_CHECK((index) < (size), "Index out of range: index=", (index), ", size=", (size))

#define OGU_CHECK_ALIGNED(ptr, alignment)                                                          \
    OGU_CHECK(is_aligned((ptr), (alignment)),                                                      \
              "Misaligned pointer: ",                                                              \
              #ptr,                                                                                \
              ", required alignment=",                                                             \
              (alignment))

#define OGU_INTERNAL_ASSERT(condition, ...)                                                        \
    do                                                                                             \
    {                                                                                              \
        if (!(condition))                                                                          \
        {                                                                                          \
            throw std::logic_error(OGU_DETAIL_BUILD_MESSAGE(__VA_ARGS__));                         \
        }                                                                                          \
    } while (0)

#ifndef NDEBUG
#define OGU_INTERNAL_ASSERT_DEBUG_ONLY(condition, ...) OGU_INTERNAL_ASSERT(condition, __VA_ARGS__)
#else
#define OGU_INTERNAL_ASSERT_DEBUG_ONLY(condition, ...)                                             \
    do                                                                                             \
    {                                                                                              \
        (void)sizeof(condition);                                                                   \
    } while (0)
#endif
