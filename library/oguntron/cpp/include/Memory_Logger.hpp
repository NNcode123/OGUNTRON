#pragma once

#include <library/oguntron/cpp/include/Storage/Allocator.hpp>

#include <cstddef>

#include <cstdint>

#include <mutex>

#include <vector>

enum class AllocationStatus
{
    Allocated,
    Released,
    Reused
};

struct AllocationState
{
    uint64_t id;
    void* address;
    size_t size;
    Device device;
    AllocationStatus status;
};

struct Logger
{
private:

    std::vector<AllocationState> allocations;
    std::mutex mutex;

public:

    void log_allocation(void* address, size_t size, Device device);

    void log_release(void* address);

    void log_reuse(void* address, size_t size, Device device);

    std::vector<AllocationState> get_allocations();

    void print_logs() const;

    void print_last_memory_op() const;

    void evict_last_log();

};


/*Marked inline so every translation unit shares one logger.
 If the logger was marked static inline, then every translation unit would have it's own copy. */

inline Logger memory_logger{};