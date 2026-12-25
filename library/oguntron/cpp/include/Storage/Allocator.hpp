#pragma once

#include <cstddef>
#include <VectorRef.hpp>
#include <unordered_map>
#include <unordered_set>
#include <atomic>
#include <cuda/cuda_utils.hpp>
#include <mutex>
#include <map>
#include <memory>
#include <functional>
#include <concepts>
#include <stdexcept>
#include <type_traits>
#include <utility>

namespace
{

    static constexpr size_t maxCoalesceSize = 100000;

    static constexpr size_t minSplitSize = 500;

    static constexpr size_t alignmentSize = 128;

    static constexpr size_t MiB = 1024 * 1024;

    static constexpr size_t SMALL_ALLOCATION_THRESHOLD = 1 * MiB;

    static constexpr size_t MEDIUM_ALLOCATION_THRESHOLD = 10 * MiB;

    static constexpr size_t SMALL_SEGMENT_SIZE = 2 * MiB;

    static constexpr size_t MEDIUM_SEGMENT_SIZE = 20 * MiB;

    static constexpr size_t LARGE_SEGMENT_GRANULARITY = 2 * MiB;

    size_t calculate_segment_size(size_t requested_size)
    {

        if (requested_size == 0)
        {
            throw std::invalid_argument("Requested allocation size cannot be zero");
        }

        if (requested_size <= SMALL_ALLOCATION_THRESHOLD)
        {
            return SMALL_SEGMENT_SIZE;
        }

        if (requested_size < MEDIUM_ALLOCATION_THRESHOLD)
        {
            return MEDIUM_SEGMENT_SIZE;
        }

        // Round large allocations up to the nearest 2 MiB.
        const size_t remainder = requested_size % LARGE_SEGMENT_GRANULARITY;

        if (remainder == 0)
        {
            return requested_size;
        }

        const size_t padding = LARGE_SEGMENT_GRANULARITY - remainder;

        if (requested_size > std::numeric_limits<size_t>::max() - padding)
        {
            throw std::overflow_error("Segment size overflow");
        }

        return requested_size + padding;
    }

    size_t align_offset(size_t offset)
    {
        return OGU_ALIGN_UP(offset, ::alignmentSize);
    }

} // namespace

enum class Device
{
    CPU = 0,
    CUDA = 1,
    NUM_DEVICES = 2,
};

struct FunctionContext;

struct DataPtr
{
    void* buffer = nullptr;

    void (*dtor)(void*) = nullptr;

    void* context = nullptr;

    std::size_t bytes_size = 0;

    Device device = Device::CPU;

    DataPtr() = default;

    DataPtr(void* buffer, void (*dtor)(void*), std::size_t bytes_size, Device device)

        : buffer(buffer), dtor(dtor), context(nullptr), bytes_size(bytes_size), device(device)
    {
    }

    DataPtr(void* buffer, void* context, std::size_t bytes_size, Device device)
        : buffer(buffer), dtor(nullptr), context(context), bytes_size(bytes_size), device(device)
    {
    }

    DataPtr(DataPtr&& other) noexcept
        : buffer(other.buffer), dtor(other.dtor), context(other.context),
          bytes_size(other.bytes_size), device(other.device)
    {
        other.buffer = nullptr;
        other.dtor = nullptr;
        other.context = nullptr;
        other.bytes_size = 0;
    }

    Device getDevice() const {
        return device;
    }

    ~DataPtr()
    {
        if (buffer != nullptr && dtor != nullptr)
        {
            dtor(buffer);
        }
        else if (context)
        {
            delete static_cast<FunctionContext*>(context);
        }
    }

    DataPtr(const DataPtr&) = delete;
    DataPtr& operator=(const DataPtr&) = delete;
    DataPtr& operator=(DataPtr&&) = delete;
};

struct FunctionContext
{
    void* ptr;
    std::function<void(void*)> context;

    ~FunctionContext()
    {
        if (ptr)
        {
            context(ptr);
        }
    }
};

inline void destroy_function_context(void* context)
{
}

inline DataPtr make_DataPtr(void* ptr,
                            std::function<void(void*)> ctx_deleter,
                            std::size_t bytes_size,
                            Device device)
{
    return DataPtr{ptr, new FunctionContext{ptr, ctx_deleter}, bytes_size, device};
}

struct Allocator
{
    virtual DataPtr allocate(std::size_t bytes) = 0;
    virtual void* raw_allocate(std::size_t bytes) = 0;
    virtual void free(void* ptr) const = 0;
    virtual ~Allocator() = default;
};

struct CPUPool
{

    /*
    struct CPU_BLock{
        void * ptr;
        size_t capacity;
        size_t used_bytes;



    };

    struct DeallocInfo {
        CPU_Block * parent_block;

        size_t offset;

        size_t size;

    };


    */

    std::map<size_t, VectorRef<void*, 20>> available_alloc;

    // std::map<size_t, VectorRef<CPU_Block, 20>> available_alloc;

    std::unordered_map<void*, size_t> alloc_size_table;

    // std::map<void*, DeAllocInfo> alloc_size_table;

  public:
    void* alloc(size_t size);

    void free(void* ptr);

    void free_cache();

    void search_for_or_alloc(size_t size);

    ~CPUPool()
    {
        free_cache();
    }
};

struct CPUAllocator : Allocator
{

    static inline std::unique_ptr<CPUPool> pool = std::make_unique<CPUPool>();

  public:
    // std::unique_ptr<CPUPool>

    DataPtr allocate(std::size_t bytes) override;

    void* raw_allocate(std::size_t bytes) override;

    void free(void* ptr) const override;

    static void deleteFn(void*);

    const std::unique_ptr<CPUPool>& get_pool()
    {
        return pool;
    }
};

struct Segment;

struct Block
{

    size_t begin_offset;

    size_t size;

    // cudaStream_t stream;

    bool is_allocated = false;

    Segment* p_segment;

    Block* next{nullptr};

    Block* prev{nullptr};
};

struct GPUPool;

struct Segment
{

    void* ptr;

    size_t capacity;

    size_t byte_offset;

    size_t allocated_bytes;

    std::vector<std::unique_ptr<Block>> blocks;

    GPUPool* parent_pool;

    ~Segment()
    {

        if (ptr)
        {

            aligned_free_cuda(ptr);
        }

        blocks.clear();
    }
};

struct GPUPool
{

    std::vector<std::unique_ptr<Segment>> segments;

    std::unordered_map<void*, Block*> blocks;

    std::map<size_t, std::unordered_set<Block*>> free_blocks;

  public:
    void free(void* ptr);

    void* allocate(size_t size);

    Block* find_free_block(size_t requested_size);

    Segment* create_segment(size_t capacity);

    void add_segment_to_pool(Segment* segment);

    Block* allocate_from_segment(

        Segment* segment, size_t requested_size);

    void freeBlock(Block* block);

    void coalesceBlock(Block* block1, Block* block2);

    void remove_block_and_connect_neighbor(Block* block);

    void freeSegment(Segment* segment);
};

struct GPUAllocator : Allocator
{

    static inline std::unique_ptr<GPUPool> pool = std::make_unique<GPUPool>();

  public:
    DataPtr allocate(std::size_t bytes) override;

    void* raw_allocate(std::size_t bytes) override;

    static void deleteFN(void* ptr);

    void free(void* ptr) const override;
};

static CPUAllocator cpu_alloc{};

static GPUAllocator gpu_alloc{};

extern std::atomic<CPUAllocator*> cpu_allocator;

extern std::atomic<GPUAllocator*> gpu_allocator;

Allocator* getAllocator(Device d);