#include <library/oguntron/cpp/include/Storage/Allocator.hpp>
#include <library/oguntron/cpp/include/cpp_utils.hpp>

#include <exception>

std::atomic<CPUAllocator*> cpu_allocator{&cpu_alloc};
std::atomic<GPUAllocator*> gpu_allocator{&gpu_alloc};

void* CPUPool::alloc(size_t size)
{

    auto itr = available_alloc.find(size);

    if (itr == available_alloc.end())
    {

        try
        {

            void* ptr = allocate_aligned_cpu(size, ::alignmentSize);

            alloc_size_table[ptr] = size;

            return ptr;
        }

        catch (...)
        {
            free_cache();
            throw;
        }
    }

    void* ptr = available_alloc[size].back();

    available_alloc[size].pop_back();

    if (available_alloc[size].empty())
    {
        available_alloc.erase(itr);
    }

    alloc_size_table[ptr] = size;

    return ptr;
}

void CPUPool::free(void* ptr)
{

    auto itr = alloc_size_table.find(ptr);

    if (itr == alloc_size_table.end())
    {
        throw std::runtime_error("");
    }

    size_t alloc_size = itr->second;

    alloc_size_table.erase(ptr);

    available_alloc[alloc_size].push_back(ptr);
}

void CPUPool::free_cache()
{
    for (auto&& [size, ptrs_at_size] : available_alloc)
    {

        for (auto& ptr : ptrs_at_size)
        {

            free_aligned_cpu(ptr);

            alloc_size_table.erase(ptr);
        }
    }

    available_alloc.clear();
}

void CPUPool::search_for_or_alloc(size_t)
{
}

void CPUAllocator::deleteFn(void* ptr)
{
    pool->free(ptr);
}

void* CPUAllocator::raw_allocate(std::size_t size)
{
    if (!pool)
    {
        throw std::runtime_error("CPU allocator pool is not initialized");
    }
    return pool->alloc(size);
}

DataPtr CPUAllocator::allocate(std::size_t size)
{
    void* ptr = raw_allocate(size);

    return DataPtr(ptr, &deleteFn, size, Device::CPU);
}

void CPUAllocator::free(void* ptr) const
{

    pool->free(ptr);
}

/*
Block* GPUPool::allocate_block(size_t) {
    return nullptr;
}
*/

/*
void* allocate(size_t size) {
 return nullptr;
}
 */

Block* GPUPool::find_free_block(size_t size)
{
    auto itr = free_blocks.lower_bound(size);

    if (itr != free_blocks.end())
    {

        auto& seg_block_size = itr->second;

        size_t blck_size = itr->first;

        Block* blck = *seg_block_size.begin();

        blck->is_allocated = true;

        size_t new_size = blck_size - size;

        auto& seg = blck->p_segment->blocks;

        Segment* p_seg = blck->p_segment;

        Block* next_blck = blck->next;

        size_t cur_offset = ::align_offset(blck->begin_offset + size);

        size_t next_offset = next_blck ? next_blck->begin_offset : p_seg->capacity;

        if (next_offset >= cur_offset)
        {
            new_size = next_offset - cur_offset;
        }

        if (new_size > 0)
        {

            Block* new_blck = new Block{.begin_offset = cur_offset,
                                        .size = new_size,
                                        .is_allocated = false,
                                        .p_segment = blck->p_segment,
                                        .next = nullptr,
                                        .prev = nullptr};

            blck->next = new_blck;

            blck->size = size;

            new_blck->prev = blck;

            new_blck->next = next_blck;

            if (next_blck)
            {

                next_blck->prev = new_blck;
            }

            auto it = std::find_if(seg.begin(),
                                   seg.end(),
                                   [blck](const std::unique_ptr<Block>& ptr)
                                   {
                                       return ptr.get() == blck;
                                   });

            seg.insert(it, std::unique_ptr<Block>(new_blck));

            free_blocks[new_size].insert(new_blck);
        }

        seg_block_size.erase(blck);

        if (seg_block_size.empty())
        {

            free_blocks.erase(itr);
        }

        return blck;
    }

    return (Block*)nullptr;
}

Segment* GPUPool::create_segment(size_t size)
{

    void* ptr = allocate_aligned_cuda(size, ::alignmentSize);

    Segment* seg = new Segment{ptr, size, 0, 0, {}, this};

    segments.emplace_back(seg);

    return seg;
}

void GPUPool::add_segment_to_pool(Segment* seg)
{
}

Block* GPUPool::allocate_from_segment(Segment* seg, size_t size)
{

    size_t new_offsets = ::align_offset(seg->byte_offset);

    Block* n_block = new Block{new_offsets, size, true, seg, nullptr};

    Block* optr = seg->blocks.empty() ? nullptr : seg->blocks.back().get();

    n_block->prev = optr;

    seg->blocks.emplace_back(n_block);

    if (optr)
    {
        optr->next = n_block;
    }

    return n_block;
}

void GPUPool::freeBlock(Block* block)
{

    block->is_allocated = false;

    Segment* seg = block->p_segment;

    Block* blk_next = block->next;

    while (blk_next && blk_next->size < ::maxCoalesceSize)
    {
        if (block->is_allocated || blk_next->is_allocated)
        {
            break;
        }
        coalesceBlock(block, blk_next);

        blk_next = block->next;
    }

    Block* blck_prev = block->prev;

    Block* blck_cpy = block;

    while (blck_cpy && blck_prev)
    {

        if (blck_cpy->is_allocated || blck_prev->is_allocated)
        {
            break;
        }

        coalesceBlock(blck_prev, blck_cpy);

        blck_prev = blck_prev->prev;

        blck_cpy = blck_cpy->prev;
    }

    free_blocks[blck_cpy->size].insert(blck_cpy);
}

void GPUPool::coalesceBlock(Block* block1, Block* block2)
{

    if (block1->next != block2)
    {
        throw;
    }

    size_t old_size = block1->size;

    block1->size += block2->size;

    Block* nxt = block2->next;

    block1->next = nxt;

    if (nxt)
    {
        nxt->prev = block1;
    }

    free_blocks[block1->size].insert(block1);

    auto& segments = block1->p_segment->blocks;

    auto size_it = free_blocks.find(block2->size);
    if (size_it != free_blocks.end())
    {
        size_it->second.erase(block2);
        if (size_it->second.empty())
        {
            free_blocks.erase(size_it);
        }
    }

    auto blocks_at_old_size = free_blocks.find(old_size);
    if (blocks_at_old_size != free_blocks.end())
    {
        blocks_at_old_size->second.erase(block1);
        if (blocks_at_old_size->second.empty())
        {
            free_blocks.erase(blocks_at_old_size);
        }
    }

    auto it = std::find_if(segments.begin(),
                           segments.end(),
                           [block2](const std::unique_ptr<Block>& ptr)
                           {
                               return ptr.get() == block2;
                           });

    if (it != segments.end())
    {
        segments.erase(it);
    }
}

void GPUPool::free(void* ptr)
{
    auto itr = blocks.find(ptr);

    if (itr == blocks.end())
    {
        throw std::runtime_error("");
    }

    Block* block = blocks[ptr];

    blocks.erase(itr);

    freeBlock(block);
}

void* GPUPool::allocate(size_t size)
{
    Block* res = find_free_block(size);

    Segment* seg_ptr{};

    void* ptr{};

    if (!res)
    {

        size_t seg_size = ::calculate_segment_size(size);

        Segment* seg_ptr = create_segment(seg_size);

        res = allocate_from_segment(seg_ptr, size);
    }

    ptr = static_cast<char*>(res->p_segment->ptr) + res->begin_offset;

    blocks[ptr] = res;

    return ptr;
}

void GPUPool::freeSegment(Segment*)
{
}

void GPUAllocator::deleteFN(void* ptr)
{
    return pool->free(ptr);
}

void* GPUAllocator::raw_allocate(std::size_t size)
{
    if (!pool)
    {
        throw std::runtime_error("GPU allocator pool is not initialized");
    }
    return pool->allocate(size);
}

DataPtr GPUAllocator::allocate(std::size_t size)
{
    return DataPtr(raw_allocate(size), &deleteFN, size, Device::CUDA);
}

void GPUAllocator::free(void* ptr) const
{
    GPUAllocator::deleteFN(ptr);
}

Allocator* getAllocator(Device d)
{
    switch (d)
    {
    case Device::CPU:
    {

        return cpu_allocator.load();
    }

    case Device::CUDA:
    {

        return gpu_allocator.load();
    }
    default:
        throw std::invalid_argument("Unsupported allocator device");
    }
}