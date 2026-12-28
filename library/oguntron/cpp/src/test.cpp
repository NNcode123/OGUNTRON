#ifdef OGUML_ALLOCATOR_STRESS_ONLY
#define NOMINMAX
#include <Windows.h>
#include <library/oguntron/cpp/include/Storage/Allocator.hpp>
#else
#include <library/oguntron/cpp/Tensor/ops/include/Tensor.hpp>
#include <library/oguntron/cpp/include/TensorBuilder.hpp>
#endif
#include <iostream>
#include <vector>
#include <complex.h>
#include <chrono>
#include <numeric>   // std::iota
#include <algorithm> // std::shuffle
#include <random>
#include <memory>
#include <cstring>
#include <string>
#include <cstdlib>
#include <cstdint>
#include <array>
#include <limits>
#include <type_traits>

#ifndef OGUML_ALLOCATOR_STRESS_ONLY
using Slice = AxisInfo;
using Index = AxisInfo;
struct Range : AxisInfo
{
    std::vector<int64_t> storage;
    explicit Range(const std::vector<int64_t>& indices) : AxisInfo(nullptr, 0), storage(indices)
    {
        fancy = storage.data();
        size = storage.size();
    }
    Range(std::initializer_list<int64_t> indices) : AxisInfo(nullptr, 0), storage(indices)
    {
        fancy = storage.data();
        size = storage.size();
    }
};
inline NormalizedAxisSlice normalize_slice(const Slice& slice, size_t axis_size)
{
    return normalize_axis_slice(slice.start, slice.stop, slice.step, axis_size);
}
#endif

#ifdef OGUML_ALLOCATOR_STRESS_ONLY
template <typename F>
void run_allocator_test(const std::string& name, F&& test, int& passed, int& failed)
{
    try
    {
        test();
        ++passed;
        std::cout << "[PASS] " << name << std::endl;
    }
    catch (const std::exception& error)
    {
        ++failed;
        std::cout << "[FAIL] " << name << ": " << error.what() << std::endl;
    }
}

void require_allocator_test(bool condition, const char* message)
{
    if (!condition)
        throw std::runtime_error(message);
}

std::unique_ptr<DataPtr> allocate_owned(Allocator& allocator, size_t size)
{
    return std::unique_ptr<DataPtr>(new DataPtr(allocator.allocate(size)));
}

constexpr size_t allocator_test_alignment = 128;
constexpr const char* typed_128_case_names[] = {
    "bool",         "char",     "signed char",   "unsigned char",  "wchar_t",
    "char16_t",     "char32_t", "short",         "unsigned short", "int",
    "unsigned int", "long",     "unsigned long", "long long",      "unsigned long long",
    "float",        "double",   "long double",   "int_fast32_t",   "uint_fast64_t"};
constexpr size_t typed_128_case_count =
    sizeof(typed_128_case_names) / sizeof(typed_128_case_names[0]);

size_t aligned_test_size(size_t size)
{
    return (size + allocator_test_alignment - 1) & ~(allocator_test_alignment - 1);
}

void require_no_live_overlap(const std::vector<std::unique_ptr<DataPtr>>& live,
                             DataPtr& candidate,
                             size_t candidate_size,
                             size_t operation)
{
    const auto candidate_begin = reinterpret_cast<std::uintptr_t>(candidate.buffer);
    const auto candidate_end = candidate_begin + aligned_test_size(candidate_size);
    require_allocator_test(candidate_begin % allocator_test_alignment == 0,
                           "allocation address is not aligned");

    for (const auto& allocation : live)
    {
        if (!allocation)
            continue;

        const auto begin = reinterpret_cast<std::uintptr_t>(allocation->buffer);
        const auto end = begin + aligned_test_size(allocation->bytes_size);
        if (candidate_end > begin && end > candidate_begin)
        {
            candidate.dtor = nullptr;
            throw std::runtime_error(
                "simultaneously live allocation ranges overlap at operation " +
                std::to_string(operation) + " (candidate " +
                std::to_string(static_cast<unsigned long long>(candidate_begin)) + ", " +
                std::to_string(candidate_size) + " bytes; existing " +
                std::to_string(static_cast<unsigned long long>(begin)) + ", " +
                std::to_string(allocation->bytes_size) + " bytes)");
        }
    }
}

void write_and_check_allocator_payload(DataPtr& allocation,
                                       size_t size,
                                       unsigned char marker,
                                       bool gpu)
{
    if (gpu)
    {
        CUDA_CHECK(cudaMemset(allocation.buffer, marker, size));
        unsigned char first = 0;
        unsigned char last = 0;
        CUDA_CHECK(cudaMemcpy(&first, allocation.buffer, 1, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&last,
                              static_cast<const char*>(allocation.buffer) + size - 1,
                              1,
                              cudaMemcpyDeviceToHost));
        require_allocator_test(first == marker && last == marker,
                               "GPU allocation payload verification failed");
        return;
    }

    std::memset(allocation.buffer, marker, size);
    const auto* bytes = static_cast<const unsigned char*>(allocation.buffer);
    require_allocator_test(bytes[0] == marker && bytes[size - 1] == marker,
                           "CPU allocation payload verification failed");
}

void run_allocator_churn(Allocator& allocator, bool gpu)
{
    constexpr size_t max_live = 24;
    constexpr size_t operation_count = 600;
    const std::vector<size_t> sizes = {1,    127,  128,  129,   255,   256,   257,   511,
                                       512,  513,  1023, 1024,  1025,  4095,  4096,  4097,
                                       8191, 8192, 8193, 16383, 16384, 16385, 32768, 65536};

    std::mt19937 random(0xC0FFEE);
    std::vector<std::unique_ptr<DataPtr>> live(max_live);
    std::vector<size_t> live_sizes(max_live, 0);
    std::vector<unsigned char> markers(max_live, 0);
    size_t live_count = 0;

    for (size_t operation = 0; operation < operation_count; ++operation)
    {
        const bool should_allocate =
            live_count == 0 || (live_count < max_live && (random() % 100) < 62);

        if (should_allocate)
        {
            size_t slot = static_cast<size_t>(random()) % max_live;
            while (live[slot])
                slot = (slot + 1) % max_live;

            const size_t size = sizes[static_cast<size_t>(random()) % sizes.size()];
            auto allocation = allocate_owned(allocator, size);
            require_allocator_test(allocation->buffer != nullptr, "churn allocation returned null");
            require_no_live_overlap(live, *allocation, size, operation);

            const auto marker = static_cast<unsigned char>((operation % 251) + 1);
            write_and_check_allocator_payload(*allocation, size, marker, gpu);
            live_sizes[slot] = size;
            markers[slot] = marker;
            live[slot] = std::move(allocation);
            ++live_count;
        }
        else
        {
            size_t slot = static_cast<size_t>(random()) % max_live;
            while (!live[slot])
                slot = (slot + 1) % max_live;
            live[slot].reset();
            --live_count;
        }

        if (live_count > 0 && operation % 11 == 0)
        {
            size_t slot = static_cast<size_t>(random()) % max_live;
            while (!live[slot])
                slot = (slot + 1) % max_live;
            write_and_check_allocator_payload(*live[slot], live_sizes[slot], markers[slot], gpu);
        }
    }

    live.clear();
    if (gpu)
        CUDA_CHECK(cudaDeviceSynchronize());
}

template <typename T> T typed_fill_value(size_t iteration)
{
    if constexpr (std::is_same_v<T, bool>)
        return (iteration % 2) != 0;
    else if constexpr (std::is_floating_point_v<T>)
        return static_cast<T>(iteration + 1) / static_cast<T>(4);
    else
        return static_cast<T>(37 + iteration);
}

template <typename T> void run_typed_128_allocator_case(Allocator& allocator, bool gpu)
{
    static_assert(allocator_test_alignment % sizeof(T) == 0);
    static_assert(alignof(T) <= allocator_test_alignment);
    constexpr size_t element_count = allocator_test_alignment / sizeof(T);
    constexpr size_t iterations = 20;

    void* first_address = nullptr;
    for (size_t iteration = 0; iteration < iterations; ++iteration)
    {
        auto allocation = allocate_owned(allocator, allocator_test_alignment);
        require_allocator_test(allocation->buffer != nullptr,
                               "typed 128-byte allocation returned null");
        require_allocator_test(allocation->bytes_size == allocator_test_alignment,
                               "typed allocation has an unexpected byte size");
        require_allocator_test(
            reinterpret_cast<std::uintptr_t>(allocation->buffer) % allocator_test_alignment == 0,
            "typed allocation is not 128-byte aligned");
        if (iteration == 0)
            first_address = allocation->buffer;
        else
            require_allocator_test(allocation->buffer == first_address,
                                   "freed exact-size typed block was not reused");

        auto* typed_pointer = static_cast<T*>(allocation->buffer);
        const T value = typed_fill_value<T>(iteration);
        if (gpu)
        {
            std::array<T, element_count> expected;
            expected.fill(value);
            CUDA_CHECK(cudaMemcpy(
                typed_pointer, expected.data(), allocator_test_alignment, cudaMemcpyHostToDevice));
            std::array<T, element_count> actual{};
            CUDA_CHECK(cudaMemcpy(
                actual.data(), typed_pointer, allocator_test_alignment, cudaMemcpyDeviceToHost));
            require_allocator_test(actual == expected,
                                   "GPU typed constant fill verification failed");
        }
        else
        {
            std::fill_n(typed_pointer, element_count, value);
            for (size_t element = 0; element < element_count; ++element)
                require_allocator_test(typed_pointer[element] == value,
                                       "CPU typed constant fill verification failed");
        }
    }

    if (gpu)
        CUDA_CHECK(cudaDeviceSynchronize());
}

void run_typed_128_allocator_case_by_index(Allocator& allocator, bool gpu, size_t index)
{
    switch (index)
    {
    case 0:
        run_typed_128_allocator_case<bool>(allocator, gpu);
        break;
    case 1:
        run_typed_128_allocator_case<char>(allocator, gpu);
        break;
    case 2:
        run_typed_128_allocator_case<signed char>(allocator, gpu);
        break;
    case 3:
        run_typed_128_allocator_case<unsigned char>(allocator, gpu);
        break;
    case 4:
        run_typed_128_allocator_case<wchar_t>(allocator, gpu);
        break;
    case 5:
        run_typed_128_allocator_case<char16_t>(allocator, gpu);
        break;
    case 6:
        run_typed_128_allocator_case<char32_t>(allocator, gpu);
        break;
    case 7:
        run_typed_128_allocator_case<short>(allocator, gpu);
        break;
    case 8:
        run_typed_128_allocator_case<unsigned short>(allocator, gpu);
        break;
    case 9:
        run_typed_128_allocator_case<int>(allocator, gpu);
        break;
    case 10:
        run_typed_128_allocator_case<unsigned int>(allocator, gpu);
        break;
    case 11:
        run_typed_128_allocator_case<long>(allocator, gpu);
        break;
    case 12:
        run_typed_128_allocator_case<unsigned long>(allocator, gpu);
        break;
    case 13:
        run_typed_128_allocator_case<long long>(allocator, gpu);
        break;
    case 14:
        run_typed_128_allocator_case<unsigned long long>(allocator, gpu);
        break;
    case 15:
        run_typed_128_allocator_case<float>(allocator, gpu);
        break;
    case 16:
        run_typed_128_allocator_case<double>(allocator, gpu);
        break;
    case 17:
        run_typed_128_allocator_case<long double>(allocator, gpu);
        break;
    case 18:
        run_typed_128_allocator_case<std::int_fast32_t>(allocator, gpu);
        break;
    case 19:
        run_typed_128_allocator_case<std::uint_fast64_t>(allocator, gpu);
        break;
    default:
        throw std::invalid_argument("unknown typed allocator test case");
    }
}

int run_gpu_fragmentation_child()
{
    GPUAllocator::pool = std::make_unique<GPUPool>();
    GPUAllocator allocator;
    constexpr size_t sizes[] = {128, 256, 512, 1024, 4096, 16384, 65536};
    std::vector<void*> released_addresses(std::size(sizes), nullptr);
    std::vector<std::unique_ptr<DataPtr>> live;
    live.reserve(std::size(sizes));

    for (const size_t size : sizes)
    {
        auto allocation = allocate_owned(allocator, size);
        require_allocator_test(allocation->buffer != nullptr, "allocation returned null");
        require_allocator_test(std::none_of(live.begin(),
                                            live.end(),
                                            [&allocation](const auto& other)
                                            {
                                                return other->buffer == allocation->buffer;
                                            }),
                               "simultaneously live allocations overlap");

        CUDA_CHECK(cudaMemset(allocation->buffer, 0x5A, size));
        unsigned char first = 0;
        CUDA_CHECK(cudaMemcpy(&first, allocation->buffer, sizeof(first), cudaMemcpyDeviceToHost));
        require_allocator_test(first == 0x5A, "allocated GPU memory was not readable");
        live.push_back(std::move(allocation));
    }

    for (size_t i = 1; i < live.size(); i += 2)
    {
        released_addresses[i] = live[i]->buffer;
        live[i].reset();
    }

    for (size_t i = 1; i < live.size(); i += 2)
    {
        auto allocation = allocate_owned(allocator, sizes[i]);
        require_allocator_test(allocation->buffer == released_addresses[i],
                               "allocation did not reuse a same-size block after scope exit");
        live[i] = std::move(allocation);
    }

    live.clear();
    CUDA_CHECK(cudaDeviceSynchronize());
    return 0;
}

int run_gpu_split_child()
{
    GPUAllocator::pool = std::make_unique<GPUPool>();
    GPUAllocator allocator;
    constexpr size_t block_size = 8192;
    constexpr size_t half_size = block_size / 2;
    void* original = nullptr;
    {
        auto allocation = allocate_owned(allocator, block_size);
        require_allocator_test(allocation->buffer != nullptr, "initial allocation returned null");
        original = allocation->buffer;
    }

    auto first = allocate_owned(allocator, half_size);
    auto second = allocate_owned(allocator, half_size);
    require_allocator_test(first->buffer == original,
                           "first smaller allocation did not reuse the released block");
    require_allocator_test(second->buffer != first->buffer, "split allocations overlap");
    require_allocator_test(static_cast<char*>(second->buffer) ==
                               static_cast<char*>(first->buffer) + half_size,
                           "second allocation was not carved from the remaining adjacent space");
    CUDA_CHECK(cudaDeviceSynchronize());
    return 0;
}

int run_gpu_coalesce_child()
{
    GPUAllocator::pool = std::make_unique<GPUPool>();
    GPUAllocator allocator;
    constexpr size_t block_size = 8192;
    constexpr size_t half_size = block_size / 2;
    void* original = nullptr;
    {
        auto allocation = allocate_owned(allocator, block_size);
        require_allocator_test(allocation->buffer != nullptr, "initial allocation returned null");
        original = allocation->buffer;
    }

    {
        auto first = allocate_owned(allocator, half_size);
        auto second = allocate_owned(allocator, half_size);
        require_allocator_test(first->buffer == original,
                               "first smaller allocation did not reuse the released block");
        require_allocator_test(
            static_cast<char*>(second->buffer) == static_cast<char*>(first->buffer) + half_size,
            "smaller allocations did not occupy adjacent parts of the released block");
    }

    auto coalesced = allocate_owned(allocator, block_size);
    require_allocator_test(coalesced->buffer == original,
                           "coalesced allocation did not reuse the original block");
    CUDA_CHECK(cudaDeviceSynchronize());
    return 0;
}

int run_gpu_churn_child()
{
    GPUAllocator::pool = std::make_unique<GPUPool>();
    GPUAllocator allocator;
    run_allocator_churn(allocator, true);
    return 0;
}

int run_gpu_typed_pointer_child()
{
    GPUAllocator::pool = std::make_unique<GPUPool>();
    GPUAllocator allocator;
    constexpr size_t element_count = 256;
    constexpr size_t seed_size = element_count * (sizeof(int) + sizeof(float));
    void* seed_address = nullptr;
    {
        DataPtr seed = allocator.allocate(seed_size);
        seed_address = seed.buffer;
    }

    {
        DataPtr int_storage = allocator.allocate(element_count * sizeof(int));
        DataPtr float_storage = allocator.allocate(element_count * sizeof(float));
        require_allocator_test(int_storage.buffer == seed_address,
                               "integer allocation did not reuse the released seed block");
        require_allocator_test(float_storage.buffer != int_storage.buffer,
                               "live integer and float allocations alias");

        auto* device_ints = static_cast<int*>(int_storage.buffer);
        auto* device_floats = static_cast<float*>(float_storage.buffer);
        std::vector<int> expected_ints(element_count);
        std::vector<float> expected_floats(element_count);
        for (size_t i = 0; i < element_count; ++i)
        {
            expected_ints[i] = static_cast<int>(i * 5) - 23;
            expected_floats[i] = static_cast<float>(i) * 0.5f + 1.25f;
        }

        CUDA_CHECK(cudaMemcpy(device_ints,
                              expected_ints.data(),
                              element_count * sizeof(int),
                              cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(device_floats,
                              expected_floats.data(),
                              element_count * sizeof(float),
                              cudaMemcpyHostToDevice));

        std::vector<int> actual_ints(element_count);
        std::vector<float> actual_floats(element_count);
        CUDA_CHECK(cudaMemcpy(
            actual_ints.data(), device_ints, element_count * sizeof(int), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(actual_floats.data(),
                              device_floats,
                              element_count * sizeof(float),
                              cudaMemcpyDeviceToHost));
        require_allocator_test(actual_ints == expected_ints, "GPU integer pointer data mismatch");
        require_allocator_test(actual_floats == expected_floats, "GPU float pointer data mismatch");
        CUDA_CHECK(cudaDeviceSynchronize());
    }

    DataPtr coalesced = allocator.allocate(seed_size);
    require_allocator_test(coalesced.buffer == seed_address,
                           "integer and float blocks did not safely coalesce");
    return 0;
}

void run_gpu_pool_subprocess(const wchar_t* mode)
{
    std::vector<wchar_t> executable_path(32768);
    const DWORD path_length = GetModuleFileNameW(
        nullptr, executable_path.data(), static_cast<DWORD>(executable_path.size()));
    if (path_length == 0 || path_length >= executable_path.size())
        throw std::runtime_error("could not resolve allocator test executable path");

    std::wstring command =
        L"\"" + std::wstring(executable_path.data(), path_length) + L"\" " + mode;
    STARTUPINFOW startup{};
    startup.cb = sizeof(startup);
    PROCESS_INFORMATION process{};
    if (!CreateProcessW(nullptr,
                        command.data(),
                        nullptr,
                        nullptr,
                        FALSE,
                        CREATE_NO_WINDOW,
                        nullptr,
                        nullptr,
                        &startup,
                        &process))
        throw std::runtime_error("could not start GPU pool test (Windows error " +
                                 std::to_string(GetLastError()) + ")");

    const DWORD wait_result = WaitForSingleObject(process.hProcess, 30000);
    if (wait_result == WAIT_TIMEOUT)
    {
        TerminateProcess(process.hProcess, 1);
        WaitForSingleObject(process.hProcess, INFINITE);
    }

    DWORD exit_code = 0;
    const BOOL got_exit_code = GetExitCodeProcess(process.hProcess, &exit_code);
    CloseHandle(process.hThread);
    CloseHandle(process.hProcess);
    if (wait_result == WAIT_TIMEOUT)
        throw std::runtime_error("GPU pool test timed out after 30 seconds");
    if (wait_result != WAIT_OBJECT_0 || !got_exit_code)
        throw std::runtime_error("could not collect GPU pool test result");
    if (exit_code != 0)
    {
        throw std::runtime_error("GPU pool child exited with code " + std::to_string(exit_code));
    }
}

int run_allocator_stress_tests()
{
    int passed = 0;
    int failed = 0;
    CPUAllocator::pool = std::make_unique<CPUPool>();
    CPUAllocator cpu_allocator_instance;

    run_allocator_test(
        "CPU pool allocates distinct writable mixed-size buffers",
        [&]()
        {
            const std::vector<size_t> sizes = {64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384};
            std::vector<std::unique_ptr<DataPtr>> live;
            for (const size_t size : sizes)
            {
                auto allocation = allocate_owned(cpu_allocator_instance, size);
                void* ptr = allocation->buffer;
                require_allocator_test(ptr != nullptr, "allocation returned null");
                require_allocator_test(std::none_of(live.begin(),
                                                    live.end(),
                                                    [ptr](const auto& item)
                                                    {
                                                        return item->buffer == ptr;
                                                    }),
                                       "simultaneous allocations aliased");
                std::memset(ptr, 0xA5, size);
                const auto* bytes = static_cast<const unsigned char*>(ptr);
                require_allocator_test(bytes[size - 1] == 0xA5,
                                       "allocated memory was not writable");
                live.push_back(std::move(allocation));
            }
        },
        passed,
        failed);

    run_allocator_test(
        "CPU pool reuses scoped allocations",
        [&]()
        {
            CPUAllocator::pool = std::make_unique<CPUPool>();
            constexpr size_t size = 4096;
            void* released_address = nullptr;
            {
                auto allocation = allocate_owned(cpu_allocator_instance, size);
                require_allocator_test(allocation->buffer != nullptr, "allocation returned null");
                released_address = allocation->buffer;
            }
            auto reused = allocate_owned(cpu_allocator_instance, size);
            require_allocator_test(reused->buffer == released_address,
                                   "scoped allocation was not reused");
        },
        passed,
        failed);

    run_allocator_test(
        "CPU pool reuses exact-size blocks after fragmented frees",
        [&]()
        {
            CPUAllocator::pool = std::make_unique<CPUPool>();
            const std::vector<size_t> sizes = {96, 192, 384, 768, 1536, 3072, 6144, 12288};
            std::vector<void*> initial(sizes.size());
            {
                std::vector<std::unique_ptr<DataPtr>> live(sizes.size());
                for (size_t i = 0; i < sizes.size(); ++i)
                {
                    live[i] = allocate_owned(cpu_allocator_instance, sizes[i]);
                    initial[i] = live[i]->buffer;
                    require_allocator_test(initial[i] != nullptr, "pool allocation returned null");
                }
                for (size_t i = 1; i < sizes.size(); i += 2)
                    live[i].reset();
                for (size_t i = 0; i < sizes.size(); i += 2)
                    live[i].reset();
            }

            std::vector<std::unique_ptr<DataPtr>> reused(sizes.size());
            for (size_t i = sizes.size(); i-- > 0;)
            {
                reused[i] = allocate_owned(cpu_allocator_instance, sizes[i]);
                require_allocator_test(reused[i]->buffer == initial[i],
                                       "same-size freed block was not reused after fragmentation");
            }
        },
        passed,
        failed);

    run_allocator_test(
        "CPU pool randomized alignment and fragmentation churn",
        [&]()
        {
            CPUAllocator::pool = std::make_unique<CPUPool>();
            run_allocator_churn(cpu_allocator_instance, false);
        },
        passed,
        failed);

    run_allocator_test(
        "CPU allocator typed integer and float pointers",
        [&]()
        {
            CPUAllocator::pool = std::make_unique<CPUPool>();
            constexpr size_t element_count = 257;
            DataPtr int_storage = cpu_allocator_instance.allocate(element_count * sizeof(int));
            DataPtr float_storage = cpu_allocator_instance.allocate(element_count * sizeof(float));
            require_allocator_test(int_storage.buffer != float_storage.buffer,
                                   "live integer and float allocations alias");

            auto* ints = static_cast<int*>(int_storage.buffer);
            auto* floats = static_cast<float*>(float_storage.buffer);
            for (size_t i = 0; i < element_count; ++i)
            {
                ints[i] = static_cast<int>(i * 5) - 23;
                floats[i] = static_cast<float>(i) * 0.5f + 1.25f;
            }
            for (size_t i = 0; i < element_count; ++i)
            {
                require_allocator_test(ints[i] == static_cast<int>(i * 5) - 23,
                                       "CPU integer pointer data mismatch");
                require_allocator_test(floats[i] == static_cast<float>(i) * 0.5f + 1.25f,
                                       "CPU float pointer data mismatch");
            }
        },
        passed,
        failed);

    for (size_t type_index = 0; type_index < typed_128_case_count; ++type_index)
    {
        run_allocator_test(
            std::string("CPU 128-byte typed fill: ") + typed_128_case_names[type_index],
            [&, type_index]()
            {
                CPUAllocator::pool = std::make_unique<CPUPool>();
                run_typed_128_allocator_case_by_index(cpu_allocator_instance, false, type_index);
            },
            passed,
            failed);
    }

    int device_count = 0;
    const cudaError_t device_status = cudaGetDeviceCount(&device_count);
    if (device_status == cudaSuccess && device_count > 0)
    {
        run_allocator_test(
            "GPU pool fragmented release and reuse",
            [&]()
            {
                run_gpu_pool_subprocess(L"--gpu-fragment-child");
            },
            passed,
            failed);
        run_allocator_test(
            "GPU pool split and coalesce reuse",
            [&]()
            {
                run_gpu_pool_subprocess(L"--gpu-split-child");
            },
            passed,
            failed);
        run_allocator_test(
            "GPU pool coalesces adjacent freed blocks",
            [&]()
            {
                run_gpu_pool_subprocess(L"--gpu-coalesce-child");
            },
            passed,
            failed);
        run_allocator_test(
            "GPU pool randomized alignment and fragmentation churn",
            [&]()
            {
                run_gpu_pool_subprocess(L"--gpu-churn-child");
            },
            passed,
            failed);
        run_allocator_test(
            "GPU allocator typed integer and float pointers",
            [&]()
            {
                run_gpu_pool_subprocess(L"--gpu-typed-child");
            },
            passed,
            failed);
        for (size_t type_index = 0; type_index < typed_128_case_count; ++type_index)
        {
            run_allocator_test(
                std::string("GPU 128-byte typed fill: ") + typed_128_case_names[type_index],
                [type_index]()
                {
                    const std::wstring mode = L"--gpu-typed-case " + std::to_wstring(type_index);
                    run_gpu_pool_subprocess(mode.c_str());
                },
                passed,
                failed);
        }
    }
    else
    {
        std::cout << "[SKIP] GPU pool tests: no CUDA device available\n";
        (void)cudaGetLastError();
    }

    std::cout << "Allocator stress results: " << passed << " passed, " << failed << " failed"
              << std::endl;
    return failed == 0 ? 0 : 1;
}
#endif

// This helper benchmarks a callable repeatedly so the C++ test harness can report the cost of
// a small tensor workload in a consistent and readable way.
template <typename F> void time_block(const std::string& name, F&& fn)
{
    auto t0 = std::chrono::high_resolution_clock::now();
    for (size_t j = 0; j < 100; ++j)
        fn();
    auto t1 = std::chrono::high_resolution_clock::now();
    std::cout << name << ": " << std::chrono::duration<double>(t1 - t0).count() / 100 << " sec\n";
}

// This entry point exercises the tensor implementation with a small set of example operations
// and prints the results so developers can probe the library behavior directly from C++.
#ifdef OGUML_ALLOCATOR_STRESS_ONLY
int main(int argc, char** argv)
{
    if (argc == 2 && std::string(argv[1]) == "--gpu-fragment-child")
    {
        int result = 0;
        try
        {
            result = run_gpu_fragmentation_child();
        }
        catch (const std::exception& error)
        {
            std::cerr << "GPU fragmentation child failed: " << error.what() << std::endl;
            result = 2;
        }
        GPUAllocator::pool.release();
        return result;
    }
    if (argc == 2 && std::string(argv[1]) == "--gpu-split-child")
    {
        int result = 0;
        try
        {
            result = run_gpu_split_child();
        }
        catch (const std::exception& error)
        {
            std::cerr << "GPU split child failed: " << error.what() << std::endl;
            result = 2;
        }
        GPUAllocator::pool.release();
        return result;
    }
    if (argc == 2 && std::string(argv[1]) == "--gpu-coalesce-child")
    {
        int result = 0;
        try
        {
            result = run_gpu_coalesce_child();
        }
        catch (const std::exception& error)
        {
            std::cerr << "GPU coalesce child failed: " << error.what() << std::endl;
            result = 2;
        }
        GPUAllocator::pool.release();
        return result;
    }
    if (argc == 2 && std::string(argv[1]) == "--gpu-churn-child")
    {
        int result = 0;
        try
        {
            result = run_gpu_churn_child();
        }
        catch (const std::exception& error)
        {
            std::cerr << "GPU churn child failed: " << error.what() << std::endl;
            result = 2;
        }
        GPUAllocator::pool.release();
        return result;
    }
    if (argc == 2 && std::string(argv[1]) == "--gpu-typed-child")
    {
        int result = 0;
        try
        {
            result = run_gpu_typed_pointer_child();
        }
        catch (const std::exception& error)
        {
            std::cerr << "GPU typed-pointer child failed: " << error.what() << std::endl;
            result = 2;
        }
        GPUAllocator::pool.release();
        return result;
    }
    if (argc == 3 && std::string(argv[1]) == "--gpu-typed-case")
    {
        int result = 0;
        try
        {
            const size_t type_index = std::stoull(argv[2]);
            GPUAllocator::pool = std::make_unique<GPUPool>();
            GPUAllocator allocator;
            run_typed_128_allocator_case_by_index(allocator, true, type_index);
        }
        catch (const std::exception& error)
        {
            std::cerr << "GPU typed 128-byte child failed: " << error.what() << std::endl;
            result = 2;
        }
        GPUAllocator::pool.release();
        return result;
    }
    return run_allocator_stress_tests();
}
#else
int main()
{
    int slice_passed = 0;
    int slice_failed = 0;
    const auto run_slice_test = [&](const char* name, const auto& test)
    {
        try
        {
            test();
            ++slice_passed;
            std::cout << "[PASS] slice: " << name << '\n';
        }
        catch (const std::exception& error)
        {
            ++slice_failed;
            std::cout << "[FAIL] slice: " << name << ": " << error.what() << '\n';
        }
    };
    const auto require_slice = [](bool condition, const char* message)
    {
        if (!condition)
            throw std::runtime_error(message);
    };

    run_slice_test(
        "TensorBuilder computes broadcast metadata",
        [&]
        {
            Tensor left = empty({2, 1}, Device::CPU, DType::Int32);
            Tensor right = empty({1, 3}, Device::CPU, DType::Float64);
            Tensor output = empty({}, Device::CPU, DType::Float64);
            TensorBuilder builder;
            builder.add_input(left);
            builder.add_input(right);
            builder.add_output(output);
            builder.build();

            require_slice(builder.shape() == std::vector<size_t>({2, 3}),
                          "TensorBuilder output shape is incorrect");
            require_slice(builder.numel() == 6 && builder.ndim() == 2 &&
                              builder.output_count() == 1,
                          "TensorBuilder output size metadata is incorrect");
            require_slice(builder.common_dtype() == DType::Float64 &&
                              builder.common_device() == Device::CPU,
                          "TensorBuilder dtype or device promotion is incorrect");
            require_slice(builder.operand(0).strides == std::vector<int64_t>({4, 0}) &&
                              builder.operand(1).strides == std::vector<int64_t>({0, 8}),
                          "TensorBuilder broadcast strides are incorrect");
            require_slice(!builder.is_contiguous() && !builder.is_trivial_1d(),
                          "TensorBuilder fast-path metadata is incorrect");
        });

    const std::vector<int32_t> slice_data = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11};
    Tensor slice_base(slice_data, {3, 4}, DType::Int32);
    const auto value_at = [](const Tensor& value, std::initializer_list<int64_t> coordinates)
    {
        if (coordinates.size() != value.ndim())
            throw std::runtime_error("test coordinate rank mismatch");
        int64_t offset = 0;
        size_t axis = 0;
        for (const int64_t coordinate : coordinates)
            offset += coordinate * value.strides()[axis++];
        return value.data_ptr<int32_t>()[offset];
    };
    run_slice_test(
        "positive step and exclusive stop",
        [&]
        {
            auto result = slice(slice_base, Slice(0, 3), Slice(0, 4, 2));
            require_slice(result.shape() == std::vector<size_t>({3, 2}), "unexpected shape");
            require_slice(value_at(result, {0, 0}) == 0 && value_at(result, {0, 1}) == 2 &&
                              value_at(result, {2, 1}) == 10,
                          "positive step selected wrong elements");
        });
    run_slice_test(
        "SlicePlan records output metadata",
        [&]
        {
            const std::array<AxisInfo, 2> indices{Slice(1, 3), Slice(0, 4, 2)};
            const SlicePlan plan = analyze_slices(slice_base.shape(),
                                                  slice_base.strides(),
                                                  static_cast<int64_t>(slice_base.get_offset()),
                                                  indices)
                                       .first;
            require_slice(plan.dim == std::vector<size_t>({2, 2}), "SlicePlan shape is incorrect");
            require_slice(plan.strides == std::vector<int64_t>({4, 2}),
                          "SlicePlan strides are incorrect");
            require_slice(plan.start_index == 4, "SlicePlan starting offset is incorrect");
            require_slice(plan.size == 4, "SlicePlan element count is incorrect");
        });
    run_slice_test("negative indices",
                   [&]
                   {
                       auto result = slice(slice_base, Slice(-2, -1), Slice(-3, -1));
                       require_slice(result.shape() == std::vector<size_t>({1, 2}),
                                     "unexpected negative-index shape");
                       require_slice(value_at(result, {0, 0}) == 5 && value_at(result, {0, 1}) == 6,
                                     "negative indices selected wrong elements");
                   });
    run_slice_test("reverse slice",
                   [&]
                   {
                       auto result = slice(slice_base, Slice(-1, -4, -1), Slice(-1, -5, -1));
                       require_slice(result.shape() == std::vector<size_t>({3, 4}),
                                     "unexpected reverse shape");
                       require_slice(value_at(result, {0, 0}) == 11 &&
                                         value_at(result, {2, 3}) == 0,
                                     "reverse selected wrong elements");
                   });
    run_slice_test("reverse stride two",
                   [&]
                   {
                       auto result = slice(slice_base, Slice(2, -1, -1), Slice(3, -1, -2));
                       require_slice(result.shape() == std::vector<size_t>({3, 2}),
                                     "unexpected reverse-stride shape");
                       require_slice(value_at(result, {0, 0}) == 11 &&
                                         value_at(result, {0, 1}) == 9 &&
                                         value_at(result, {2, 1}) == 1,
                                     "reverse stride selected wrong elements");
                   });
    run_slice_test(
        "slice view and nested reverse",
        [&]
        {
            auto view = slice_view(slice_base, Slice(0, 3), Slice(0, 4, 2));
            require_slice(value_at(view, {2, 1}) == 10, "view selected wrong element");
            auto nested = slice_view(view, Slice(-1, -4, -1), Slice(-1, -3, -1));
            require_slice(nested.shape() == std::vector<size_t>({3, 2}), "unexpected nested shape");
            require_slice(value_at(nested, {0, 0}) == 10 && value_at(nested, {2, 1}) == 0,
                          "nested view offset/stride is wrong");
            auto copied = slice(nested, Slice(0, 3), Slice(0, 2));
            require_slice(value_at(copied, {0, 0}) == 10 && value_at(copied, {2, 1}) == 0,
                          "copy of nested view is wrong");
        });
    run_slice_test("integer-indexed view removes an axis",
                   [&]
                   {
                       auto row = slice_view(slice_base, Index{1});
                       require_slice(row.shape() == std::vector<size_t>({4}) &&
                                         value_at(row, {0}) == 4 && value_at(row, {3}) == 7,
                                     "integer-indexed view shape or offset is wrong");
                   });
    run_slice_test(
        "view keeps storage alive after source scope",
        [&]
        {
            Tensor escaped = []
            {
                Tensor temporary(std::vector<int32_t>{20, 21, 22, 23}, {2, 2}, DType::Int32);
                return slice_view(temporary, Slice(1, 2), Slice(0, 2));
            }();
            require_slice(value_at(escaped, {0, 0}) == 22 && value_at(escaped, {0, 1}) == 23,
                          "view lost its backing storage after source destruction");
        });
    run_slice_test("empty slice",
                   [&]
                   {
                       auto result = slice(slice_base, Slice(1, 1), Slice(0, 4));
                       require_slice(result.get_size() == 0 && result.shape()[0] == 0,
                                     "empty slice has incorrect shape");
                   });
    run_slice_test("zero step rejected",
                   [&]
                   {
                       bool threw = false;
                       try
                       {
                           (void)slice(slice_base, Slice(0, 2, 0), Slice(0, 4));
                       }
                       catch (const std::invalid_argument&)
                       {
                           threw = true;
                       }
                       require_slice(threw, "zero step was accepted");
                   });
    run_slice_test("oversized slice stop clips to axis length",
                   [&]
                   {
                       auto result = slice(slice_base, Slice(0, 9), Slice(0, 99));
                       require_slice(result.shape() == std::vector<size_t>({3, 4}) &&
                                         value_at(result, {2, 3}) == 11,
                                     "oversized stop did not clip like a normal slice");
                   });
    run_slice_test("slice copy owns independent storage",
                   [&]
                   {
                       auto copied = slice(slice_base, Slice(0, 3), Slice(0, 4));
                       require_slice(copied.data_ptr<int32_t>() != slice_base.data_ptr<int32_t>(),
                                     "copy aliases the original buffer");
                       copied.data_ptr<int32_t>()[0] = 99;
                       require_slice(value_at(slice_base, {0, 0}) == 0 &&
                                         value_at(copied, {0, 0}) == 99,
                                     "mutating a copy changed the source or missed the copy");
                   });
    run_slice_test("empty axis normalizes safely",
                   [&]
                   {
                       const auto result = normalize_slice(Slice(0, 0), 0);
                       require_slice(result.start == 0 && result.length == 0,
                                     "empty axis produced a nonempty slice");
                   });
    run_slice_test("empty tensor axis slices to an empty tensor",
                   [&]
                   {
                       Tensor empty_base(std::vector<int32_t>{}, {0, 4}, DType::Int32);
                       auto result = slice(empty_base, Slice(0, 0), Slice(0, 4));
                       require_slice(result.shape() == std::vector<size_t>({0, 4}) &&
                                         result.get_size() == 0,
                                     "empty tensor axis produced the wrong result shape");
                   });
    run_slice_test("one-past-end empty boundary",
                   [&]
                   {
                       const auto result = normalize_slice(Slice(4, 4), 4);
                       require_slice(result.start == 4 && result.length == 0,
                                     "axis-end boundary was rejected or nonempty");
                   });
    run_slice_test("large positive step selects first item only",
                   [&]
                   {
                       const auto result =
                           normalize_slice(Slice(0, 4, std::numeric_limits<int64_t>::max()), 4);
                       require_slice(result.length == 1, "large positive step length is incorrect");
                   });
    run_slice_test("minimum negative step avoids overflow",
                   [&]
                   {
                       const auto result =
                           normalize_slice(Slice(3, -1, std::numeric_limits<int64_t>::min()), 4);
                       require_slice(result.start == 3 &&
                                         result.step == std::numeric_limits<int64_t>::min() &&
                                         result.length == 1,
                                     "minimum negative step was mishandled");
                   });
    run_slice_test("reverse stop below sentinel clips safely",
                   [&]
                   {
                       const auto result = normalize_slice(Slice(3, -6, -1), 4);
                       require_slice(result.start == 3 && result.length == 4,
                                     "reverse stop below the axis did not clip to the sentinel");
                   });
    run_slice_test("extreme negative start clips safely",
                   [&]
                   {
                       const auto result =
                           normalize_slice(Slice(std::numeric_limits<int64_t>::min(), 1), 4);
                       require_slice(result.start == 0 && result.length == 1,
                                     "extreme negative start did not clip safely");
                   });
    run_slice_test("scalar result from full integer indexing",
                   [&]
                   {
                       auto scalar = slice(slice_base, Index{1}, Index{2});
                       require_slice(scalar.shape().empty() && scalar.get_size() == 1 &&
                                         scalar.data_ptr<int32_t>()[0] == 6,
                                     "scalar indexing produced the wrong result");
                   });
    run_slice_test("too many axis descriptors rejected",
                   [&]
                   {
                       bool threw = false;
                       try
                       {
                           (void)slice(slice_base, Slice(0, 1), Slice(0, 1), Slice(0, 1));
                       }
                       catch (const std::invalid_argument&)
                       {
                           threw = true;
                       }
                       require_slice(threw, "descriptor beyond tensor rank was ignored");
                   });
    run_slice_test("negative integer index selects final row",
                   [&]
                   {
                       auto result = slice(slice_base, Index{-1}, Slice(0, 4));
                       require_slice(result.shape() == std::vector<size_t>({4}) &&
                                         value_at(result, {0}) == 8 && value_at(result, {3}) == 11,
                                     "negative integer index selected the wrong row");
                   });
    run_slice_test("out of range integer index rejected",
                   [&]
                   {
                       bool threw = false;
                       try
                       {
                           (void)slice(slice_base, Index{3});
                       }
                       catch (const std::out_of_range&)
                       {
                           threw = true;
                       }
                       require_slice(threw, "integer index outside the axis was accepted");
                   });
    run_slice_test("empty range descriptor returns an empty result",
                   [&]
                   {
                       auto result = slice(slice_base, Range(std::vector<int64_t>{}), Slice(0, 4));
                       require_slice(result.shape() == std::vector<size_t>({0, 4}) &&
                                         result.get_size() == 0,
                                     "empty range descriptor did not produce an empty result");
                   });
    run_slice_test("range index bounds checked",
                   [&]
                   {
                       bool threw = false;
                       try
                       {
                           (void)slice(slice_base, Range({0, 3}), Slice(0, 4));
                       }
                       catch (const std::out_of_range&)
                       {
                           threw = true;
                       }
                       require_slice(threw, "out-of-range range coordinate was accepted");
                   });
    run_slice_test("nonmonotonic range indices traverse correctly",
                   [&]
                   {
                       auto result = slice(slice_base, Range({2, 0}), Range({3, 1}));
                       require_slice(
                           result.shape() == std::vector<size_t>({2, 2}) &&
                               value_at(result, {0, 0}) == 11 && value_at(result, {0, 1}) == 9 &&
                               value_at(result, {1, 0}) == 3 && value_at(result, {1, 1}) == 1,
                           "range index traversal is incorrect");
                   });
    run_slice_test("negative range indices normalize to axis coordinates",
                   [&]
                   {
                       auto result = slice(slice_base, Range({-1, -3}), Range({-1, -3}));
                       require_slice(value_at(result, {0, 0}) == 11 &&
                                         value_at(result, {1, 1}) == 1,
                                     "negative range indices selected the wrong elements");
                   });
    std::cout << "Slice tests: " << slice_passed << " passed, " << slice_failed << " failed\n";
    if (slice_failed != 0)
        return 1;
    return 0;

#if 0 // Retained legacy manual/benchmark script; run focused slice tests above.
    /*
    std::cout << 2 << std::endl;

    std::vector<int> dataN = {
        1, 2,
        3, 4,
        5, 6,
        7, 8};

    // Shape: 2 x 2 x 2
    std::vector<size_t> dims = {2, 2, 2};

    tensor<int> t = tensor<int>(dataN, dims);

    std::cout << std::endl;
    std::cout << slice(t, Slice(1, -3, -1), Slice(1, -3, -1), Slice(1, -3, -1));

    std::vector<int> datas(100);
    for (int i = 0; i < 100; ++i)
    {
        datas[i] = i;
    }

    // Shape: 2 x 3 x 5  → 2*3*5 = 30
    std::vector<size_t> dim = {5, 5, 2, 2};

    tensor<int> tens(datas, dim);

    std::cout << "Tensor shape: {5, 5, 2, 2}\n";
    std::cout << tens << std::endl;
    std::cout << std::endl;
    std::cout << std::endl;
    std::cout << slice_view(tens, Slice(-1, -4, -1), Slice(-1, -5, -2)) << std::endl;
    std::cout << "\n\n";
    tensor<int> slice_tens = slice(tens, Slice(-1, -4, -1), Slice(-1, -5, -2));
    std::cout << std::endl;
    std::cout << slice_tens << std::endl;

    /*
    std::vector<int> data_x(40);
    for (int i = 0; i < 40; ++i)
    {
        data_x[i] = i;
    }

    // Shape: 5 x 4 x 2  → 5*4*2 = 40

    std::vector<size_t> dimensions = {5, 4, 2};

    tensor<int> tensS(data_x, dimensions);

    std::cout << "Base tensor tensS (shape {5,4,2}):\n";
    std::cout << tensS << "\n\n";

    // ----------- First slice: VIEW (all negative) -----------
    auto v = slice_view(
        tensS,
        Slice(-1, -6, -1), // axis 0 → [4,3,2,1,0]
        Slice(-1, -5, -2), // axis 1 → [3,1]
        Slice(-1, -3, -1)  // axis 2 → [1,0]
    );

    std::cout << "Slice view v:\n";
    std::cout << v << "\n\n";

    // ----------- Second slice: COPY (still negative) -----------
    auto c = slice(
        v,
        Slice(-1, -4, -1), // reverse first 3 along axis 0
        Slice(-1, -3, -1), // reverse axis 1
        Slice(-1, -2, -1)  // take only first element of axis 2
    );

    std::cout << "Slice of slice_view (deep copy):\n";
    std::cout << c << "\n\n";

    // ----------- Safety check -----------
    std::cout << "Original tensor again (must be unchanged):\n";
    std::cout << tensS << "\n\n";
    // Optional sanity checks if operator() / at() exists
    // std::cout << "t(0,0,0) = " << t.at({0,0,0}) << "\n"; // 0
    // std::cout << "t(1,2,4) = " << t.at({1,2,4}) << "\n"; // 29


    std::vector<int> data_x(40);
    for (int i = 0; i < 40; ++i)
        data_x[i] = i;

    // 3D tensor: 5 x 4 x 2  → 40 elements
    std::vector<size_t> dimensions = {5, 4, 2};
    tensor<int> tensS(data_x, dimensions);

    std::cout << "Base tensor (5,4,2):\n";
    std::cout << tensS << "\n\n";

    // ---------------- Iteration 1: VIEW (neg, pos, neg) ----------------
    auto v1 = slice(
        tensS,
        Slice(-1, -6, -1), // axis 0: reverse
        Slice(0, 4, 2),    // axis 1: even columns
        Slice(-1, -3, -1)  // axis 2: reverse
    );

    std::cout << "v1 = slice_view:\n";
    std::cout << v1 << "\n\n";

    // ---------------- Iteration 2: COPY (pos, neg, pos) ----------------
    auto c2 = slice(
        v1,
        Slice(0, 3, 1),  // axis 0
        Slice(2, 0, -1), // axis 1
        Slice(0, 1, 1)   // axis 2
    );

    std::cout << "c2 = slice (from view):\n";
    std::cout << c2 << "\n\n";

    // ---------------- Iteration 3: VIEW (neg, neg, neg) ----------------
    auto v3 = slice_view(
        c2,
        Slice(-1, -4, -1),
        Slice(-1, -3, -1),
        Slice(-1, -2, -1));

    std::cout << "v3 = slice_view (from copy):\n";
    std::cout << v3 << "\n\n";

    // ---------------- Iteration 4: COPY (mixed) ----------------
    auto c4 = slice(
        v3,
        Slice(0, 2),
        Slice(1, -1, -1),
        Slice(0, 1));

    std::cout << "c4 = slice (from view):\n";
    std::cout << c4 << "\n\n";

    // ---------------- Safety checks ----------------
    std::cout << "Original tensor again (must be unchanged):\n";
    std::cout << tensS << "\n\n";

    std::cout << "Sanity values:\n";
    std::cout << "tensS(0,0,0) = " << tensS(0, 0, 0) << "\n";
    std::cout << "v1(0,0,0)    = " << v1(0, 0, 0) << "\n";
    std::cout << "c2(0,0,0)    = " << c2(0, 0, 0) << "\n";
    std::cout << "v3(0,0,0)    = " << v3(0, 0, 0) << "\n";

    std::vector<int> raw_data_200(200);
    for (int i = 0; i < 200; ++i)
        raw_data_200[i] = i;

    // ---------------- Dimensions ----------------
    // 5 × 8 × 5 = 200
    std::vector<size_t> dims_3d = {5, 8, 5};

    tensor<int> base_tensor(raw_data_200, dims_3d);

    std::cout << "Base tensor (5,8,5):\n";
    std::cout << base_tensor << "\n\n";

    // ============================================================
    // Iteration 1 — VIEW (neg, pos, neg)
    // ============================================================
    auto view_A = slice_view(
        base_tensor,
        Slice(-1, -6, -1), // axis 0: reverse [4,3,2,1,0]
        Slice(1, 8, 2),    // axis 1: [1,3,5,7]
        Slice(-1, -6, -1)  // axis 2: reverse
    );

    std::cout << "view_A:\n";
    std::cout << view_A << "\n\n";

    // ============================================================
    // Iteration 2 — COPY (pos, neg, pos)
    // ============================================================
    auto copy_B = slice(
        view_A,
        Slice(0, 3),     // axis 0: first 3
        Slice(3, 0, -1), // axis 1: reverse subset
        Slice(0, 3)      // axis 2: shrink
    );

    std::cout << "copy_B:\n";
    std::cout << copy_B << "\n\n";

    // ============================================================
    // Iteration 3 — VIEW (all negative)
    // ============================================================
    auto view_C = slice_view(
        copy_B,
        Slice(-1, -4, -1),
        Slice(-1, -5, -2),
        Slice(-1, -4, -1));

    std::cout << "view_C:\n";
    std::cout << view_C << "\n\n";

    // ============================================================
    // Iteration 4 — COPY (mixed, axis collapse)
    // ============================================================
    auto copy_D = slice(
        view_C,
        Slice(0, 2),      // axis 0
        Slice(1, -1, -1), // axis 1 (may shrink to 1)
        Slice(0, 1)       // axis 2 collapse
    );

    std::cout << "copy_D:\n";
    std::cout << copy_D << "\n\n";

    // ============================================================
    // Iteration 5 — VIEW (final permutation)
    // ============================================================
    auto view_E = slice_view(
        copy_D,
        Slice(-1, -3, -1),
        Slice(0, 2),
        Slice(-1, -2, -1));

    std::cout << "view_E:\n";
    std::cout << view_E << "\n\n";

    // ============================================================
    // Safety / sanity checks
    // ============================================================
    std::cout << "Original tensor (must be unchanged):\n";
    std::cout << base_tensor << "\n\n";

    std::cout << "Sanity values:\n";
    std::cout << "base_tensor(0,0,0) = " << base_tensor(0, 0, 0) << "\n";
    std::cout << "view_A(0,0,0)      = " << view_A(0, 0, 0) << "\n";
    std::cout << "copy_B(0,0,0)      = " << copy_B(0, 0, 0) << "\n";
    std::cout << "view_C(0,0,0)      = " << view_C(0, 0, 0) << "\n";
    std::cout << "copy_D(0,0,0)      = " << copy_D(0, 0, 0) << "\n";
    std::cout << "view_E(0,0,0)      = " << view_E(0, 0, 0) << "\n";

    std::vector<int> dataA = {
        1, 2, 3,
        4, 5, 6};
    std::vector<size_t> dimA = {2, 3};
    tensor<int> A(dataA, dimA);

    std::vector<int> dataB = {
        10, 20,
        30, 40,
        50, 60};
    std::vector<size_t> dimB = {3, 2};
    tensor<int> B(dataB, dimB);

    auto C = tensor_prod(A, B);
    std::cout << C << std::endl;
    std::cout << reshape(C, {6, 6}) << std::endl;
    */
    /*
     std::vector<int> dataA = {
         1, 2,
         3, 4,
         5, 6};
     std::vector<size_t> dimA = {3, 2};
     tensor<int> A(dataA, dimA);

     // ---------- Base matrix B: 2 x 2 ----------
     std::vector<int> dataB = {
         7, 8,
         9, 10};
     std::vector<size_t> dimB = {2, 2};
     tensor<int> B(dataB, dimB);

     std::cout << "Base A:\n"
               << A << "\n\n";
     std::cout << "Base B:\n"
               << B << "\n\n";

     // ---------- Views with negative indices ----------
     // reverse rows AND columns

     auto vA = slice_view(
         A,
         Slice(-1, -4, -1), // rows reversed
         Slice(-1, -3, -1)  // cols reversed
     );

     auto vB = slice_view(
         B,
         Slice(-1, -3, -1),
         Slice(-1, -3, -1));

     std::cout << "View vA (reversed A):\n"
               << vA << "\n\n";
     std::cout << "View vB (reversed B):\n"
               << vB << "\n\n";

     // ---------- Tensor product ----------
     auto C = tensor_prod(vA, vB);

     std::cout << "C = vA tensor_prod vB:\n";
     std::cout << C << "\n";
     */
    /*
    std::vector<int> dataA = {1, 2};
    std::vector<int> dataB = {3, 4};
    std::vector<int> dataC = {5, 6};

    std::vector<size_t> dims = {2, 1, 1};

    tensor<int> A(dataA, dims);
    tensor<int> B(dataB, dims);
    tensor<int> C(dataC, dims);

    std::cout << "A:\n"
              << A << "\n\n";
    std::cout << "B:\n"
              << B << "\n\n";
    std::cout << "C:\n"
              << C << "\n\n";

    // ---------------- Views with mixed slicing ----------------
    // A: reverse first axis

    auto vonA = copy(slice_view(
        A,
        Slice(-1, -3, -1), // axis 0 reversed
        Slice(0, 1),
        Slice(0, 1)));

    // B: normal slice (positive)
    auto vonB = slice_view(
        B,
        Slice(0, 2),
        Slice(0, 1),
        Slice(0, 1));

    // C: reverse first axis
    auto vonC = slice_view(
        C,
        Slice(-1, -3, -1),
        Slice(0, 1),
        Slice(0, 1));

    std::cout << "vA:\n"
              << vonA << "\n\n";
    std::cout << "vB:\n"
              << vonB << "\n\n";
    std::cout << "vC:\n"
              << vonC << "\n\n";

    // ---------------- Triple tensor product ----------------
    // ((vA ⊗ vB) ⊗ vC)
    auto T = tensor_prod(tensor_prod(vonA, vonB), vonC);

    std::cout << "T = vA ⊗ vB ⊗ vC:\n";
    std::cout << T << std::endl;
    // std::cout << T << "\n";
    std::cout << "===== LARGE SCALE TENSOR STRESS TEST =====\n\n";

    // ============================================================
    // 1. Massive Base Tensor (≈ 2 million elements)
    // ============================================================

    constexpr size_t D0 = 200;
    constexpr size_t D1 = 200;
    constexpr size_t D2 = 50;
    constexpr size_t TOTAL_SIZE = D0 * D1 * D2;

    std::vector<int> massive_data(TOTAL_SIZE);
    for (size_t i = 0; i < TOTAL_SIZE; ++i)
        massive_data[i] = static_cast<int>(i % 97);

    std::vector<size_t> massive_dims = {D0, D1, D2};

    tensor<int> massive_tensor(massive_data, massive_dims);

    std::cout << "Massive tensor created: "
              << D0 << " x " << D1 << " x " << D2
              << " (" << TOTAL_SIZE << " elements)\n\n";

    // ============================================================
    // 2. Massive SLICE (deep copy)
    // ============================================================

    time_block("Massive slice (copy)", [&]()
               {
        auto big_slice_copy = copy(slice_view(
            massive_tensor,
            Slice(-1, -101, -1),   // reverse first 100
            Slice(0, 200, 2),      // stride
            Slice(10, 40, 1)       // narrow
        ));
        volatile int sink = big_slice_copy(0,0,0);
        (void)sink; });

    // ============================================================
    // 3. Massive SLICE_VIEW (no copy)
    // ============================================================

    time_block("Massive slice_view", [&]()
               {
        auto big_slice_view = slice_view(
            massive_tensor,
            Slice(-1, -101, -1),
            Slice(0, 200, 2),
            Slice(10, 40, 1)
        );
        volatile int sink = big_slice_view(0,0,0);
        (void)sink; });

    // ============================================================
    // 4. Repeated View → Copy → View Chain (worst traversal)
    // ============================================================

    time_block("Repeated view/copy chaining", [&]()
               {

        auto v1 = slice_view(
            massive_tensor,
            Slice(-1, -151, -1),
            Slice(0, 200, 3),
            Slice(0, 50)
        );

        auto c2 = slice(
            v1,
            Slice(10, 80),
            Slice(-1, -40, -2),
            Slice(5, 30)
        );

        auto v3 = slice_view(
            c2,
            Slice(-1, -20, -1),
            Slice(0, 10),
            Slice(-1, -10, -1)
        );

        volatile int sink = v3(0,0,0);
        (void)sink; });

    // ============================================================
    // 5. Tensor Product Stress (SAFE SIZE)
    // ============================================================

    // Reduce dimensionality to avoid RAM explosion
    std::vector<int> smallA_data(2000);
    std::vector<int> smallB_data(1500);

    for (size_t i = 0; i < smallA_data.size(); ++i)
        smallA_data[i] = i % 11;
    for (size_t i = 0; i < smallB_data.size(); ++i)
        smallB_data[i] = i % 13;

    tensor<int> smallA(smallA_data, {200, 10});
    tensor<int> smallB(smallB_data, {150, 10});

    time_block("Tensor product (2000 x 1500)", [&]()
               {
        auto prod = tensor_prod(smallA, smallB);
        volatile int sink = prod(0,0,0,0);
        (void)sink; });

    // ============================================================
    // 6. Triple Tensor Product (Views)
    // ============================================================

    auto vA1 = slice_view(smallA, Slice(-1, -201, -1), Slice(0, 10));
    auto vB1 = slice_view(smallB, Slice(0, 150), Slice(-1, -11, -1));

    std::vector<int> smallC_data(500);
    for (size_t i = 0; i < smallC_data.size(); ++i)
        smallC_data[i] = i % 7;

    tensor<int> smallC(smallC_data, {50, 10});
    auto vC1 = slice_view(smallC, Slice(0, 50), Slice(0, 10));

    time_block("Triple tensor product (views)", [&]()
               {
        auto triple = tensor_prod(tensor_prod(vA1, vB1), vC1);
        volatile int sink = triple(0,0,0,0,0,0);
        (void)sink; });

    std::cout << "\n===== STRESS TEST COMPLETE =====\n";

    constexpr size_t X = 256;
    constexpr size_t Y = 256;
    constexpr size_t Z = 64;
    constexpr size_t TOTAL = X * Y * Z;

    std::vector<int> raw(TOTAL);
    for (size_t i = 0; i < TOTAL; ++i)
        raw[i] = int(i % 97);

    tensor<int> big(raw, {X, Y, Z});

    std::cout << "Tensor: "
              << X << " x " << Y << " x " << Z
              << " (" << TOTAL << " elements)\n";

    // Warm‑up
    {
        auto tmp = copy(slice_view(
                          big,
                          Slice(0, X, 1),
                          Slice(0, Y, 2),
                          Slice(1, Z, 3)));
        volatile int sink = tmp(0, 0, 0);
        (void)sink;
    }

    // Timed
    time_block("C++ strided slice + copy", [&]()
               {
    auto out = copy(slice_view(
        big,
        Slice(0, X, 2),   // contiguous
        Slice(0, Y, 4),   // stride 2
        Slice(1, Z, 3)    // stride 3  ❗ not contiguous
    ));

    volatile int sink = out(0,0,0);
    (void)sink; });

    time_block("C++ strided slice_view ONLY", [&]()
               {
    auto view = slice_view(
        big,
        Slice(0, X, 2),   // contiguous
        Slice(0, Y, 4),   // stride 2
        Slice(1, Z, 3)    // stride 3 (non-contiguous)
    );

    volatile int sink = view(0, 0, 0);
    (void)sink; });
    */

    /*
     std::vector<int> data(200);
     for (int i = 0; i < 200; ++i)
         data[i] = i;

     tensor<int> T(data, {5, 4, 5, 2});

     std::cout << "Original tensor T (5,4,5,2):\n";
     std::cout << T << "\n\n";

     auto V = slice_view(
         T,
         Index(3),   // axis 0 → keep
         Index(2),   // axis 1 → REMOVE
         Index(4),   // axis 2 → keep
         Slice(0, 2) // axis 3 → REMOVE
     );

     std::cout << "View V (after 2 Index reductions):\n";
     std::cout << V << "\n\n";
     */
    /*
    std::vector<size_t> shape = {5, 5, 4, 2};

    std::vector<int> data(200);
    for (int i = 0; i < 200; ++i)
        data[i] = i;

    tensor<int> t(std::move(data), shape);

    std::cout << "Original tensor shape: ";
    for (auto d : t.shape())
        std::cout << d << " ";
    std::cout << "\n\n";
    */

    // ---- 2. Construct a *pathological* slicing pattern ----
    //
    // Axis 0: Range (non-affine, irregular)
    // Axis 1: Slice (non-unit stride)
    // Axis 2: Index (dimension reduction)
    // Axis 3: Range (non-affine, irregular)
    //
    // IMPORTANT: all Range indices are positive

    /*

    Range r0({0, 4, 2}); // irregular gather on axis 0
    Slice s1(1, 5, 2);   // slice [1:5:2] on axis 1
    Index i2(2);         // fix axis 2
    Range r3({1, 0});    // trivial but still Range on axis 3

    // ---- 3. Apply slice (forces general / radix path) ----
    auto out = slice(t, r0, s1, i2, r3);

    // ---- 4. Print result ----
    std::cout << "Sliced tensor shape: ";
    for (auto d : out.shape())
        std::cout << d << " ";
    std::cout << "\n\n";

    std::cout << "Sliced tensor contents:\n";
    std::cout << out << "\n";
    */
    /*
    constexpr size_t D0 = 128;
    constexpr size_t D1 = 192;
    constexpr size_t D2 = 64;
    constexpr size_t D3 = 32;

    constexpr size_t TOTAL = D0 * D1 * D2 * D3;

    // ---- Raw data ----
    std::vector<int> raw_big(TOTAL);
    for (size_t i = 0; i < TOTAL; ++i)
        raw_big[i] = int(i % 251);

    tensor<int> giant(raw_big, {D0, D1, D2, D3});

    std::cout << "Giant tensor shape: "
              << D0 << " x " << D1 << " x "
              << D2 << " x " << D3
              << " (" << TOTAL << " elements)\n";

    // ========================================================
    // Warm‑up (important for cache + branch predictor)
    // ========================================================
    {
        auto warm = copy(slice_view(
                             giant,
                             Slice(0, D0, 1),
                             Slice(0, D1, 2),
                             Slice(0, D2, 3),
                             Slice(0, D3, 4)));

        volatile int sink = warm(0, 0, 0, 0);
        (void)sink;
    }

    // ========================================================
    // Pathological axis definitions
    //  - Ranges are POSITIVE ONLY
    //  - Slices may be negative
    //  - Index may be negative
    // ========================================================
    /*
    Range rg0({0, 7, 3, 11, 2, 19}); // irregular gather
    Slice sl1(-1, -150, -2);         // reversed, strided
    Index ix2(-3);                   // negative index
    Range rg3({1, 4, 0, 7, 2});      // irregular gather

    // ========================================================
    // 1. Full pathological slice → view → slice chain
    // ========================================================

    time_block("4D pathological slice chain", [&]()
               {

        auto view0 = slice(
            giant,
            rg0,
            sl1,
            ix2,
            rg3
        );

        auto copy1 = slice(
            view0,
            Slice(0, 10),
            Slice(-1, -20, -1),
            Range({0, 2, 1, 3}),
            Slice(0, 5)
        );


        volatile int sink = copy1(0, 0, 0, 0);
        (void)sink; });
    */

    // ========================================================
    // 2. Same pathological slice — COPY
    // ========================================================
    /*
       time_block("4D pathological slice (copy)", [&]()
                  {

           auto out = slice(
               giant,
               rg0,
               sl1,
               ix2,
               rg3
           );

           volatile int sink = out(0, 0, 0);
           (void)sink; });

       // ========================================================
       // 3. Same pathological slice — VIEW
       // ========================================================

       time_block("4D pathological slice (view)", [&]()
                  {

           auto out = slice(
               giant,
               rg0,
               sl1,
               ix2,
               rg3
           );

           volatile int sink = out(0, 0, 0);
           (void)sink; });

       std::cout << "\n===== 4D PATHOLOGICAL STRESS TEST COMPLETE =====\n";
       */

    // ============================================================
    // 1. Massive Base Tensor (≈ 2 million elements)
    // ============================================================
    // ============================================================
    // 1. Massive Base Tensor (≈ 2 million elements)
    // ============================================================
    /*
    constexpr size_t D0 = 200;
    constexpr size_t D1 = 200;
    constexpr size_t D2 = 50;
    constexpr size_t TOTAL_SIZE = D0 * D1 * D2;

    std::vector<int32_t> massive_data(TOTAL_SIZE);
    for (size_t i = 0; i < TOTAL_SIZE; ++i)
        massive_data[i] = static_cast<int32_t>(i % 97);

    std::vector<size_t> massive_dims = {D0, D1, D2};

    tensor<int32_t> massive_tensor(std::move(massive_data), massive_dims);

    std::cout << "Massive tensor created: "
              << D0 << " x " << D1 << " x " << D2
              << " (" << TOTAL_SIZE << " elements)\n\n";

    // ============================================================
    // 2. Massive SLICE (deep copy)
    // ============================================================

    time_block("Massive slice (copy)", [&]()
               {
        tensor<int32_t> big_slice_copy = copy(slice_view(
            massive_tensor,
            Slice(-1, -101, -1),   // reverse first 100
            Slice(0, 200, 2),      // stride
            Slice(10, 40, 1)       // narrow
        ));
        volatile int sink = big_slice_copy(0,0,0);
        (void)sink; });

    // ============================================================
    // 3. Massive SLICE_VIEW (no copy)
    // ============================================================

    time_block("Massive slice_view", [&]()
               {
        auto big_slice_view = slice_view(
            massive_tensor,
            Slice(-1, -101, -1),
            Slice(0, 200, 2),
            Slice(10, 40, 1)
        );
        volatile int sink = big_slice_view(0,0,0);
        (void)sink; });

    // ============================================================
    // 4. Repeated View → Copy → View Chain (worst traversal)
    // ============================================================

    time_block("Repeated view/copy chaining", [&]()
               {

        tensor<int32_t> v1 = slice_view(
            massive_tensor,
            Slice(-1, -151, -1),
            Slice(0, 200, 3),
            Slice(0, 50)
        );

        tensor<int32_t> c2 = copy(slice_view(
            v1,
            Slice(10, 80),
            Slice(-1, -40, -2),
            Slice(5, 30)
        ));

        tensor<int32_t> v3 = slice_view(
            c2,
            Slice(-1, -20, -1),
            Slice(0, 10),
            Slice(-1, -10, -1)
        );

        volatile int sink = v3(0,0,0);
        (void)sink; });

    std::vector<size_t> dims = {1000, 1000};
    std::vector<size_t> dims2 = {1, 1000};
    size_t total_size = 1000 * 1000;
    size_t total_size2 = 1 * 1000;

    // fill large data arrays
    std::vector<double> data_a(total_size);
    std::vector<double> data_b(total_size2);

    // initialize with some values
    std::iota(data_a.begin(), data_a.end(), 0.0);    // 0,1,2,...
    std::iota(data_b.begin(), data_b.end(), 1000.0); // 1000,1001,...

    // create tensors
    tensor<double> a(std::move(data_a), dims);
    tensor<double> b(std::move(data_b), dims);

    // add
    // tensor<double> C = a + b;
    // std::cout << C;
    constexpr size_t BA = 512;
    constexpr size_t BB = 256;
    constexpr size_t BC = 64;

    constexpr size_t TOTAL_A = BA * BB * BC;

    // ---- Tensor A (512 x 256 x 64)
    std::vector<int_fast32_t> dataA(TOTAL_A);
    for (size_t i = 0; i < TOTAL_A; ++i)
        dataA[i] = int_fast32_t(i % 113);

    tensor<int_fast32_t> A(std::move(dataA), {BA, BB, BC});

    // ---- Tensor B (1 x 256 x 1)  -> broadcastable
    std::vector<int_fast32_t> dataB(BB);
    for (size_t i = 0; i < BB; ++i)
        dataB[i] = int_fast32_t(i % 17);

    tensor<int_fast32_t> B(std::move(dataB), {1, BB, 1});

    std::cout << "Broadcast test shapes:\n";
    std::cout << "A: 512 x 256 x 64\n";
    std::cout << "B: 1 x 256 x 1\n\n";

    /*
    // ---- Warm‑up
    {
        auto tmp = A + B;
        volatile int sink = tmp(0, 0, 0);
        (void)sink;
    }


    // ---- Timed

    time_block("Broadcast add (512x256x64) + (1x256x1)", [&]()
               {
    auto C = A-B;// - A/B*(A+B);
    volatile int sink = C(0,0,0);
    (void)sink; });

    std::vector<double> data_big_A(40 * 10 * 4);
    for (size_t i = 0; i < data_big_A.size(); ++i)
        data_big_A[i] = i;

    tensor<double> bigA(std::move(data_big_A), {10, 40, 4});

    // ---- Base tensor for B
    std::vector<double> data_big_B(40 * 20);
    for (size_t i = 0; i < data_big_B.size(); ++i)
        data_big_B[i] = i;

    tensor<double> bigB(std::move(data_big_B), {40, 10, 2});

    // ============================================================
    // Create slice_views
    // ============================================================

    // A slice → (2,5,4,2)
    auto A_V = slice_view(
        bigA,
        Slice(0, 1),   // 1
        Slice(20, 25), // 5
        Slice(0, 2)    // 2
    );

    // B slice → (2,5)
    auto B_V = slice_view(
        bigB,
        Slice(10, 15), // 5
        Slice(2, 3),   // 1
        Slice(0, 2)    // 2
    );

    std::cout << "Shapes:\n";
    std::cout << "A: (2,5,4,2)\n";
    std::cout << "B: (2,5)\n\n";

    // ============================================================
    // Broadcast add
    // ============================================================

    auto C_V = A_V - B_V;
    auto D_V = (A_V * B_V);
    // auto E_V = C_V - D_V;

    std::cout << "Result tensor:\n";
    std::cout << A_V << "\n\n";
    std::cout << B_V << "\n\n";
    std::cout << "C_V" << C_V << "\n\n";
    std::cout << "D_V" << D_V << "\n\n";
    // std::cout << "E_V" << E_V << "\n\n";
    */

    constexpr size_t D0 = 200;
    constexpr size_t D1 = 200;
    constexpr size_t D2 = 50;
    constexpr size_t TOTAL_SIZE = D0 * D1 * D2;

    auto massive_data = std::shared_ptr<int32_t[]>(new int32_t[TOTAL_SIZE]);
    for (size_t i = 0; i < TOTAL_SIZE; ++i)
        massive_data[i] = static_cast<int32_t>(i % 97);

    std::vector<size_t> massive_dims = {D0, D1, D2};

    tensor<int32_t> massive_tensor(massive_data, TOTAL_SIZE, massive_dims);

    std::cout << "Massive tensor created: "
              << D0 << " x " << D1 << " x " << D2
              << " (" << TOTAL_SIZE << " elements)\n\n";

    // ============================================================
    // 2. Massive SLICE (deep copy)
    // ============================================================

    time_block("Massive slice (copy)", [&]()
               {
    tensor<int32_t> big_slice_copy = copy(slice_view(
        massive_tensor,
        Slice(-1, -101, -1),
        Slice(0, 200, 2),
        Slice(10, 40, 1)
    ));

    //volatile int32_t sink = big_slice_copy(0,0,0);
   ; });

    // ============================================================
    // 3. Massive SLICE_VIEW (no copy)
    // ============================================================

    time_block("Massive slice_view", [&]()
               {
                   auto big_slice_view = slice_view(
                       massive_tensor,
                       Slice(-1, -101, -1),
                       Slice(0, 200, 2),
                       Slice(10, 40, 1));

                   // volatile int sink = big_slice_view(0,0,0);
               });

    // ============================================================
    // 4. Repeated View → Copy → View Chain
    // ============================================================

    time_block("Repeated view/copy chaining", [&]()
               {
                   tensor<int32_t> v1 = slice_view(
                       massive_tensor,
                       Slice(-1, -151, -1),
                       Slice(0, 200, 3),
                       Slice(0, 50));

                   tensor<int32_t> c2 = copy(slice_view(
                       v1,
                       Slice(10, 80),
                       Slice(-1, -40, -2),
                       Slice(5, 30)));

                   tensor<int32_t> v3 = slice_view(
                       c2,
                       Slice(-1, -20, -1),
                       Slice(0, 10),
                       Slice(-1, -10, -1));

                   // volatile int sink = v3(0,0,0);
               });

    std::vector<size_t> dims = {1000, 1000};
    std::vector<size_t> dims2 = {1, 1000};

    size_t total_size = 1000 * 1000;
    size_t total_size2 = 1 * 1000;

    auto data_a = std::shared_ptr<double[]>(new double[total_size]);
    auto data_b = std::shared_ptr<double[]>(new double[total_size2]);

    for (size_t i = 0; i < total_size; ++i)
        data_a[i] = static_cast<double>(i);

    for (size_t i = 0; i < total_size2; ++i)
        data_b[i] = static_cast<double>(1000 + i);

    tensor<double> a(data_a, total_size, dims);
    tensor<double> b(data_b, total_size2, dims2);

    // ============================================================
    // Broadcast Test
    // ============================================================
    /*
        constexpr size_t BA = 512;
        constexpr size_t BB = 256;
        constexpr size_t BC = 64;

        constexpr size_t TOTAL_A = BA * BB * BC;

        auto dataA = std::shared_ptr<int_fast32_t[]>(new int_fast32_t[TOTAL_A]);

        for (size_t i = 0; i < TOTAL_A; ++i)
            dataA[i] = int_fast32_t(i % 113);

        tensor<int_fast32_t> A(dataA, TOTAL_A, {BA, BB, BC});

        auto dataB = std::shared_ptr<int_fast32_t[]>(new int_fast32_t[BB]);

        for (size_t i = 0; i < BB; ++i)
            dataB[i] = int_fast32_t(i % 17);

        tensor<int_fast32_t> B(dataB, BB, {1, BB, 1});

        std::cout << "Broadcast test shapes:\n";
        std::cout << "A: 512 x 256 x 64\n";
        std::cout << "B: 1 x 256 x 1\n\n";

        time_block("Broadcast add (512x256x64) + (1x256x1)", [&]()
                   {
        auto C = A - B;

        volatile int_fast32_t sink = C(0,0,0);
        (void)sink; });
        */

    // ============================================================
    // Slice view broadcasting test
    // ============================================================

    constexpr size_t SIZE_A = 40 * 10 * 4;
    auto data_big_A = std::shared_ptr<double[]>(new double[SIZE_A]);

    for (size_t i = 0; i < SIZE_A; ++i)
        data_big_A[i] = i;

    tensor<double> bigA(data_big_A, SIZE_A, {10, 40, 4});

    // tensor<float> uq = bigA.template astype<float>();
    // std::cout << uq << std::endl;

    constexpr size_t SIZE_B = 40 * 20;
    auto data_big_B = std::shared_ptr<double[]>(new double[SIZE_B]);

    for (size_t i = 0; i < SIZE_B; ++i)
        data_big_B[i] = i;

    tensor<double> bigB(data_big_B, SIZE_B, {40, 10, 2});

    // ============================================================
    // Create slice_views
    // ============================================================

    auto A_V = slice_view(
        bigA,
        Slice(0, 1),
        Slice(20, 25),
        Slice(0, 2));

    auto B_V = slice_view(
        bigB,
        Slice(10, 15),
        Slice(2, 3),
        Slice(0, 2));

    std::cout << "Shapes:\n";
    std::cout << "A: (1,5,2)\n";
    std::cout << "B: (5,1,2)\n\n";

    // ============================================================
    // Broadcast operations
    // ============================================================

    auto C_V = A_V - B_V;
    auto D_V = (A_V * B_V);
    tensor<int64_t> res_f = astype<int64_t>(A_V);

    std::cout << "Result tensor:\n";

    std::cout << A_V << "\n\n";
    std::cout << res_f << std::endl;
    std::cout << "Arg_max along axis 0 " << max(A_V, {1}) << std::endl;
    std::cout << B_V << "\n\n";

    std::cout << "C_V" << C_V << "\n\n";
    std::cout << "D_V" << D_V << "\n\n";
    // dimensions
    size_t M = 4; // corresponds to former D0 (A free)
    size_t K = 3; // corresponds to former D1 (contract)
    size_t N = 5; // corresponds to former D2 (contract)
    size_t P = 6; // corresponds to former D3 (B free)

    // sizes
    size_t size_left = M * K * N;
    size_t size_right = N * K * P;

    // allocate left tensor (A)
    auto left_data = std::shared_ptr<int32_t[]>(new int32_t[size_left]);
    for (size_t idx = 0; idx < size_left; ++idx)
        left_data[idx] = idx % 97;

    std::vector<size_t> left_shape = {M, K, N};
    tensor<int32_t> left_tensor(left_data, size_left, left_shape);

    // allocate right tensor (B)
    auto right_data = std::shared_ptr<int32_t[]>(new int32_t[size_right]);
    for (size_t idx = 0; idx < size_right; ++idx)
        right_data[idx] = (idx * 3) % 89;

    std::vector<size_t> right_shape = {N, K, P};
    tensor<int32_t> right_tensor(right_data, size_right, right_shape);

    // contraction axes
    std::vector<int> contract_left = {1, 2};  // K, N
    std::vector<int> contract_right = {1, 0}; // K, N (reordered)

    // run contraction
    auto result = einsum(left_tensor, right_tensor, contract_left, contract_right);
    std::cout << result;

    size_t rows_A = 2; // i
    size_t shared = 3; // j
    size_t cols_B = 2; // k

    // sizes
    size_t size_A = rows_A * shared;
    size_t size_B = shared * cols_B;

    // allocate A
    auto data_A = std::shared_ptr<int32_t[]>(new int32_t[size_A]);
    for (size_t i = 0; i < size_A; ++i)
        data_A[i] = i + 1; // 1,2,3,...

    std::vector<size_t> shape_A = {rows_A, shared};
    tensor<int32_t> Ax(data_A, size_A, shape_A);

    // allocate B
    auto data_B = std::shared_ptr<int32_t[]>(new int32_t[size_B]);
    for (size_t i = 0; i < size_B; ++i)
        data_B[i] = (i + 1); // 1,2,3,...

    std::vector<size_t> shape_B = {shared, cols_B};
    tensor<int32_t> Bx(data_B, size_B, shape_B);

    // contract j
    std::vector<int> axes_A = {1}; // j
    std::vector<int> axes_B = {0}; // j

    auto res = einsum(Ax, Bx, axes_A, axes_B);
    std::cout << res;

    std::cout << "\n=== CONCAT TEST 2 (axis = middle) ===\n";

    // A: (2, 3, 4)
    auto data_A2 = std::shared_ptr<int[]>(new int[2 * 3 * 4]);
    for (int i = 0; i < 24; ++i)
        data_A2[i] = i;

    tensor<int> A2(data_A2, 24, {2, 3, 4});

    // B: (2, 5, 4)
    auto data_B2 = std::shared_ptr<int[]>(new int[2 * 5 * 4]);
    for (int i = 0; i < 40; ++i)
        data_B2[i] = 100 + i;

    tensor<int> B2(data_B2, 40, {2, 5, 4});

    // concat along axis 1
    auto C2 = concat<int, int, int>(A2, B2, 1);

    std::cout << "Expected shape: (2, 8, 4)\n";
    std::cout << C2 << "\n";
    std::cout << A2 << "\n";
    std::cout << B2 << "\n";

    constexpr size_t NOVA = 512;
    constexpr size_t VEIL = 256;
    constexpr size_t PULSE = 64;

    constexpr size_t COSMIC_VOLUME = NOVA * VEIL * PULSE;

    auto nebulaCore =
        std::shared_ptr<int_fast32_t[]>(new int_fast32_t[COSMIC_VOLUME]);

    for (size_t idx = 0; idx < COSMIC_VOLUME; ++idx)
        nebulaCore[idx] = int_fast32_t(idx % 113);

    tensor<int_fast32_t> StellarField(
        nebulaCore,
        COSMIC_VOLUME,
        {NOVA, VEIL, PULSE});

    auto ionFlux =
        std::shared_ptr<int_fast32_t[]>(new int_fast32_t[VEIL]);

    for (size_t lane = 0; lane < VEIL; ++lane)
        ionFlux[lane] = int_fast32_t(lane % 17);

    tensor<int_fast32_t> QuantumDrift(
        ionFlux,
        VEIL,
        {1, VEIL, 1});

    std::cout << "Broadcast test shapes:\n";
    std::cout << "StellarField: 512 x 256 x 64\n";
    std::cout << "QuantumDrift: 1 x 256 x 1\n\n";

    time_block(
        "Broadcast subtract StellarField - QuantumDrift",
        [&]()
        {
            auto EventHorizon = StellarField - QuantumDrift;
        });
#endif
}
#endif
