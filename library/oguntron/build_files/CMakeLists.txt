cmake_minimum_required(VERSION 3.16)

option(USE_CUDA "Compile CUDA kernels and enable the CUDA language" ON)
set(OGUNTRON_CUDA_HOST_COMPILER "" CACHE FILEPATH
    "Host C++ compiler used by NVCC, such as the selected MSVC cl.exe")

project(OGUNTRON LANGUAGES CXX)

if(USE_CUDA)
    if(OGUNTRON_CUDA_HOST_COMPILER)
        set(CMAKE_CUDA_HOST_COMPILER "${OGUNTRON_CUDA_HOST_COMPILER}"
            CACHE FILEPATH "CUDA host compiler" FORCE)
        message(STATUS "Using NVCC host compiler: ${CMAKE_CUDA_HOST_COMPILER}")
    endif()
    enable_language(CUDA)
    set(CMAKE_CUDA_STANDARD 20)
    set(CMAKE_CUDA_STANDARD_REQUIRED ON)
    add_compile_options("$<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda>")
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(MSVC)
    set(CMAKE_CXX_FLAGS_RELEASE "/O2 /GL /arch:AVX2 /fp:fast /DNDEBUG /MP")
    set(CMAKE_EXE_LINKER_FLAGS_RELEASE "${CMAKE_EXE_LINKER_FLAGS_RELEASE} /LTCG")
    set(CMAKE_SHARED_LINKER_FLAGS_RELEASE "${CMAKE_SHARED_LINKER_FLAGS_RELEASE} /LTCG")
endif()

find_package(OpenMP)
# The allocator uses CUDA runtime APIs from C++, even when CUDA kernel compilation is disabled.
find_package(CUDAToolkit REQUIRED)

# ---------------- PYTHON ----------------
set(PYBIND11_FINDPYTHON ON)
find_package(Python REQUIRED COMPONENTS Interpreter Development)

execute_process(
    COMMAND ${Python_EXECUTABLE} -c "import site; print(site.getsitepackages()[0])"
    OUTPUT_VARIABLE PYTHON_SITE
    OUTPUT_STRIP_TRAILING_WHITESPACE
)

message(STATUS "Python site-packages: ${PYTHON_SITE}")

# ---------------- PYBIND11 ----------------
set(CMAKE_PREFIX_PATH
    "C:/Users/nitro/AppData/Local/Programs/Python/Python313/Lib/site-packages/pybind11/share/cmake/pybind11"
)
find_package(pybind11 REQUIRED)

set(OGUNTRON_DIR ${PROJECT_SOURCE_DIR}/..)
set(OGUNTRON_ROOT ${OGUNTRON_DIR}/../..)
set(BINDINGS_DIR ${OGUNTRON_DIR}/python/bindings)
set(CPP_DIR ${OGUNTRON_DIR}/cpp)

include_directories(${OGUNTRON_ROOT})
include_directories(${CPP_DIR}/include)

if(USE_CUDA)
    set_source_files_properties(${CPP_DIR}/Tensor/ops/src/binary_ops.cpp PROPERTIES LANGUAGE CUDA)
    set_source_files_properties(${CPP_DIR}/Tensor/ops/src/unary_ops.cpp PROPERTIES LANGUAGE CUDA)
endif()

function(oguntron_configure_cuda_target target)
    target_compile_definitions(${target} PRIVATE OGU_HAS_CUDA=1)
    set_target_properties(${target} PROPERTIES
        CUDA_STANDARD 20
        CUDA_STANDARD_REQUIRED ON
    )
    if(MSVC)
        target_compile_options(${target} PRIVATE
            "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/Zc:preprocessor>"
        )
    endif()
endfunction()

# ---------------- TEST ----------------
add_executable(test
    ${CPP_DIR}/src/test.cpp
    ${CPP_DIR}/src/Allocator.cpp
    ${CPP_DIR}/Tensor/ops/src/binary_ops.cpp
    ${CPP_DIR}/Tensor/ops/src/unary_ops.cpp
    ${CPP_DIR}/Tensor/ops/src/reduce_ops.cpp
    ${CPP_DIR}/Tensor/ops/src/factory_ops.cpp
    ${CPP_DIR}/Tensor/ops/src/grad_utils.cpp
    ${CPP_DIR}/Tensor/Autograd/grad_helper.cpp
)
if(USE_CUDA)
    target_sources(test PRIVATE
        ${CPP_DIR}/src/tensor_impl_cuda/factory_funcs.cu
        ${CPP_DIR}/src/tensor_impl_cuda/gpu_reduce_op.cu
        ${CPP_DIR}/src/tensor_impl_cuda/matmul.cu
    )
    oguntron_configure_cuda_target(test)
endif()
add_executable(allocator_stress ${CPP_DIR}/src/test.cpp ${CPP_DIR}/src/Allocator.cpp)
target_compile_definitions(allocator_stress PRIVATE OGUML_ALLOCATOR_STRESS_ONLY)
if(USE_CUDA)
    if(EXISTS "${CPP_DIR}/tests/cuda_binary_smoke.cpp")
        add_executable(cuda_binary_smoke
            ${CPP_DIR}/tests/cuda_binary_smoke.cpp
            ${CPP_DIR}/src/Allocator.cpp
            ${CPP_DIR}/Tensor/ops/src/binary_ops.cpp
            ${CPP_DIR}/Tensor/ops/src/unary_ops.cpp
            ${CPP_DIR}/Tensor/ops/src/reduce_ops.cpp
            ${CPP_DIR}/Tensor/ops/src/factory_ops.cpp
            ${CPP_DIR}/src/tensor_impl_cuda/factory_funcs.cu
            ${CPP_DIR}/src/tensor_impl_cuda/gpu_reduce_op.cu
            ${CPP_DIR}/src/tensor_impl_cuda/matmul.cu
            ${CPP_DIR}/Tensor/ops/src/grad_utils.cpp
            ${CPP_DIR}/Tensor/Autograd/grad_helper.cpp
        )
        oguntron_configure_cuda_target(cuda_binary_smoke)
        target_link_libraries(cuda_binary_smoke PRIVATE CUDA::cudart)
        if(OpenMP_CXX_FOUND)
            target_link_libraries(cuda_binary_smoke PRIVATE OpenMP::OpenMP_CXX)
        endif()
    endif()
    if(EXISTS "${CPP_DIR}/src/tensor_impl_cuda/kernel_benchmark.cu")
        add_executable(cuda_kernel_benchmark
            ${CPP_DIR}/src/tensor_impl_cuda/kernel_benchmark.cu
            ${CPP_DIR}/src/tensor_impl_cuda/matmul.cu
            ${CPP_DIR}/src/tensor_impl_cuda/gpu_reduce_op.cu
        )
        oguntron_configure_cuda_target(cuda_kernel_benchmark)
        target_include_directories(cuda_kernel_benchmark PRIVATE
            ${OGUNTRON_ROOT}
            ${CPP_DIR}/include
        )
        target_link_libraries(cuda_kernel_benchmark PRIVATE CUDA::cudart CUDA::cublas)
    endif()
endif()
if(MSVC)
    target_compile_options(test PRIVATE /wd4716)
    target_compile_options(allocator_stress PRIVATE /wd4716)
endif()
if(EXISTS "${BINDINGS_DIR}/tens_test.cpp")
    add_executable(test_2
        ${BINDINGS_DIR}/tens_test.cpp
        ${CPP_DIR}/Tensor/ops/src/binary_ops.cpp
        ${CPP_DIR}/Tensor/ops/src/unary_ops.cpp
        ${CPP_DIR}/Tensor/ops/src/reduce_ops.cpp
        ${CPP_DIR}/Tensor/ops/src/factory_ops.cpp
        ${CPP_DIR}/Tensor/ops/src/grad_utils.cpp
        ${CPP_DIR}/Tensor/Autograd/grad_helper.cpp
    )
    target_link_libraries(test_2 PRIVATE pybind11::module)
    target_link_libraries(test_2 PRIVATE CUDA::cudart)
    if(USE_CUDA)
        target_sources(test_2 PRIVATE
            ${CPP_DIR}/src/tensor_impl_cuda/factory_funcs.cu
            ${CPP_DIR}/src/tensor_impl_cuda/gpu_reduce_op.cu
            ${CPP_DIR}/src/tensor_impl_cuda/matmul.cu
        )
        oguntron_configure_cuda_target(test_2)
    endif()
endif()

if(OpenMP_CXX_FOUND)
    target_link_libraries(test PRIVATE OpenMP::OpenMP_CXX)
endif()
target_link_libraries(test PRIVATE CUDA::cudart)
target_link_libraries(allocator_stress PRIVATE CUDA::cudart)

# ---------------- PYTHON MODULE ----------------
set(OGUNTRON_SOURCES
    ${BINDINGS_DIR}/pybind_module.cpp
    ${BINDINGS_DIR}/tensor_init.cpp
    ${BINDINGS_DIR}/context_manager.cpp
    ${CPP_DIR}/src/Allocator.cpp
    ${CPP_DIR}/Tensor/ops/src/binary_ops.cpp
    ${CPP_DIR}/Tensor/ops/src/unary_ops.cpp
    ${CPP_DIR}/Tensor/ops/src/reduce_ops.cpp
    ${CPP_DIR}/Tensor/ops/src/factory_ops.cpp
    ${CPP_DIR}/Tensor/Autograd/grad_helper.cpp
    ${BINDINGS_DIR}/dtype_bindings.cpp
    ${CPP_DIR}/Tensor/ops/src/grad_utils.cpp
)
if(USE_CUDA)
    list(APPEND OGUNTRON_SOURCES
        ${CPP_DIR}/src/tensor_impl_cuda/factory_funcs.cu
        ${CPP_DIR}/src/tensor_impl_cuda/gpu_reduce_op.cu
        ${CPP_DIR}/src/tensor_impl_cuda/matmul.cu
        ${CPP_DIR}/src/tensor_impl_cuda/slice.cu
        ${CPP_DIR}/src/tensor_impl_cuda/MEM_LOGGER.cu
    )
endif()

pybind11_add_module(oguntron ${OGUNTRON_SOURCES})
if(USE_CUDA)
    oguntron_configure_cuda_target(oguntron)
endif()

if(OpenMP_CXX_FOUND)
    target_link_libraries(oguntron PRIVATE OpenMP::OpenMP_CXX)
endif()
target_link_libraries(oguntron PRIVATE CUDA::cudart)

add_custom_command(TARGET oguntron PRE_BUILD
    COMMAND ${CMAKE_COMMAND} -E rm -f
        "${PYTHON_SITE}/oguntron.pyd"
        "${PYTHON_SITE}/oguntron.lib"
        "${PYTHON_SITE}/oguntron.exp"
        "${PYTHON_SITE}/oguntron.pdb"
        "${PYTHON_SITE}/oguntron.ilk"
)

add_custom_command(TARGET oguntron POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy
        $<TARGET_FILE:oguntron>
        "${PYTHON_SITE}"
)
