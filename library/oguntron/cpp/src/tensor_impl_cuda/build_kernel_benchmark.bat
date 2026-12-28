@echo off
setlocal

set "NVCC=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.2\bin\nvcc.exe"
set "HOST_COMPILER=C:\Program Files\Microsoft Visual Studio\18\Insiders\VC\Tools\MSVC\14.44.35207\bin\HostX64\x64"
set "VCVARS64=C:\Program Files\Microsoft Visual Studio\18\Insiders\VC\Auxiliary\Build\vcvars64.bat"
set "REPO_ROOT=C:\Users\nitro\Documents\OGUNTRONPROJECT"
set "CPP_INCLUDE=%REPO_ROOT%\library\oguntron\cpp\include"
set "CUDA_CPP_INCLUDE=%CPP_INCLUDE%\cuda"
set "CUDA_INCLUDE=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.2\include"
set "CUDA_SOURCE_DIR=%REPO_ROOT%\library\oguntron\cpp\src\tensor_impl_cuda"

call "%VCVARS64%" -vcvars_ver=14.44 || exit /b 1
pushd "%REPO_ROOT%" || exit /b 1

"%NVCC%" -ccbin "%HOST_COMPILER%" ^
    -std=c++20 ^
    -arch=sm_120 ^
    -rdc=true ^
    -Xcompiler=/Zc:preprocessor ^
    -I"%REPO_ROOT%" ^
    -I"%CPP_INCLUDE%" ^
    -I"%CUDA_CPP_INCLUDE%" ^
    -I"%CUDA_INCLUDE%" ^
    "%CUDA_SOURCE_DIR%\kernel_benchmark.cu" ^
    "%CUDA_SOURCE_DIR%\matmul.cu" ^
    "%CUDA_SOURCE_DIR%\gpu_reduce_op.cu" ^
    "%REPO_ROOT%\library\oguntron\cpp\src\Allocator.cpp" ^
    -lcublas -lcudart ^
    -o out.exe

set "STATUS=%ERRORLEVEL%"
popd
exit /b %STATUS%
