# OGUNTRON

OGUNTRON is a C++-backed tensor library exposed to Python. It supports efficient and scalable linear algebra operations, with planned native support for quantum circuit simulations and machine learning models.

## Architecture

```text
OGUNTRONProject/
├── README.md
└── library/oguntron/
    ├── bindings/
    │   ├── Autograd/
    │   ├── Tensor_ops/
    │   ├── bindings.hpp
    │   ├── dtype.hpp
    │   ├── dtype_bindings.cpp
    │   ├── pybind_module.cpp
    │   ├── PyType.hpp
    │   ├── tensor_init.cpp
    │   └── Tensor.hpp
    ├── cpp/
    │   └── src/
    │       ├── tensor.hpp
    │       ├── tensor_imp_files/
    │       ├── test.cpp
    │       └── thread/
    └── tests/
        ├── func_test.py
        ├── libe.py
        └── test.py
```

The project is organized into three primary layers:

- **bindings/**: The pybind11 interface that exposes the native tensor engine to Python.
- **cpp/src/**: The core tensor implementation, including slicing, broadcasting, reductions, and thread management.
- **tests/**: Validation, stress-testing, and benchmarking scripts used to evaluate the module.

---

## Building from Source

These instructions assume you are building from the repository root and that the source tree matches the repository layout shown above.

### Prerequisites

- CMake 3.16 or newer.
- A C++20-compatible compiler.
- A C17-compatible C compiler.
- Python 3.x with development headers.
- pybind11.
- NVIDIA CUDA Toolkit development headers and runtime libraries (for CUDA-enabled builds).
- OpenBLAS for optimized CPU matrix multiplication.
- OpenMP (optional).

### OpenBLAS Installation

OGUNTRON uses OpenBLAS to provide optimized CPU linear algebra operations through the CBLAS interface.

OpenBLAS provides highly optimized implementations of common BLAS routines, including matrix multiplication (`cblas_sgemm` and `cblas_dgemm`).

There are two ways to obtain OpenBLAS:

1. **Automatic dependency management:** Use a package manager integrated with CMake to install and locate OpenBLAS.
2. **Manual installation:** Install OpenBLAS independently and configure the compiler and linker to locate its headers and libraries.

#### Option 1: Automatic Dependency Management (Recommended)

For development, using a package manager such as vcpkg is recommended.

CMake can locate an installed OpenBLAS package through its package configuration files. A vcpkg manifest can also declare OpenBLAS as a project dependency, allowing vcpkg to install it during configuration.

For example, a `vcpkg.json` manifest can contain:

```json
{
    "name": "oguntron",
    "version-string": "0.1.0",
    "dependencies": [
        "openblas"
    ]
}
```

Configure CMake with the vcpkg toolchain:

```bash
cmake -S library/oguntron/build_files -B library/oguntron/build \
    -DCMAKE_TOOLCHAIN_FILE=C:/vcpkg/scripts/buildsystems/vcpkg.cmake
```

CMake can then discover dependencies installed through vcpkg, provided the project's CMake configuration uses the appropriate package discovery mechanism.

**Note:** CMake does not install arbitrary dependencies automatically by itself. The package manager handles installation, while CMake handles dependency discovery and build configuration.

#### Option 2: Manual Installation

If automatic dependency discovery is unavailable, OpenBLAS can be installed manually.

The compiler must be able to locate:

- The OpenBLAS header files.
- The OpenBLAS library files.
- The OpenBLAS runtime DLL, when dynamically linking on Windows.

##### Windows: MSVC

For users compiling with Microsoft Visual C++ (MSVC), OpenBLAS must be built or installed using an MSVC-compatible distribution.

One approach is to install OpenBLAS through vcpkg:

```powershell
cd C:\vcpkg

.\vcpkg install openblas:x64-windows
```

The default installation directories are:

```text
C:\vcpkg\installed\x64-windows\
├── include\
├── lib\
└── bin\
```

The `include` directory contains the OpenBLAS headers, while `lib` contains the linker libraries and `bin` contains runtime DLLs when applicable.

In a Visual Studio Developer Command Prompt or Developer PowerShell, configure the environment:

```cmd
set "INCLUDE=%INCLUDE%;C:\vcpkg\installed\x64-windows\include"
set "LIB=%LIB%;C:\vcpkg\installed\x64-windows\lib"
```

The program can then be compiled using:

```cmd
cl /std:c++20 /EHsc matmul.cpp openblas.lib /Fe:matmul.exe
```

The exact library filename should be verified in the installed `lib` directory.

##### Windows: MinGW / MSYS2

For users compiling with GCC through MSYS2, OpenBLAS can be installed through the MINGW64 package repository:

```bash
pacman -S mingw-w64-x86_64-openblas
```

The typical installation directories are:

```text
C:\msys64\mingw64\
├── include\
│   └── openblas\
│       └── cblas.h
├── lib\
│   ├── libopenblas.a
│   └── libopenblas.dll.a
└── bin\
```

If using:

```cpp
#include <openblas/cblas.h>
```

GCC can compile and link using:

```bash
g++ -std=c++20 matmul.cpp -lopenblas -o matmul.exe
```

If the compiler cannot locate the headers or libraries, explicitly provide the paths:

```bash
g++ -std=c++20 matmul.cpp \
    -I/mingw64/include \
    -L/mingw64/lib \
    -lopenblas \
    -o matmul.exe
```

For PowerShell, the equivalent paths are:

```powershell
-I"C:\msys64\mingw64\include"
-L"C:\msys64\mingw64\lib"
```

Make sure the MSYS2 MINGW64 `bin` directory is available on `PATH` when running a dynamically linked executable.

**Important:** MSVC and MinGW use different toolchains and library formats. Do not attempt to link MinGW `.a` or `.dll.a` libraries directly with MSVC. Use an OpenBLAS installation compatible with the compiler being used.

##### Linux

On Debian or Ubuntu, install OpenBLAS through the system package manager:

```bash
sudo apt update
sudo apt install libopenblas-dev
```

This installs the development headers and libraries.

A program can then be compiled using:

```bash
g++ -std=c++20 matmul.cpp -lopenblas -o matmul
```

##### macOS

OpenBLAS can be installed using Homebrew:

```bash
brew install openblas
```

Depending on the Homebrew installation location, you may need to provide the appropriate include and library directories to your compiler or CMake.

---

## CMake Configuration and Build

The CMake project is named `OGUNTRON`. Its Python extension target and import name remain `oguntron` for compatibility. The CMake configuration is located in:

```text
library/oguntron/build_files/CMakeLists.txt
```

From the repository root, configure the project:

```bash
cmake -S library/oguntron/build_files -B library/oguntron/build
```

Build the Python extension in Release mode:

```bash
cmake --build library/oguntron/build --config Release --target oguntron
```

The build directory can be changed as needed.

CMake is intended to handle dependency discovery, compiler configuration, and linking. OpenBLAS should be discovered during configuration rather than requiring users to manually specify its include and library paths for every compilation.

### Python Installation

After a successful build, the generated `oguntron` extension module is automatically copied into the detected Python environment's `site-packages` directory by the CMake build script.

On Windows this will typically be a `.pyd` file; on Linux or macOS it will be the platform-specific shared library file.

### Verify the Installation

Open Python and run:

```python
import oguntron
```

If the import succeeds, the build and installation completed successfully.

---

## Testing and Examples

### Train and Test the MNIST Model

The example trains an approximately 2-million-parameter MLP using OGUNTRON for its forward pass, automatic backward pass, loss, and SGD updates.

Dense layers are expressed through broadcast elementwise multiplication followed by reductions, while the hidden activation is an elementwise square.

```bash
python library/oguntron/tests/test_backward.py
```

MNIST is downloaded to the user cache by default.

The following options can adjust a run:

- `--epochs`
- `--batch-size`
- `--train-limit`
- `--test-limit`
- `--data-dir`

Omit the dataset limits to use the full datasets.

### Stress-Test Tensor Backward Propagation

Run the standalone chained-operation test:

```bash
python library/oguntron/tests/backward_prop.py
```

By default, it prints compact values at each step of a 12-operation forward chain over 100,000 elements, then checks backward gradients on a 10,000-element tensor.

Use `--rows`, `--columns`, and `--depth` to adjust the forward stress-test dimensions and chain length.

---

## Troubleshooting

| Issue | Possible solution |
|---|---|
| `pybind11` not found | Install pybind11 and ensure CMake can locate its package configuration. |
| Wrong Python interpreter | Set `-DPython_EXECUTABLE=/path/to/python`. |
| CUDA not found | Install the CUDA Toolkit development headers and runtime libraries. |
| Compiler does not support C++20 | Use a newer compiler or specify the compiler through CMake. |
| OpenBLAS not found | Verify that OpenBLAS is installed and that CMake can locate its headers and libraries. |
| OpenBLAS linker errors | Verify that the library is compatible with the selected compiler and architecture. |
| Missing OpenBLAS DLL | Ensure the OpenBLAS runtime directory is available on `PATH`. |
| OpenMP not found | OpenMP is optional; the project can still build without it. |
| Stale CMake cache | Remove the build directory and rerun CMake configuration. |

### CMake Variables to Override

If automatic detection fails, the following variables can be used to override common configuration settings:

```bash
cmake -S library/oguntron/build_files -B library/oguntron/build \
    -DPython_EXECUTABLE=/path/to/python \
    -Dpybind11_DIR=/path/to/pybind11/share/cmake/pybind11 \
    -DCUDA_TOOLKIT_ROOT_DIR=/path/to/cuda \
    -DCMAKE_CXX_COMPILER=/path/to/compiler \
    -DCMAKE_C_COMPILER=/path/to/c-compiler
```

---

## Memory Layout

The tensor implementation uses **row-major (C-style) memory layout**, meaning multidimensional indices map linearly into contiguous memory.

For a three-dimensional tensor with dimensions \(d_0, d_1, d_2\):

\[
\operatorname{index}(i,j,k)
=
i(d_1d_2)+j(d_2)+k
\]

### General Interpretation

- Earlier indices have larger strides.
- The last dimension is contiguous in memory.
- This matches NumPy's default layout and conventional C/C++ multidimensional array storage.

### Why Row-Major?

- Cache-friendly memory access.
- Interoperability with NumPy.
- Straightforward stride computation.
- Natural fit for multidimensional indexing and slicing operations.

---

## Benchmarking

Basic operations, including standard elementwise operations and contraction/einsum routines, were benchmarked against canonical NumPy implementations.

Results demonstrated that the current implementation operates in the same general performance neighborhood as NumPy for basic routines. While NumPy remains highly optimized for more complex pipelines, OGUNTRON provides a strong baseline for performance and correctness.

### Benchmark Results

Performance visualizations can be found in:

```text
tests/results.png
```

This file contains plots comparing runtime across different tensor sizes and operations.

---

## Future Development

Planned areas of development include:

- Expanded CPU and GPU linear algebra support.
- Optimized matrix multiplication through OpenBLAS and cuBLAS.
- Improved tensor slicing and indexing.
- More advanced automatic differentiation.
- Native quantum circuit simulation.
- Basic machine learning model development.
- Further CPU vectorization and GPU kernel optimization.
