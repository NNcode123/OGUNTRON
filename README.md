# OGUNTRON

OGUNTRON is a C++- and CUDA-backed tensor library exposed to Python via pybind11.
It provides row-major CPU/GPU tensor operations and reverse-mode autograd, with planned support for quantum circuit simulation and machine learning models.

## Project Structure

```text
OGUNTRONPROJECT/
├── LICENSE
├── Project_State.md
├── README.md
├── pyq_numpy_torch_benchmark.png
└── library/oguntron/
    ├── AMP/
    │   ├── amp_utils.hpp
    │   ├── bfloat.hpp
    │   └── half.hpp
    ├── build_files/
    │   └── CMakeLists.txt
    ├── cpp/
    │   ├── Tensor/
    │   │   ├── Autograd/
    │   │   └── ops/{include,src}/
    │   ├── include/{Storage,cuda,simd,thread,...}
    │   └── src/{Allocator.cpp,test.cpp,tensor_impl_cpu,tensor_impl_cuda}
    ├── python/
    │   ├── bindings/
    │   └── tests/
    └── cuda_benchmark.png
```

- `library/oguntron/python/bindings/`: pybind11 extension (`oguntron`) and NumPy interop layer.
- `library/oguntron/cpp/`: Core tensor engine, memory allocator, autograd graph, and CPU/CUDA backends.
- `library/oguntron/python/tests/`: Autograd, slicing, functional validation, and CPU/GPU benchmarks.
- `library/oguntron/AMP/`: Mixed-precision scalar types and helpers (`half.hpp`, `bfloat.hpp`, `amp_utils.hpp`).

## Building

**Prerequisites:** CMake >= 3.16, a C++20 compiler, Python 3.x with development headers and `pybind11`, the NVIDIA CUDA Toolkit, and optional OpenMP / OpenBLAS.

Configure and build the `oguntron` Python extension from the repository root (`-DUSE_CUDA=ON|OFF` controls CUDA kernel compilation; defaults to `ON`):

```powershell
cmake -S library/oguntron/build_files -B library/oguntron/build -DUSE_CUDA=ON
cmake --build library/oguntron/build --config Release --target oguntron
```

The build copies the compiled `oguntron` module into the active Python environment's `site-packages`. Verify the installation with:

```python
import oguntron as ogu
```

If automatic dependency discovery fails, pass explicit CMake hints such as `-DPython_EXECUTABLE=<path>`, `-Dpybind11_DIR=<path>`, or `-DCUDAToolkit_ROOT=<path>`.
On Windows, ensure any external libraries (such as OpenBLAS via vcpkg or MSYS2) match the compiler toolchain and architecture used by CMake.

## Testing and Benchmarks

Run validation and benchmark scripts from the repository root:

```powershell
# MNIST MLP training/evaluation using OGUNTRON forward, autograd, and SGD
python library/oguntron/python/tests/test_backward.py

# Chained forward and backward autograd stress test
python library/oguntron/python/tests/backward_prop.py

# Pathological autograd graph edge-case checks
python library/oguntron/python/tests/test_pathological_backprop.py

# CUDA elementwise correctness checks and GPU benchmark suite
python library/oguntron/python/tests/gpu_tests.py

# CUDA backward-pass latency benchmark against PyTorch
python library/oguntron/python/tests/gpu_backprop_benchmark.py

# CPU elementwise and einsum benchmark against NumPy and PyTorch
python library/oguntron/python/tests/test.py
```

Benchmark visualizations are written to `pyq_numpy_torch_benchmark.png` (CPU via `test.py`) and `library/oguntron/cuda_benchmark.png` (GPU via `gpu_tests.py`).

## Memory Layout

Tensors use contiguous **row-major (C-style)** storage matching NumPy's default layout.
For a 3D tensor with shape $(d_0, d_1, d_2)$, element $(i, j, k)$ maps to linear offset:

$$\operatorname{index}(i, j, k) = i(d_1 d_2) + j(d_2) + k$$

Earlier indices carry larger strides while the last dimension remains contiguous in memory for cache locality and NumPy interoperability.

## Roadmap

- Expanded CPU and GPU linear algebra, including optimized OpenBLAS and cuBLAS matrix multiplication.
- Improved tensor slicing, broadcasting, and indexing kernels.
- Broader automatic differentiation coverage across reductions and contractions.
- Further CPU SIMD vectorization and CUDA kernel optimization.
- Native quantum circuit simulation and basic machine learning primitives.
