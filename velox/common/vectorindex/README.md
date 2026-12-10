# Vector Indexes

## Building GPU Vector Indexes (cuVS / FAISS GPU)

Enable `VELOX_ENABLE_CUVS=ON` to build cuVS, or `VELOX_ENABLE_FAISS_GPU=ON`
(which enables `VELOX_ENABLE_CUVS`) to use cuVS-backed FAISS vector indexes.
With `VELOX_ENABLE_FAISS_GPU=ON`, also enable `VELOX_ENABLE_FAISS=ON` for local
vector indexes, `VELOX_ENABLE_NIMBLE=ON` for Nimble vector indexes, or both.
cuVS does not require `VELOX_ENABLE_CUDF`: without it, cuVS brings its own RMM
and kvikio.

A bundled cuVS build requires Python 3.10 or later for kernel generation.
Use `-DPython_EXECUTABLE=/path/to/python` to select an interpreter.
For CUDA 13.1 and newer, install `cuda-tile[tileiras]` in that Python
environment before configuring.

Set `-DCMAKE_CUDA_ARCHITECTURES` explicitly to the architecture of the target
GPU, for example `70` for V100, `75` for T4, `80` for A100, `90` for H100, or
`native` to use the GPUs installed on the build machine. CUDA 12 supports SM 70
or newer; CUDA 13 requires SM 75 (Turing) or newer. If
`CMAKE_CUDA_ARCHITECTURES` is not set, Velox defaults to `70` for cuDF/cuVS
builds rather than letting CMake fall back to SM 52.
