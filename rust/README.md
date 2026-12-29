# SkeAI Rust Core

This directory contains the native numerical core, written in Rust.

## CPU core

The default build is dependency-free and provides:

- Safe contiguous f64 tensor storage.
- Shape and storage-length validation.
- A reference CPU matrix multiplication implementation.
- Rust unit tests for correctness and invalid dimensions.

Run the CPU tests:

    cargo fmt --manifest-path rust/skeai-core/Cargo.toml -- --check
    cargo test --manifest-path rust/skeai-core/Cargo.toml
    cargo test --release --manifest-path rust/skeai-core/Cargo.toml

## Optional OpenCL GPU backend

The `opencl` feature adds a dynamically loaded OpenCL backend. It does not
require an OpenCL SDK or link-time OpenCL import library. On Windows, the
system OpenCL ICD loader and a working vendor driver must be installed.

The backend selects the first available OpenCL GPU, compiles an f64 matrix
multiplication kernel, and includes host/device transfers in each operation.
The existing CPU implementation remains available and unchanged.

Build and run the comparison benchmark:

    cargo run --release --manifest-path rust/skeai-core/Cargo.toml --features opencl --example opencl_benchmark

The benchmark checks CPU/GPU numerical agreement and reports median timings
from five runs after a warm-up. GPU timings include buffer allocation and data
transfers, so they represent the full call cost rather than kernel time alone.
A GPU speedup is not guaranteed; use the measured results to decide which
backend is appropriate for each workload.

Python remains responsible for the existing UI, training orchestration,
datasets, checkpoints, and developer tools. No existing C++ or Python files
are removed or replaced by this Rust milestone.
