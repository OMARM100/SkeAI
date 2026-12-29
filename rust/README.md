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

## Asynchronous hybrid CPU/GPU execution

The `hybrid` module provides separate CPU and GPU worker lanes. Independent
matrix operations are submitted without waiting; small workloads are routed to
CPU workers and larger workloads to a dedicated OpenCL worker. The GPU worker
owns its OpenCL context and queue, avoiding concurrent mutation of a shared
kernel. The initial routing threshold is configurable in estimated FLOPs and
must be tuned with measurements for the target machine. Worker queues are
bounded to prevent unbounded tensor buffering under load.

Run the hybrid overlap and correctness example:

    cargo run --release --manifest-path rust/skeai-core/Cargo.toml --features opencl --example hybrid_benchmark

The example submits a small CPU operation and a larger GPU operation before
waiting for either result. It reports queue delay, worker execution time, and
the measured intersection of the CPU and GPU worker intervals. GPU execution
time includes allocation and host/device transfers, not only kernel time. A
single run is not a performance conclusion; repeat it to assess variability.
This is still not a full training engine, gradient scheduler, or shared
device-memory manager. Those are the next stages before training larger models.

Python remains responsible for the existing UI, training orchestration,
datasets, checkpoints, and developer tools. No existing C++ or Python files
are removed or replaced by this Rust milestone.
