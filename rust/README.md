# SkeAI Rust Core

This directory contains the new native numerical core, written in Rust.

## Current milestone

The initial crate is intentionally small and dependency-free. It provides:

- Safe contiguous f64 tensor storage.
- Shape and storage-length validation.
- A reference matrix multiplication implementation.
- Rust unit tests for correctness and invalid dimensions.

Python remains responsible for the existing UI, training orchestration, datasets, checkpoints, and developer tools. The Python-to-Rust extension boundary will be introduced in a later milestone after the native core passes its standalone correctness tests.

## Run tests

From the repository root:

    cargo test --manifest-path rust/skeai-core/Cargo.toml
    cargo test --manifest-path rust/skeai-core/Cargo.toml --release

No existing C++ or Python files are removed or replaced in this milestone.
