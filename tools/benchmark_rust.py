"""Compare SkeAI's C++ and Rust matrix backends on the current machine."""
from __future__ import annotations

import argparse
import math
import statistics
import time

from src.skeai import engine
from src.skeai.rust_engine import is_available, matmul as rust_matmul
from src.skeai.tensor import Tensor


def timed(callable_, repeats: int) -> tuple[float, object]:
    samples: list[float] = []
    result = None
    for _ in range(repeats):
        started = time.perf_counter()
        result = callable_()
        samples.append((time.perf_counter() - started) * 1000.0)
    return statistics.median(samples), result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sizes", nargs="+", type=int, default=[64, 128, 256, 512])
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    if args.repeats < 1 or any(size < 1 for size in args.sizes):
        parser.error("sizes and repeats must be positive")
    if not engine.NATIVE_AVAILABLE:
        raise SystemExit("Build the C++ extension first: python -m tools.build_cpp")
    if not is_available():
        raise SystemExit("Build the Rust core first: python -m tools.build_rust")

    print("backend comparison: C++ vs Rust CPU GEMM")
    print("times are median milliseconds; includes Python/FFI conversion overhead")
    print("size | C++ ms | Rust ms | C++/Rust | max abs error")
    for size in args.sizes:
        left = Tensor([
            [math.sin(row * 0.17 + col * 0.11) for col in range(size)]
            for row in range(size)
        ])
        right = Tensor([
            [math.cos(row * 0.07 - col * 0.13) for col in range(size)]
            for row in range(size)
        ])

        # C++ Storage.to_list() already returns a flat row-major list.
        cpp_ms, cpp_flat = timed(
            lambda: engine.matmul(
                left._storage, right._storage, size, size, size, size
            ).to_list(),
            args.repeats,
        )
        rust_ms, rust_result = timed(
            lambda: rust_matmul(left.flatten(), right.flatten(), size, size, size),
            args.repeats,
        )
        if len(cpp_flat) != len(rust_result):
            raise RuntimeError(
                "Backend output size mismatch: "
                f"C++ returned {len(cpp_flat)} values, "
                f"Rust returned {len(rust_result)} values."
            )
        max_error = max(
            (abs(a - b) for a, b in zip(cpp_flat, rust_result)),
            default=0.0,
        )
        ratio = cpp_ms / rust_ms if rust_ms > 0.0 else float("inf")
        print(
            f"{size:4d} | {cpp_ms:7.3f} | {rust_ms:7.3f} | "
            f"{ratio:8.3f}x | {max_error:.3e}"
        )


if __name__ == "__main__":
    main()
