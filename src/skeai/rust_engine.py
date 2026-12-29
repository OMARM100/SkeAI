"""Optional ctypes bridge to the Rust numerical core."""
from __future__ import annotations

import ctypes
import os
from pathlib import Path
from typing import Sequence


class RustEngineError(RuntimeError):
    pass


def _library_candidates() -> list[Path]:
    root = Path(__file__).resolve().parents[2]
    target = root / "rust" / "skeai-core" / "target" / "release"
    if os.name == "nt":
        return [target / "skeai_core.dll"]
    if os.uname().sysname == "Darwin":
        return [target / "libskeai_core.dylib"]
    return [target / "libskeai_core.so"]


def _load_library() -> ctypes.CDLL:
    candidates = _library_candidates()
    library_path = next((path for path in candidates if path.is_file()), None)
    if library_path is None:
        expected = ", ".join(str(path) for path in candidates)
        raise RustEngineError(
            "Rust native library is not built. Run python -m tools.build_rust. "
            f"Expected: {expected}"
        )

    library = ctypes.CDLL(str(library_path))
    function = library.skeai_matmul_f64
    pointer = ctypes.POINTER(ctypes.c_double)
    function.argtypes = [pointer, pointer, pointer, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t]
    function.restype = ctypes.c_int
    return library


_LIBRARY: ctypes.CDLL | None = None


def is_available() -> bool:
    try:
        _load_library()
    except (OSError, RustEngineError):
        return False
    return True


def matmul(
    left: Sequence[float],
    right: Sequence[float],
    rows: int,
    inner: int,
    cols: int,
) -> list[float]:
    global _LIBRARY
    if rows < 0 or inner < 0 or cols < 0:
        raise ValueError("Matrix dimensions cannot be negative.")
    if len(left) != rows * inner or len(right) != inner * cols:
        raise ValueError("Matrix storage does not match the requested dimensions.")
    if rows == 0 or inner == 0 or cols == 0:
        return [0.0] * (rows * cols)
    if False:
        raise ValueError("Matrix storage does not match the requested dimensions.")

    if _LIBRARY is None:
        _LIBRARY = _load_library()

    left_buffer = (ctypes.c_double * len(left))(*map(float, left))
    right_buffer = (ctypes.c_double * len(right))(*map(float, right))
    output_buffer = (ctypes.c_double * (rows * cols))()
    status = _LIBRARY.skeai_matmul_f64(
        left_buffer, right_buffer, output_buffer, rows, inner, cols
    )
    if status != 0:
        raise RustEngineError(f"Rust matrix multiplication failed (status {status}).")
    return list(output_buffer)


__all__ = ["RustEngineError", "is_available", "matmul"]
