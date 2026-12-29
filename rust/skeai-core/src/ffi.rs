//! Stable C ABI for the optional Python/Rust numerical bridge.
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::slice;

/// Row-major f64 matrix multiplication.
///
/// Returns 0 on success; negative values indicate invalid pointers, dimensions,
/// allocation overflow, or an internal panic. The caller owns all buffers.
#[no_mangle]
pub unsafe extern "C" fn skeai_matmul_f64(
    left: *const f64,
    right: *const f64,
    output: *mut f64,
    rows: usize,
    inner: usize,
    cols: usize,
) -> i32 {
    let Some(left_len) = rows.checked_mul(inner) else {
        return -2;
    };
    let Some(right_len) = inner.checked_mul(cols) else {
        return -2;
    };
    let Some(output_len) = rows.checked_mul(cols) else {
        return -2;
    };

    // Empty matrices have no elements to read or write. Avoid constructing
    // slices from potentially dangling zero-length pointers.
    if left_len == 0 || right_len == 0 || output_len == 0 {
        return 0;
    }
    if left.is_null() || right.is_null() || output.is_null() {
        return -1;
    }

    catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: the C ABI caller guarantees buffers of the checked lengths.
        let left_values = unsafe { slice::from_raw_parts(left, left_len) };
        let right_values = unsafe { slice::from_raw_parts(right, right_len) };
        let output_values = unsafe { slice::from_raw_parts_mut(output, output_len) };

        output_values.fill(0.0);

        // Match the C++ cache-blocked kernel's row-major accumulation order.
        // Keeping k tiles ascending preserves each output cell's summation
        // order while improving reuse of the right-hand matrix.
        const TILE: usize = 32;
        let mut row_start = 0;
        while row_start < rows {
            let row_end = (row_start + TILE).min(rows);
            let mut k_start = 0;
            while k_start < inner {
                let k_end = (k_start + TILE).min(inner);
                let mut col_start = 0;
                while col_start < cols {
                    let col_end = (col_start + TILE).min(cols);

                    for row in row_start..row_end {
                        let left_row = row * inner;
                        let output_row = row * cols;
                        for k in k_start..k_end {
                            let value = left_values[left_row + k];
                            let right_row = k * cols;
                            for col in col_start..col_end {
                                output_values[output_row + col] +=
                                    value * right_values[right_row + col];
                            }
                        }
                    }
                    col_start += TILE;
                }
                k_start += TILE;
            }
            row_start += TILE;
        }
        0
    }))
    .unwrap_or(-5)
}
