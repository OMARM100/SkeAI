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

    if output_len == 0 {
        return 0;
    }
    if output.is_null() || (left_len > 0 && left.is_null()) || (right_len > 0 && right.is_null()) {
        return -1;
    }

    catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: the C ABI caller guarantees buffers of the checked lengths.
        let output_values = unsafe { slice::from_raw_parts_mut(output, output_len) };
        output_values.fill(0.0);

        // An empty reduction dimension produces a correctly shaped zero matrix.
        if left_len == 0 || right_len == 0 {
            return 0;
        }

        // SAFETY: non-empty input buffers were checked for null above.
        let left_values = unsafe { slice::from_raw_parts(left, left_len) };
        let right_values = unsafe { slice::from_raw_parts(right, right_len) };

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


#[cfg(test)]
mod tests {
    use super::skeai_matmul_f64;

    #[test]
    fn ffi_matmul_writes_expected_row_major_result() {
        let left = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let right = [7.0, 8.0, 9.0, 10.0, 11.0, 12.0];
        let mut output = [0.0; 4];
        let status = unsafe {
            skeai_matmul_f64(
                left.as_ptr(),
                right.as_ptr(),
                output.as_mut_ptr(),
                2,
                3,
                2,
            )
        };
        assert_eq!(status, 0);
        assert_eq!(output, [58.0, 64.0, 139.0, 154.0]);
    }

    #[test]
    fn ffi_empty_reduction_returns_zero_matrix() {
        let empty: [f64; 0] = [];
        let mut output = [f64::NAN; 6];
        let status = unsafe {
            skeai_matmul_f64(
                empty.as_ptr(),
                empty.as_ptr(),
                output.as_mut_ptr(),
                2,
                0,
                3,
            )
        };
        assert_eq!(status, 0);
        assert_eq!(output, [0.0; 6]);
    }

    #[test]
    fn ffi_rejects_null_nonempty_buffers() {
        let right = [1.0];
        let mut output = [0.0];
        let status = unsafe {
            skeai_matmul_f64(
                std::ptr::null(),
                right.as_ptr(),
                output.as_mut_ptr(),
                1,
                1,
                1,
            )
        };
        assert_eq!(status, -1);
    }
}
