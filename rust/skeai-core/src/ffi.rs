//! Stable C ABI for the optional Python/Rust numerical bridge.
use crate::Tensor;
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
    if left.is_null() || right.is_null() || output.is_null() {
        return -1;
    }
    let Some(left_len) = rows.checked_mul(inner) else {
        return -2;
    };
    let Some(right_len) = inner.checked_mul(cols) else {
        return -2;
    };
    let Some(output_len) = rows.checked_mul(cols) else {
        return -2;
    };

    let result = catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: the caller promises valid buffers of the checked lengths.
        let left_values = unsafe { slice::from_raw_parts(left, left_len) };
        let right_values = unsafe { slice::from_raw_parts(right, right_len) };
        let output_values = unsafe { slice::from_raw_parts_mut(output, output_len) };
        let left_tensor = match Tensor::from_vec(rows, inner, left_values.to_vec()) {
            Ok(value) => value,
            Err(_) => return -3,
        };
        let right_tensor = match Tensor::from_vec(inner, cols, right_values.to_vec()) {
            Ok(value) => value,
            Err(_) => return -3,
        };
        let product = match left_tensor.matmul(&right_tensor) {
            Ok(value) => value,
            Err(_) => return -4,
        };
        output_values.copy_from_slice(product.as_slice());
        0
    }));

    result.unwrap_or(-5)
}
