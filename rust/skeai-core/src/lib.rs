//! SkeAI native numerical core.
//!
//! The first milestone provides a safe contiguous f64 tensor buffer and a
//! reference matrix multiplication implementation. Python integration and
//! optimized kernels will be added only after correctness is established.

pub mod mlp;

#[cfg(feature = "opencl")]
pub mod opencl;

#[cfg(feature = "opencl")]
pub mod hybrid;

use std::error::Error;
use std::fmt::{Display, Formatter};

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TensorError {
    ShapeOverflow,
    DataLengthMismatch { expected: usize, actual: usize },
    MatMulDimensionMismatch { left_cols: usize, right_rows: usize },
}

impl Display for TensorError {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::ShapeOverflow => write!(f, "tensor shape size overflow"),
            Self::DataLengthMismatch { expected, actual } => {
                write!(
                    f,
                    "tensor data length mismatch: expected {expected}, got {actual}"
                )
            }
            Self::MatMulDimensionMismatch {
                left_cols,
                right_rows,
            } => {
                write!(
                    f,
                    "matrix dimensions do not match: left columns {left_cols}, right rows {right_rows}"
                )
            }
        }
    }
}

impl Error for TensorError {}

#[derive(Debug, Clone, PartialEq)]
pub struct Tensor {
    data: Vec<f64>,
    rows: usize,
    cols: usize,
}

impl Tensor {
    pub fn from_vec(rows: usize, cols: usize, data: Vec<f64>) -> Result<Self, TensorError> {
        let expected = rows.checked_mul(cols).ok_or(TensorError::ShapeOverflow)?;
        if data.len() != expected {
            return Err(TensorError::DataLengthMismatch {
                expected,
                actual: data.len(),
            });
        }
        Ok(Self { data, rows, cols })
    }

    pub fn zeros(rows: usize, cols: usize) -> Result<Self, TensorError> {
        let size = rows.checked_mul(cols).ok_or(TensorError::ShapeOverflow)?;
        Ok(Self {
            data: vec![0.0; size],
            rows,
            cols,
        })
    }

    pub fn rows(&self) -> usize {
        self.rows
    }

    pub fn cols(&self) -> usize {
        self.cols
    }

    pub fn as_slice(&self) -> &[f64] {
        &self.data
    }

    pub fn as_mut_slice(&mut self) -> &mut [f64] {
        &mut self.data
    }

    pub fn matmul(&self, rhs: &Self) -> Result<Self, TensorError> {
        if self.cols != rhs.rows {
            return Err(TensorError::MatMulDimensionMismatch {
                left_cols: self.cols,
                right_rows: rhs.rows,
            });
        }

        let mut output = Self::zeros(self.rows, rhs.cols)?;
        for row in 0..self.rows {
            for inner in 0..self.cols {
                let left_value = self.data[row * self.cols + inner];
                let rhs_offset = inner * rhs.cols;
                let out_offset = row * rhs.cols;
                for col in 0..rhs.cols {
                    output.data[out_offset + col] += left_value * rhs.data[rhs_offset + col];
                }
            }
        }
        Ok(output)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn creates_contiguous_tensor() {
        let tensor = Tensor::from_vec(2, 3, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
        assert_eq!((tensor.rows(), tensor.cols()), (2, 3));
        assert_eq!(tensor.as_slice(), &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    }

    #[test]
    fn rejects_wrong_storage_length() {
        assert_eq!(
            Tensor::from_vec(2, 2, vec![1.0, 2.0, 3.0]).unwrap_err(),
            TensorError::DataLengthMismatch {
                expected: 4,
                actual: 3
            }
        );
    }

    #[test]
    fn matrix_multiplication_matches_reference() {
        let left = Tensor::from_vec(2, 3, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
        let right = Tensor::from_vec(3, 2, vec![7.0, 8.0, 9.0, 10.0, 11.0, 12.0]).unwrap();
        let output = left.matmul(&right).unwrap();
        assert_eq!((output.rows(), output.cols()), (2, 2));
        assert_eq!(output.as_slice(), &[58.0, 64.0, 139.0, 154.0]);
    }

    #[test]
    fn rejects_incompatible_matrix_dimensions() {
        let left = Tensor::zeros(2, 3).unwrap();
        let right = Tensor::zeros(4, 2).unwrap();
        assert_eq!(
            left.matmul(&right).unwrap_err(),
            TensorError::MatMulDimensionMismatch {
                left_cols: 3,
                right_rows: 4
            }
        );
    }
}
