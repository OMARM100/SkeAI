use std::hint::black_box;
use std::time::Instant;

use skeai_core::Tensor;

const SIZES: &[usize] = &[64, 128, 256, 512];
const SAMPLES: usize = 3;

fn make_matrix(size: usize, seed: usize) -> Tensor {
    let data = (0..size * size)
        .map(|index| (((index + seed) % 101) as f64 - 50.0) / 50.0)
        .collect();

    Tensor::from_vec(size, size, data).expect("valid matrix shape")
}

fn benchmark(size: usize) {
    let left = make_matrix(size, 7);
    let right = make_matrix(size, 29);

    // Warm up the implementation before collecting measurements.
    black_box(left.matmul(&right).expect("matrix multiplication"));

    let mut elapsed_samples = Vec::with_capacity(SAMPLES);

    for _ in 0..SAMPLES {
        let start = Instant::now();
        let result = left.matmul(&right).expect("matrix multiplication");
        let elapsed = start.elapsed();
        black_box(result);
        elapsed_samples.push(elapsed.as_secs_f64());
    }

    let best_seconds = elapsed_samples
        .iter()
        .copied()
        .fold(f64::INFINITY, f64::min);

    let operations = 2.0 * (size as f64).powi(3);
    let gflops = operations / best_seconds / 1_000_000_000.0;

    println!(
        "{size:>4} x {size:<4} | best: {:>9.3} ms | {:>8.3} GFLOPS",
        best_seconds * 1_000.0,
        gflops
    );
}

fn main() {
    println!("SkeAI Rust matrix multiplication benchmark");
    println!("Release mode is recommended; best of {SAMPLES} samples.");
    println!("------------------------------------------------------");
    println!(" Shape       | Time           | Throughput");

    for &size in SIZES {
        benchmark(size);
    }

    println!("------------------------------------------------------");
}
