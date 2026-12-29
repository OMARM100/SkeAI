use skeai_core::{
    hybrid::{ExecutionDevice, HybridExecutor},
    Tensor,
};
use std::time::Instant;

fn square_matrix(n: usize, seed: usize) -> Result<Tensor, Box<dyn std::error::Error>> {
    let data = (0..n * n)
        .map(|index| ((index + seed) % 19) as f64 / 19.0)
        .collect();
    Ok(Tensor::from_vec(n, n, data)?)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // 3 CPU workers leave one logical thread available on a 4-thread CPU.
    // The threshold is a starting benchmark value, not a universal optimum.
    let executor = HybridExecutor::new(3, 20_000_000)?;
    println!("OpenCL device: {}", executor.gpu_device_name());
    println!(
        "GPU routing threshold: {} estimated FLOPs",
        executor.gpu_min_flops()
    );

    let small_left = square_matrix(192, 1)?;
    let small_right = square_matrix(192, 7)?;
    let large_left = square_matrix(256, 3)?;
    let large_right = square_matrix(256, 11)?;

    let start = Instant::now();

    // Both independent operations are queued before either result is awaited.
    // CPU and GPU worker lanes can therefore execute at the same time.
    let small_job = executor.submit_matmul(small_left.clone(), small_right.clone())?;
    let large_job = executor.submit_matmul(large_left.clone(), large_right.clone())?;

    let small = small_job.wait()?;
    let large = large_job.wait()?;
    let elapsed = start.elapsed();

    let small_error = small_left
        .matmul(&small_right)?
        .as_slice()
        .iter()
        .zip(small.tensor.as_slice())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    let large_error = large_left
        .matmul(&large_right)?
        .as_slice()
        .iter()
        .zip(large.tensor.as_slice())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);

    println!(
        "192x192 -> {:?}, max error {:.3e}",
        small.device, small_error
    );
    println!(
        "256x256 -> {:?}, max error {:.3e}",
        large.device, large_error
    );
    println!(
        "Both jobs submitted before waiting; wall time: {:.3} ms",
        elapsed.as_secs_f64() * 1000.0
    );

    if small.device != ExecutionDevice::Cpu || large.device != ExecutionDevice::Gpu {
        return Err("hybrid routing did not select the expected devices".into());
    }
    if small_error > 1e-8 || large_error > 1e-8 {
        return Err("hybrid result failed the CPU correctness check".into());
    }

    Ok(())
}
