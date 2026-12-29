use skeai_core::{opencl::OpenClBackend, Tensor};
use std::time::{Duration, Instant};

fn median(mut samples: Vec<Duration>) -> Duration {
    samples.sort_unstable();
    samples[samples.len() / 2]
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let gpu = OpenClBackend::new()?;
    println!("OpenCL device: {}", gpu.device_name());
    println!("Times include GPU buffer allocation and host/device transfers.");
    println!("Each result is the median of 5 measured runs after one warm-up.");
    println!();

    for n in [64usize, 128, 256, 512] {
        let left_data: Vec<f64> = (0..n * n)
            .map(|i| ((i % 17) as f64 - 8.0) / 17.0)
            .collect();
        let right_data: Vec<f64> = (0..n * n)
            .map(|i| ((i % 13) as f64 - 6.0) / 13.0)
            .collect();
        let left = Tensor::from_vec(n, n, left_data)?;
        let right = Tensor::from_vec(n, n, right_data)?;

        let cpu_reference = left.matmul(&right)?;
        let gpu_result = gpu.matmul(&left, &right)?;
        let max_error = cpu_reference
            .as_slice()
            .iter()
            .zip(gpu_result.as_slice())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        if max_error > 1e-8 {
            return Err(format!(
                "correctness check failed for {n}x{n}: max error {max_error}"
            )
            .into());
        }

        // Warm-up both paths before collecting timings.
        let _ = left.matmul(&right)?;
        let _ = gpu.matmul(&left, &right)?;

        let mut cpu_samples = Vec::with_capacity(5);
        let mut gpu_samples = Vec::with_capacity(5);
        for _ in 0..5 {
            let start = Instant::now();
            let _ = left.matmul(&right)?;
            cpu_samples.push(start.elapsed());

            let start = Instant::now();
            let _ = gpu.matmul(&left, &right)?;
            gpu_samples.push(start.elapsed());
        }

        let cpu = median(cpu_samples);
        let gpu_time = median(gpu_samples);
        let speedup = cpu.as_secs_f64() / gpu_time.as_secs_f64();
        println!(
            "{n:>4}x{n:<4} CPU {:>9.3} ms | GPU {:>9.3} ms | CPU/GPU {:>6.2}x | max error {:.3e}",
            cpu.as_secs_f64() * 1000.0,
            gpu_time.as_secs_f64() * 1000.0,
            speedup,
            max_error
        );
    }

    Ok(())
}
