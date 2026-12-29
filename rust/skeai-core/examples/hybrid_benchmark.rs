use skeai_core::{
    hybrid::{ExecutionDevice, HybridExecutor, MatmulOutput},
    Tensor,
};
use std::time::Duration;

fn square_matrix(n: usize, seed: usize) -> Result<Tensor, Box<dyn std::error::Error>> {
    let data = (0..n * n)
        .map(|index| ((index + seed) % 19) as f64 / 19.0)
        .collect();
    Ok(Tensor::from_vec(n, n, data)?)
}

fn max_error(
    left: &Tensor,
    right: &Tensor,
    actual: &Tensor,
) -> Result<f64, Box<dyn std::error::Error>> {
    Ok(left
        .matmul(right)?
        .as_slice()
        .iter()
        .zip(actual.as_slice())
        .map(|(expected, found)| (expected - found).abs())
        .fold(0.0_f64, f64::max))
}

fn overlap(a: &MatmulOutput, b: &MatmulOutput) -> Duration {
    let start = a.metrics.start_offset.max(b.metrics.start_offset);
    let end = a.metrics.end_offset.min(b.metrics.end_offset);
    end.saturating_sub(start)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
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

    // Submit both independent operations before waiting on either worker lane.
    let cpu_job = executor.submit_matmul(small_left.clone(), small_right.clone())?;
    let gpu_job = executor.submit_matmul(large_left.clone(), large_right.clone())?;

    let cpu = cpu_job.wait()?;
    let gpu = gpu_job.wait()?;

    let cpu_error = max_error(&small_left, &small_right, &cpu.tensor)?;
    let gpu_error = max_error(&large_left, &large_right, &gpu.tensor)?;
    let overlap_time = overlap(&cpu, &gpu);

    println!(
        "192x192 -> {:?}: queue {:.3} ms, work {:.3} ms, error {:.3e}",
        cpu.device,
        cpu.metrics.queue_wait.as_secs_f64() * 1000.0,
        cpu.metrics.execution_time.as_secs_f64() * 1000.0,
        cpu_error
    );
    println!(
        "256x256 -> {:?}: queue {:.3} ms, work {:.3} ms, error {:.3e}",
        gpu.device,
        gpu.metrics.queue_wait.as_secs_f64() * 1000.0,
        gpu.metrics.execution_time.as_secs_f64() * 1000.0,
        gpu_error
    );
    println!(
        "Measured CPU/GPU worker overlap: {:.3} ms",
        overlap_time.as_secs_f64() * 1000.0
    );

    if cpu.device != ExecutionDevice::Cpu || gpu.device != ExecutionDevice::Gpu {
        return Err("hybrid routing did not select the expected devices".into());
    }
    if cpu_error > 1e-8 || gpu_error > 1e-8 {
        return Err("hybrid result failed the CPU correctness check".into());
    }
    if overlap_time.is_zero() {
        println!(
            "No overlap observed in this run; repeat the benchmark before drawing conclusions."
        );
    }

    Ok(())
}
