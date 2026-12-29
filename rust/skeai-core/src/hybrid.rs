//! Asynchronous CPU/GPU execution for independent matrix operations.
//!
//! Each submitted operation is routed to a dedicated CPU or GPU worker lane.
//! The lanes run concurrently, so callers can keep both devices busy by
//! submitting independent operations without waiting between submissions.

use crate::opencl::OpenClBackend;
use crate::{Tensor, TensorError};
use std::sync::mpsc::{self, Receiver, SyncSender};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};

type Task = (Tensor, Tensor, SyncSender<Result<MatmulOutput, String>>);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExecutionDevice {
    Cpu,
    Gpu,
}

#[derive(Debug, Clone, PartialEq)]
pub struct MatmulOutput {
    pub tensor: Tensor,
    pub device: ExecutionDevice,
}

/// A completion handle for one asynchronously submitted matrix multiplication.
pub struct MatmulHandle {
    receiver: Receiver<Result<MatmulOutput, String>>,
}

impl MatmulHandle {
    /// Waits for this operation only. Other submitted work continues running.
    pub fn wait(self) -> Result<MatmulOutput, String> {
        self.receiver
            .recv()
            .map_err(|_| "execution worker stopped before returning a result".to_string())?
    }
}

/// Runs small matrix operations on CPU and larger ones on OpenCL GPU.
///
/// Submit multiple independent operations before waiting on their handles to
/// overlap CPU and GPU work. The threshold is expressed in estimated FLOPs
/// (2 * rows * inner_dimension * columns), not matrix dimensions.
pub struct HybridExecutor {
    cpu_sender: Option<SyncSender<Task>>,
    gpu_sender: Option<SyncSender<Task>>,
    cpu_workers: Vec<JoinHandle<()>>,
    gpu_worker: Option<JoinHandle<()>>,
    gpu_device_name: String,
    gpu_min_flops: u64,
}

impl HybridExecutor {
    /// Creates CPU workers and one GPU worker. GPU initialization is verified
    /// before the executor is returned, so unavailable hardware is explicit.
    pub fn new(cpu_workers: usize, gpu_min_flops: u64) -> Result<Self, String> {
        if cpu_workers == 0 {
            return Err("at least one CPU worker is required".into());
        }

        let (cpu_sender, cpu_receiver) =
            mpsc::sync_channel::<Task>(cpu_workers.saturating_mul(2).max(1));
        let shared_receiver = Arc::new(Mutex::new(cpu_receiver));
        let mut cpu_threads = Vec::with_capacity(cpu_workers);

        for index in 0..cpu_workers {
            let receiver = Arc::clone(&shared_receiver);
            let worker = thread::Builder::new()
                .name(format!("skeai-cpu-{index}"))
                .spawn(move || loop {
                    let task = {
                        let guard = match receiver.lock() {
                            Ok(guard) => guard,
                            Err(_) => return,
                        };
                        guard.recv()
                    };
                    let Ok((left, right, reply)) = task else {
                        return;
                    };
                    let result = left
                        .matmul(&right)
                        .map(|tensor| MatmulOutput {
                            tensor,
                            device: ExecutionDevice::Cpu,
                        })
                        .map_err(|error: TensorError| error.to_string());
                    let _ = reply.send(result);
                })
                .map_err(|error| format!("could not start CPU worker: {error}"))?;
            cpu_threads.push(worker);
        }

        let (gpu_sender, gpu_receiver) = mpsc::sync_channel::<Task>(2);
        let (startup_sender, startup_receiver) = mpsc::sync_channel(1);
        let gpu_worker = thread::Builder::new()
            .name("skeai-opencl-gpu".into())
            .spawn(move || {
                let backend = match OpenClBackend::new() {
                    Ok(backend) => {
                        let _ = startup_sender.send(Ok(backend.device_name().to_owned()));
                        backend
                    }
                    Err(error) => {
                        let _ = startup_sender.send(Err(error));
                        return;
                    }
                };

                while let Ok((left, right, reply)) = gpu_receiver.recv() {
                    let result = backend
                        .matmul(&left, &right)
                        .map(|tensor| MatmulOutput {
                            tensor,
                            device: ExecutionDevice::Gpu,
                        });
                    let _ = reply.send(result);
                }
            })
            .map_err(|error| format!("could not start GPU worker: {error}"))?;

        let gpu_device_name = match startup_receiver.recv() {
            Ok(Ok(name)) => name,
            Ok(Err(error)) => {
                drop(gpu_sender);
                let _ = gpu_worker.join();
                drop(cpu_sender);
                for worker in cpu_threads {
                    let _ = worker.join();
                }
                return Err(format!("OpenCL GPU initialization failed: {error}"));
            }
            Err(_) => {
                drop(gpu_sender);
                let _ = gpu_worker.join();
                drop(cpu_sender);
                for worker in cpu_threads {
                    let _ = worker.join();
                }
                return Err("GPU worker stopped during initialization".into());
            }
        };

        Ok(Self {
            cpu_sender: Some(cpu_sender),
            gpu_sender: Some(gpu_sender),
            cpu_workers: cpu_threads,
            gpu_worker: Some(gpu_worker),
            gpu_device_name,
            gpu_min_flops,
        })
    }

    pub fn gpu_device_name(&self) -> &str {
        &self.gpu_device_name
    }

    pub fn gpu_min_flops(&self) -> u64 {
        self.gpu_min_flops
    }

    /// Queues an independent operation and returns immediately with a handle.
    pub fn submit_matmul(&self, left: Tensor, right: Tensor) -> Result<MatmulHandle, String> {
        if left.cols() != right.rows() {
            return Err(TensorError::MatMulDimensionMismatch {
                left_cols: left.cols(),
                right_rows: right.rows(),
            }
            .to_string());
        }

        let estimated_flops = estimated_matmul_flops(left.rows(), left.cols(), right.cols());
        let (reply, receiver) = mpsc::sync_channel(1);
        let task = (left, right, reply);

        if estimated_flops >= self.gpu_min_flops {
            self.gpu_sender
                .as_ref()
                .ok_or_else(|| "GPU worker is unavailable".to_string())?
                .try_send(task)
                .map_err(|error| match error {
                    mpsc::TrySendError::Full(_) => {
                        "GPU queue is full; wait for a completion before submitting more work"
                            .to_string()
                    },
                    mpsc::TrySendError::Disconnected(_) => {
                        "GPU worker queue is closed".to_string()
                    },
                })?;
        } else {
            self.cpu_sender
                .as_ref()
                .ok_or_else(|| "CPU worker queue is closed".to_string())?
                .try_send(task)
                .map_err(|error| match error {
                    mpsc::TrySendError::Full(_) => {
                        "CPU queue is full; wait for a completion before submitting more work"
                            .to_string()
                    },
                    mpsc::TrySendError::Disconnected(_) => {
                        "CPU worker queue is closed".to_string()
                    },
                })?;
        }

        Ok(MatmulHandle { receiver })
    }
}

impl Drop for HybridExecutor {
    fn drop(&mut self) {
        // Close queues before joining so workers can leave their receive loops.
        drop(self.cpu_sender.take());
        drop(self.gpu_sender.take());
        for worker in self.cpu_workers.drain(..) {
            let _ = worker.join();
        }
        if let Some(worker) = self.gpu_worker.take() {
            let _ = worker.join();
        }
    }
}

fn estimated_matmul_flops(rows: usize, inner: usize, cols: usize) -> u64 {
    (rows as u64)
        .saturating_mul(inner as u64)
        .saturating_mul(cols as u64)
        .saturating_mul(2)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn estimates_matrix_multiplication_work() {
        assert_eq!(estimated_matmul_flops(64, 64, 64), 524_288);
        assert_eq!(estimated_matmul_flops(256, 256, 256), 33_554_432);
    }

    #[test]
    fn saturates_on_overflow() {
        assert_eq!(
            estimated_matmul_flops(usize::MAX, usize::MAX, usize::MAX),
            u64::MAX
        );
    }
}
