//! Optional OpenCL matrix multiplication backend.
//!
//! The OpenCL loader is resolved at runtime, so the default CPU build does not
//! require an OpenCL SDK or a link-time OpenCL import library.

use crate::{Tensor, TensorError};
use libloading::Library;
use std::ffi::{c_char, c_void, CStr, CString};
use std::ptr;

type ClInt = i32;
type ClUint = u32;
type ClBitfield = u64;
type ClDeviceType = ClBitfield;
type ClPlatformId = *mut c_void;
type ClDeviceId = *mut c_void;
type ClContext = *mut c_void;
type ClCommandQueue = *mut c_void;
type ClProgram = *mut c_void;
type ClKernel = *mut c_void;
type ClMem = *mut c_void;

const CL_SUCCESS: ClInt = 0;
const CL_DEVICE_TYPE_GPU: ClDeviceType = 1 << 2;
const CL_DEVICE_NAME: ClUint = 0x102B;
const CL_MEM_READ_ONLY: ClBitfield = 1 << 2;
const CL_MEM_WRITE_ONLY: ClBitfield = 1 << 1;
const CL_TRUE: ClUint = 1;
const CL_PROGRAM_BUILD_LOG: ClUint = 0x1183;

type GetPlatformIds =
    unsafe extern "system" fn(ClUint, *mut ClPlatformId, *mut ClUint) -> ClInt;
type GetDeviceIds = unsafe extern "system" fn(
    ClPlatformId,
    ClDeviceType,
    ClUint,
    *mut ClDeviceId,
    *mut ClUint,
) -> ClInt;
type GetDeviceInfo =
    unsafe extern "system" fn(ClDeviceId, ClUint, usize, *mut c_void, *mut usize) -> ClInt;
type CreateContext = unsafe extern "system" fn(
    *const isize,
    ClUint,
    *const ClDeviceId,
    Option<unsafe extern "system" fn(*const c_char, *const c_void, usize, *mut c_void)>,
    *mut c_void,
    *mut ClInt,
) -> ClContext;
type CreateCommandQueue =
    unsafe extern "system" fn(ClContext, ClDeviceId, ClBitfield, *mut ClInt) -> ClCommandQueue;
type CreateProgramWithSource = unsafe extern "system" fn(
    ClContext,
    ClUint,
    *const *const c_char,
    *const usize,
    *mut ClInt,
) -> ClProgram;
type BuildProgram = unsafe extern "system" fn(
    ClProgram,
    ClUint,
    *const ClDeviceId,
    *const c_char,
    Option<unsafe extern "system" fn(ClProgram, *mut c_void)>,
    *mut c_void,
) -> ClInt;
type GetProgramBuildInfo = unsafe extern "system" fn(
    ClProgram,
    ClDeviceId,
    ClUint,
    usize,
    *mut c_void,
    *mut usize,
) -> ClInt;
type CreateKernel =
    unsafe extern "system" fn(ClProgram, *const c_char, *mut ClInt) -> ClKernel;
type CreateBuffer =
    unsafe extern "system" fn(ClContext, ClBitfield, usize, *mut c_void, *mut ClInt) -> ClMem;
type EnqueueWriteBuffer = unsafe extern "system" fn(
    ClCommandQueue,
    ClMem,
    ClUint,
    usize,
    usize,
    *const c_void,
    ClUint,
    *const c_void,
    *mut c_void,
) -> ClInt;
type SetKernelArg = unsafe extern "system" fn(ClKernel, ClUint, usize, *const c_void) -> ClInt;
type EnqueueNdRangeKernel = unsafe extern "system" fn(
    ClCommandQueue,
    ClKernel,
    ClUint,
    *const usize,
    *const usize,
    *const usize,
    ClUint,
    *const c_void,
    *mut c_void,
) -> ClInt;
type EnqueueReadBuffer = unsafe extern "system" fn(
    ClCommandQueue,
    ClMem,
    ClUint,
    usize,
    usize,
    *mut c_void,
    ClUint,
    *const c_void,
    *mut c_void,
) -> ClInt;
type Finish = unsafe extern "system" fn(ClCommandQueue) -> ClInt;
type ReleaseMemObject = unsafe extern "system" fn(ClMem) -> ClInt;
type ReleaseKernel = unsafe extern "system" fn(ClKernel) -> ClInt;
type ReleaseProgram = unsafe extern "system" fn(ClProgram) -> ClInt;
type ReleaseCommandQueue = unsafe extern "system" fn(ClCommandQueue) -> ClInt;
type ReleaseContext = unsafe extern "system" fn(ClContext) -> ClInt;

const MATMUL_KERNEL: &str = r#"
#pragma OPENCL EXTENSION cl_khr_fp64 : enable
__kernel void skeai_matmul(
    __global const double* a,
    __global const double* b,
    __global double* out,
    const uint rows,
    const uint inner_dim,
    const uint cols)
{
    const uint col = get_global_id(0);
    const uint row = get_global_id(1);
    if (row >= rows || col >= cols) return;

    double sum = 0.0;
    for (uint k = 0; k < inner_dim; ++k) {
        sum += a[row * inner_dim + k] * b[k * cols + col];
    }
    out[row * cols + col] = sum;
}
"#;

struct MemGuard {
    handle: ClMem,
    release: ReleaseMemObject,
}

impl Drop for MemGuard {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            unsafe { (self.release)(self.handle) };
        }
    }
}

/// A GPU backend that selects the first available OpenCL GPU device.
pub struct OpenClBackend {
    // Keep the dynamic library loaded for as long as any function pointer exists.
    _library: Library,
    device_name: String,
    context: ClContext,
    queue: ClCommandQueue,
    program: ClProgram,
    kernel: ClKernel,
    create_buffer: CreateBuffer,
    enqueue_write_buffer: EnqueueWriteBuffer,
    set_kernel_arg: SetKernelArg,
    enqueue_nd_range_kernel: EnqueueNdRangeKernel,
    enqueue_read_buffer: EnqueueReadBuffer,
    finish: Finish,
    release_mem_object: ReleaseMemObject,
    release_kernel: ReleaseKernel,
    release_program: ReleaseProgram,
    release_command_queue: ReleaseCommandQueue,
    release_context: ReleaseContext,
}

impl OpenClBackend {
    /// Loads the system OpenCL runtime and initializes the first GPU device.
    pub fn new() -> Result<Self, String> {
        #[cfg(target_os = "windows")]
        let library = unsafe { Library::new("OpenCL.dll") };
        #[cfg(not(target_os = "windows"))]
        let library = unsafe { Library::new("libOpenCL.so.1") };
        let library = library.map_err(|e| format!("could not load OpenCL runtime: {e}"))?;

        macro_rules! load {
            ($name:literal, $ty:ty) => {
                unsafe {
                    *library
                        .get::<$ty>(concat!($name, "\0").as_bytes())
                        .map_err(|e| format!("missing OpenCL symbol {}: {e}", $name))?
                }
            };
        }

        let get_platform_ids: GetPlatformIds = load!("clGetPlatformIDs", GetPlatformIds);
        let get_device_ids: GetDeviceIds = load!("clGetDeviceIDs", GetDeviceIds);
        let get_device_info: GetDeviceInfo = load!("clGetDeviceInfo", GetDeviceInfo);
        let create_context: CreateContext = load!("clCreateContext", CreateContext);
        let create_command_queue: CreateCommandQueue =
            load!("clCreateCommandQueue", CreateCommandQueue);
        let create_program_with_source: CreateProgramWithSource =
            load!("clCreateProgramWithSource", CreateProgramWithSource);
        let build_program: BuildProgram = load!("clBuildProgram", BuildProgram);
        let get_program_build_info: GetProgramBuildInfo =
            load!("clGetProgramBuildInfo", GetProgramBuildInfo);
        let create_kernel: CreateKernel = load!("clCreateKernel", CreateKernel);
        let create_buffer: CreateBuffer = load!("clCreateBuffer", CreateBuffer);
        let enqueue_write_buffer: EnqueueWriteBuffer = load!("clEnqueueWriteBuffer", EnqueueWriteBuffer);
        let set_kernel_arg: SetKernelArg = load!("clSetKernelArg", SetKernelArg);
        let enqueue_nd_range_kernel: EnqueueNdRangeKernel =
            load!("clEnqueueNDRangeKernel", EnqueueNdRangeKernel);
        let enqueue_read_buffer: EnqueueReadBuffer = load!("clEnqueueReadBuffer", EnqueueReadBuffer);
        let finish: Finish = load!("clFinish", Finish);
        let release_mem_object: ReleaseMemObject = load!("clReleaseMemObject", ReleaseMemObject);
        let release_kernel: ReleaseKernel = load!("clReleaseKernel", ReleaseKernel);
        let release_program: ReleaseProgram = load!("clReleaseProgram", ReleaseProgram);
        let release_command_queue: ReleaseCommandQueue =
            load!("clReleaseCommandQueue", ReleaseCommandQueue);
        let release_context: ReleaseContext = load!("clReleaseContext", ReleaseContext);

        let mut platform_count = 0;
        check(
            unsafe { get_platform_ids(0, ptr::null_mut(), &mut platform_count) },
            "enumerate OpenCL platforms",
        )?;
        if platform_count == 0 {
            return Err("no OpenCL platforms were found".into());
        }

        let mut platforms = vec![ptr::null_mut(); platform_count as usize];
        check(
            unsafe {
                get_platform_ids(platform_count, platforms.as_mut_ptr(), ptr::null_mut())
            },
            "read OpenCL platforms",
        )?;

        let mut selected = None;
        for platform in platforms {
            let mut count = 0;
            let status = unsafe {
                get_device_ids(platform, CL_DEVICE_TYPE_GPU, 0, ptr::null_mut(), &mut count)
            };
            if status != CL_SUCCESS || count == 0 {
                continue;
            }
            let mut devices = vec![ptr::null_mut(); count as usize];
            check(
                unsafe {
                    get_device_ids(
                        platform,
                        CL_DEVICE_TYPE_GPU,
                        count,
                        devices.as_mut_ptr(),
                        ptr::null_mut(),
                    )
                },
                "enumerate OpenCL GPU devices",
            )?;
            selected = devices.first().copied().map(|device| (platform, device));
            if selected.is_some() {
                break;
            }
        }

        let (_platform, device) =
            selected.ok_or_else(|| "no OpenCL GPU device was found".to_string())?;

        let mut name_bytes = vec![0u8; 256];
        check(
            unsafe {
                get_device_info(
                    device,
                    CL_DEVICE_NAME,
                    name_bytes.len(),
                    name_bytes.as_mut_ptr().cast(),
                    ptr::null_mut(),
                )
            },
            "read OpenCL device name",
        )?;
        let device_name = unsafe { CStr::from_ptr(name_bytes.as_ptr().cast()) }
            .to_string_lossy()
            .trim()
            .to_owned();

        let mut status = 0;
        let context = unsafe {
            create_context(
                ptr::null(),
                1,
                &device,
                None,
                ptr::null_mut(),
                &mut status,
            )
        };
        check_handle(status, context, "create OpenCL context")?;

        let queue = unsafe { create_command_queue(context, device, 0, &mut status) };
        check_handle(status, queue, "create OpenCL command queue")?;

        let source = CString::new(MATMUL_KERNEL).expect("kernel source has no interior NUL");
        let source_ptr = source.as_ptr();
        let source_len = MATMUL_KERNEL.len();
        let program = unsafe {
            create_program_with_source(context, 1, &source_ptr, &source_len, &mut status)
        };
        check_handle(status, program, "create OpenCL program")?;

        let build_status = unsafe {
            build_program(
                program,
                1,
                &device,
                ptr::null(),
                None,
                ptr::null_mut(),
            )
        };
        if build_status != CL_SUCCESS {
            let mut log_size = 0;
            unsafe {
                get_program_build_info(
                    program,
                    device,
                    CL_PROGRAM_BUILD_LOG,
                    0,
                    ptr::null_mut(),
                    &mut log_size,
                )
            };
            let mut log = vec![0u8; log_size.max(1)];
            unsafe {
                get_program_build_info(
                    program,
                    device,
                    CL_PROGRAM_BUILD_LOG,
                    log.len(),
                    log.as_mut_ptr().cast(),
                    ptr::null_mut(),
                )
            };
            let log = String::from_utf8_lossy(&log)
                .trim_end_matches('\0')
                .to_owned();
            unsafe {
                release_program(program);
                release_command_queue(queue);
                release_context(context);
            }
            return Err(format!("OpenCL kernel build failed ({build_status}): {log}"));
        }

        let kernel_name = CString::new("skeai_matmul").unwrap();
        let kernel = unsafe { create_kernel(program, kernel_name.as_ptr(), &mut status) };
        if status != CL_SUCCESS || kernel.is_null() {
            unsafe {
                release_program(program);
                release_command_queue(queue);
                release_context(context);
            }
            return Err(format!("create OpenCL kernel failed ({status})"));
        }

        Ok(Self {
            _library: library,
            device_name,
            context,
            queue,
            program,
            kernel,
            create_buffer,
            enqueue_write_buffer,
            set_kernel_arg,
            enqueue_nd_range_kernel,
            enqueue_read_buffer,
            finish,
            release_mem_object,
            release_kernel,
            release_program,
            release_command_queue,
            release_context,
        })
    }

    pub fn device_name(&self) -> &str {
        &self.device_name
    }

    /// Multiplies two row-major f64 tensors on the selected OpenCL GPU.
    pub fn matmul(&self, left: &Tensor, right: &Tensor) -> Result<Tensor, String> {
        if left.cols() != right.rows() {
            return Err(TensorError::MatMulDimensionMismatch {
                left_cols: left.cols(),
                right_rows: right.rows(),
            }
            .to_string());
        }

        let rows = to_cl_uint(left.rows(), "row count")?;
        let inner_dim = to_cl_uint(left.cols(), "inner dimension")?;
        let cols = to_cl_uint(right.cols(), "column count")?;

        let output_len = left
            .rows()
            .checked_mul(right.cols())
            .ok_or_else(|| "output matrix size overflow".to_string())?;

        if output_len == 0 || left.cols() == 0 {
            return Tensor::zeros(left.rows(), right.cols())
                .map_err(|e| format!("construct empty result tensor: {e}"));
        }

        let a_bytes = left
            .as_slice()
            .len()
            .checked_mul(std::mem::size_of::<f64>())
            .ok_or_else(|| "left matrix byte size overflow".to_string())?;
        let b_bytes = right
            .as_slice()
            .len()
            .checked_mul(std::mem::size_of::<f64>())
            .ok_or_else(|| "right matrix byte size overflow".to_string())?;
        let output_bytes = output_len
            .checked_mul(std::mem::size_of::<f64>())
            .ok_or_else(|| "output matrix byte size overflow".to_string())?;

        let a = self.create_mem(CL_MEM_READ_ONLY, a_bytes)?;
        let b = self.create_mem(CL_MEM_READ_ONLY, b_bytes)?;
        let output = self.create_mem(CL_MEM_WRITE_ONLY, output_bytes)?;

        check(
            unsafe {
                (self.enqueue_write_buffer)(
                    self.queue,
                    a.handle,
                    CL_TRUE,
                    0,
                    a_bytes,
                    left.as_slice().as_ptr().cast(),
                    0,
                    ptr::null(),
                    ptr::null_mut(),
                )
            },
            "upload left matrix",
        )?;
        check(
            unsafe {
                (self.enqueue_write_buffer)(
                    self.queue,
                    b.handle,
                    CL_TRUE,
                    0,
                    b_bytes,
                    right.as_slice().as_ptr().cast(),
                    0,
                    ptr::null(),
                    ptr::null_mut(),
                )
            },
            "upload right matrix",
        )?;

        let args = [
            (&a.handle as *const ClMem).cast::<c_void>(),
            (&b.handle as *const ClMem).cast::<c_void>(),
            (&output.handle as *const ClMem).cast::<c_void>(),
            (&rows as *const ClUint).cast::<c_void>(),
            (&inner_dim as *const ClUint).cast::<c_void>(),
            (&cols as *const ClUint).cast::<c_void>(),
        ];
        for (index, arg) in args.iter().enumerate() {
            check(
                unsafe {
                    (self.set_kernel_arg)(
                        self.kernel,
                        index as ClUint,
                        if index < 3 {
                            std::mem::size_of::<ClMem>()
                        } else {
                            std::mem::size_of::<ClUint>()
                        },
                        *arg,
                    )
                },
                "set OpenCL kernel argument",
            )?;
        }

        let global = [right.cols(), left.rows()];
        check(
            unsafe {
                (self.enqueue_nd_range_kernel)(
                    self.queue,
                    self.kernel,
                    2,
                    ptr::null(),
                    global.as_ptr(),
                    ptr::null(),
                    0,
                    ptr::null(),
                    ptr::null_mut(),
                )
            },
            "execute OpenCL matrix multiplication",
        )?;

        let mut result = vec![0.0; output_len];
        check(
            unsafe {
                (self.enqueue_read_buffer)(
                    self.queue,
                    output.handle,
                    CL_TRUE,
                    0,
                    output_bytes,
                    result.as_mut_ptr().cast(),
                    0,
                    ptr::null(),
                    ptr::null_mut(),
                )
            },
            "download result matrix",
        )?;
        check(unsafe { (self.finish)(self.queue) }, "finish OpenCL queue")?;

        Tensor::from_vec(left.rows(), right.cols(), result)
            .map_err(|e| format!("construct result tensor: {e}"))
    }

    fn create_mem(&self, flags: ClBitfield, size: usize) -> Result<MemGuard, String> {
        if size == 0 {
            return Err("OpenCL does not accept zero-sized matrix buffers".into());
        }
        let mut status = 0;
        let handle = unsafe {
            (self.create_buffer)(self.context, flags, size, ptr::null_mut(), &mut status)
        };
        check_handle(status, handle, "create OpenCL buffer")?;
        Ok(MemGuard {
            handle,
            release: self.release_mem_object,
        })
    }
}

impl Drop for OpenClBackend {
    fn drop(&mut self) {
        unsafe {
            (self.release_kernel)(self.kernel);
            (self.release_program)(self.program);
            (self.release_command_queue)(self.queue);
            (self.release_context)(self.context);
        }
    }
}

fn check(status: ClInt, operation: &str) -> Result<(), String> {
    if status == CL_SUCCESS {
        Ok(())
    } else {
        Err(format!("{operation} failed with OpenCL error {status}"))
    }
}

fn check_handle<T>(status: ClInt, handle: T, operation: &str) -> Result<T, String>
where
    T: Copy + PartialEq + From<*mut c_void>,
{
    if status == CL_SUCCESS && handle != T::from(ptr::null_mut()) {
        Ok(handle)
    } else {
        Err(format!("{operation} failed with OpenCL error {status}"))
    }
}

fn to_cl_uint(value: usize, label: &str) -> Result<ClUint, String> {
    ClUint::try_from(value).map_err(|_| format!("{label} exceeds OpenCL uint range"))
}

