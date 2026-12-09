//! Safe abstractions around [crate::cublas::result] for doing gemm and gemv.
#![allow(clippy::too_many_arguments)]

use super::{result, result::CublasError, sys};
use crate::driver::CudaStream;
#[cfg(not(feature = "no-std"))]
use crate::driver::{sys as driver_sys, DevicePtr};
use std::sync::Arc;
#[cfg(not(feature = "no-std"))]
use std::sync::Mutex;

mod asum;
mod gemm;
mod gemv;
mod grouped_gemm;

pub use asum::*;
pub use gemm::*;
pub use gemv::*;
pub use grouped_gemm::*;

/// Wrapper around [sys::cublasHandle_t]
///
/// 1. Create with [CudaBlas::new()]
/// 2. Execute gemm/gemv/gmm kernels with [Gemv], [Gemm] and [Gmm]. Both f32 and f64 are supported
///    for [Gemm] and [Gemv], f16 and bf16 are supported for [Gmm] if feature `half` is activated.
///
/// Note: This maintains a instance of [`Arc<CudaDevice>`], so will prevent the device
/// from being dropped.
#[derive(Debug)]
pub struct CudaBlas {
    pub(crate) handle: sys::cublasHandle_t,
    pub(crate) stream: Arc<CudaStream>,
    #[cfg(not(feature = "no-std"))]
    workspace: Mutex<WorkspaceBindings>,
}

#[cfg(not(feature = "no-std"))]
#[derive(Debug, Default)]
struct WorkspaceBindings {
    bytes: Option<usize>,
    allocations: Vec<(Arc<CudaStream>, usize, driver_sys::CUdeviceptr)>,
}

unsafe impl Send for CudaBlas {}
unsafe impl Sync for CudaBlas {}

impl CudaBlas {
    /// Creates a new cublas handle and sets the stream to the `device`'s stream.
    pub fn new(stream: Arc<CudaStream>) -> Result<Self, CublasError> {
        let ctx = stream.context();
        ctx.record_err(ctx.bind_to_thread());
        let handle = result::create_handle()?;
        unsafe { result::set_stream(handle, stream.cu_stream() as _) }?;
        let blas = Self {
            handle,
            stream,
            #[cfg(not(feature = "no-std"))]
            workspace: Mutex::default(),
        };
        Ok(blas)
    }

    /// Returns a reference to the underlying cublas handle.
    pub fn handle(&self) -> &sys::cublasHandle_t {
        &self.handle
    }

    /// Sets the handle's current to either the stream specified, or the device's default work
    /// stream.
    ///
    /// # Safety
    /// This is unsafe because you can end up scheduling multiple concurrent kernels that all
    /// write to the same memory address. If the handle uses managed workspace memory, follow
    /// the capture and lifetime requirements of `configure_owned_workspace`.
    ///
    /// If workspace installation fails, this attempts to restore the previous binding.
    /// If restoration also fails, the raw and Rust streams remain aligned, but the
    /// handle may use cuBLAS's default workspace. Reconfigure the owned workspace
    /// successfully before submitting more work or capturing on this handle.
    pub unsafe fn set_stream(&mut self, stream: Arc<CudaStream>) -> Result<(), CublasError> {
        #[cfg(not(feature = "no-std"))]
        let bytes = self
            .workspace
            .get_mut()
            .unwrap_or_else(|e| e.into_inner())
            .bytes;
        #[cfg(not(feature = "no-std"))]
        if bytes.is_some() {
            if self.stream.context() != stream.context() {
                return Err(CublasError(
                    sys::cublasStatus_t::CUBLAS_STATUS_INVALID_VALUE,
                ));
            }
            Self::workspace_stream_supported(&self.stream)?;
            if !Arc::ptr_eq(&self.stream, &stream) {
                Self::workspace_stream_supported(&stream)?;
            }
        }
        #[cfg(not(feature = "no-std"))]
        if let Some(bytes) = bytes {
            // cuBLAS resets the installed workspace whenever its stream changes.
            // Retain the old stream while the raw binding and workspace are updated.
            let previous = self.stream.clone();
            unsafe { result::set_stream(self.handle, stream.cu_stream() as _) }?;
            self.stream = stream;
            if let Err(install_error) = unsafe { self.configure_owned_workspace(bytes) } {
                // Change the Rust stream only after the corresponding raw call succeeds.
                unsafe { result::set_stream(self.handle, previous.cu_stream() as _) }?;
                self.stream = previous;
                unsafe { self.configure_owned_workspace(bytes) }?;
                return Err(install_error);
            }
            return Ok(());
        }

        unsafe { result::set_stream(self.handle, stream.cu_stream() as _) }?;
        self.stream = stream;
        Ok(())
    }

    #[cfg(not(feature = "no-std"))]
    fn workspace_stream_supported(stream: &CudaStream) -> Result<(), CublasError> {
        if stream.cu_stream() == (0x2 as _) {
            return Err(CublasError(
                sys::cublasStatus_t::CUBLAS_STATUS_NOT_SUPPORTED,
            ));
        }
        // A driver failure here is usually a deferred error the status query
        // reported; record it again so the next driver call still sees it.
        let status = stream.capture_status().map_err(|error| {
            stream.context().record_err::<()>(Err(error));
            CublasError(sys::cublasStatus_t::CUBLAS_STATUS_EXECUTION_FAILED)
        })?;
        if status != driver_sys::CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_NONE {
            return Err(CublasError(
                sys::cublasStatus_t::CUBLAS_STATUS_NOT_SUPPORTED,
            ));
        }
        Ok(())
    }

    /// Install scratch memory owned by this handle's stream before capture.
    ///
    /// # Safety
    /// Call outside concurrent handle use and stream capture. Every graph and raw
    /// submission that references the workspace must retain this exact stream
    /// for its usable lifetime and order all uses on it. A graph captured on a
    /// different stream does not retain this workspace by default.
    #[cfg(not(feature = "no-std"))]
    pub unsafe fn configure_owned_workspace(&self, bytes: usize) -> Result<(), CublasError> {
        if bytes == 0 {
            return Err(CublasError(
                sys::cublasStatus_t::CUBLAS_STATUS_INVALID_VALUE,
            ));
        }
        let mut state = self.workspace.lock().unwrap_or_else(|e| e.into_inner());
        Self::workspace_stream_supported(&self.stream)?;
        let install = |ptr| unsafe {
            sys::cublasSetWorkspace_v2(self.handle, ptr as *mut std::ffi::c_void, bytes).result()
        };
        if let Some((_, _, ptr)) = state
            .allocations
            .iter()
            .find(|(stream, size, _)| *size == bytes && Arc::ptr_eq(stream, &self.stream))
        {
            install(*ptr)?;
        } else {
            let buffer = self.stream.alloc_zeros::<u8>(bytes).map_err(|error| {
                // ALLOC_FAILED states an out-of-memory; any other driver
                // error (often a deferred one the allocation reported) is
                // recorded again so the next driver call still sees it.
                if error.0 != driver_sys::CUresult::CUDA_ERROR_OUT_OF_MEMORY {
                    self.stream.context().record_err::<()>(Err(error));
                }
                CublasError(sys::cublasStatus_t::CUBLAS_STATUS_ALLOC_FAILED)
            })?;
            let (ptr, guard) = buffer.device_ptr(&self.stream);
            install(ptr)?;
            drop(guard);
            self.stream.retain_blas_workspace(buffer);
            state.allocations.push((self.stream.clone(), bytes, ptr));
        }
        state.bytes = Some(bytes);
        Ok(())
    }

    /// Clear the managed rebind policy after a successful external workspace change.
    /// Addresses already captured by a graph remain owned by their streams.
    #[cfg(not(feature = "no-std"))]
    pub fn forget_owned_workspace_configuration(&self) {
        self.workspace
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .bytes = None;
    }

    /// Set the handle's pointer mode.
    /// ref: <https://docs.nvidia.com/cuda/cublas/#cublassetpointermode>
    ///
    /// Some cublas functions require the pointer mode to be set to `cublasPointerMode_t::CUBLAS_POINTER_MODE_DEVICE`
    /// when passing a device memory result buffer into the function, such as `cublas<t>asum()`.
    /// Otherwise the operation will panic with `SIGSEGV: invalid memory reference`,
    /// or one has to use a host memory reference, which has performance implications.
    pub fn set_pointer_mode(
        &self,
        pointer_mode: sys::cublasPointerMode_t,
    ) -> Result<(), CublasError> {
        unsafe {
            sys::cublasSetPointerMode_v2(self.handle, pointer_mode).result()?;
        }
        Ok(())
    }

    /// Get the handle's current pointer mode.
    /// ref: <https://docs.nvidia.com/cuda/cublas/#cublasgetpointermode>
    pub fn get_pointer_mode(&self) -> Result<sys::cublasPointerMode_t, CublasError> {
        unsafe {
            let mut mode = ::core::mem::MaybeUninit::uninit();
            sys::cublasGetPointerMode_v2(self.handle, mode.as_mut_ptr()).result()?;
            Ok(mode.assume_init())
        }
    }
}

impl Drop for CudaBlas {
    fn drop(&mut self) {
        let handle = std::mem::replace(&mut self.handle, std::ptr::null_mut());
        if !handle.is_null() {
            unsafe { result::destroy_handle(handle) }.unwrap();
        }
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::needless_range_loop)]

    use crate::driver::CudaContext;

    use super::*;

    #[test]
    fn cublas_pointer_mode() {
        let ctx = CudaContext::new(0).unwrap();
        let stream = ctx.default_stream();
        let blas = CudaBlas::new(stream.clone()).unwrap();
        assert_eq!(
            blas.get_pointer_mode().unwrap(),
            sys::cublasPointerMode_t::CUBLAS_POINTER_MODE_HOST,
            "The default pointer mode uses host pointers"
        );

        blas.set_pointer_mode(sys::cublasPointerMode_t::CUBLAS_POINTER_MODE_DEVICE)
            .unwrap();
        assert_eq!(
            blas.get_pointer_mode().unwrap(),
            sys::cublasPointerMode_t::CUBLAS_POINTER_MODE_DEVICE,
            "We have set the mode to use device pointers"
        );
    }
}
