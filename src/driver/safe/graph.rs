use std::sync::Arc;
#[cfg(not(feature = "no-std"))]
use std::vec::Vec;

use crate::driver::{result, sys};

use super::{CudaStream, DriverError};

/// Represents a replay-able Cuda Graph. Create with [CudaStream::begin_capture()] and [CudaStream::end_capture()].
///
/// Once created you can replay with [CudaGraph::launch()].
///
/// # On Thread safety
///
/// This object is **NOT** thread safe.
///
/// From official docs:
///
/// > Graph objects (cudaGraph_t, CUgraph) are not internally synchronized and must not be accessed concurrently from multiple threads. API calls accessing the same graph object must be serialized externally.
/// >
/// > Note that this includes APIs which may appear to be read-only, such as cudaGraphClone() (cuGraphClone()) and cudaGraphInstantiate() (cuGraphInstantiate()). No API or pair of APIs is guaranteed to be safe to call on the same graph object from two different threads without serialization.
///
/// <https://docs.nvidia.com/cuda/cuda-driver-api/graphs-thread-safety.html#graphs-thread-safety>
pub struct CudaGraph {
    cu_graph: sys::CUgraph,
    cu_graph_exec: sys::CUgraphExec,
    stream: Arc<CudaStream>,
    #[cfg(all(feature = "cublas", not(feature = "no-std")))]
    workspace: Option<super::workspace_graph::JoinedWorkspaces>,
    /// Memory the captured work allocated, in a context without `cuMemAllocAsync`, which
    /// would have recorded it as memory nodes. Every launch uses it.
    #[cfg(not(feature = "no-std"))]
    captured_blocks: Vec<sys::CUdeviceptr>,
}

impl Drop for CudaGraph {
    fn drop(&mut self) {
        let ctx = &self.stream.ctx;

        let cu_graph_exec = std::mem::replace(&mut self.cu_graph_exec, std::ptr::null_mut());
        if !cu_graph_exec.is_null() {
            ctx.record_err(unsafe { result::graph::exec_destroy(cu_graph_exec) });
        }

        let cu_graph = std::mem::replace(&mut self.cu_graph, std::ptr::null_mut());
        if !cu_graph.is_null() {
            ctx.record_err(unsafe { result::graph::destroy(cu_graph) });
        }

        // Later work on the stream runs after the launches that used them.
        #[cfg(not(feature = "no-std"))]
        for address in std::mem::take(&mut self.captured_blocks) {
            self.stream.recycle(address);
        }
    }
}

impl CudaStream {
    /// See [cuda docs](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__STREAM.html#group__CUDA__STREAM_1g767167da0bbf07157dc20b6c258a2143)
    pub fn begin_capture(&self, mode: sys::CUstreamCaptureMode) -> Result<(), DriverError> {
        self.ctx.bind_to_thread()?;
        #[cfg(all(feature = "cublas", not(feature = "no-std")))]
        let _submission = self.lock_blas_submission();
        unsafe { result::stream::begin_capture(self.cu_stream, mode) }?;
        #[cfg(all(feature = "cublas", not(feature = "no-std")))]
        if let Err(error) = super::workspace_graph::register(self) {
            if let Ok(graph) = unsafe { result::stream::end_capture(self.cu_stream) } {
                if !graph.is_null() {
                    self.ctx
                        .record_err(unsafe { result::graph::destroy(graph) });
                }
            }
            return Err(error);
        }
        #[cfg(not(feature = "no-std"))]
        self.begin_captured_blocks();
        Ok(())
    }

    /// See [cuda docs](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__STREAM.html#group__CUDA__STREAM_1g03dab8b2ba76b00718955177a929970c)
    ///
    /// `flags` is passed to [cuGraphInstantiate](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__GRAPH.html#group__CUDA__GRAPH_1gb53b435e178cccfa37ac87285d2c3fa1)
    /// Pass `sys::CUgraphInstantiate_flags(0)` for default behavior, or combine flags with `|`.
    ///
    /// The capture ends even when the context holds a deferred error (frees
    /// inside a broken capture record `CUDA_ERROR_STREAM_CAPTURE_INVALIDATED`).
    /// When ending fails, that error is returned; a deferred capture error is
    /// dropped with it and any other deferred error is recorded again. When
    /// ending succeeds, a deferred error is recorded again for the next call.
    pub fn end_capture(
        self: &Arc<Self>,
        flags: sys::CUgraphInstantiate_flags,
    ) -> Result<Option<CudaGraph>, DriverError> {
        let deferred = self.ctx.check_err().err();
        #[cfg_attr(feature = "no-std", allow(unused_mut))]
        let mut ended = self.end_bound_capture(flags);
        #[cfg(not(feature = "no-std"))]
        {
            let captured_blocks = self.end_captured_blocks();
            if let Ok(Some(graph)) = &mut ended {
                graph.captured_blocks = captured_blocks;
            } else {
                for address in captured_blocks {
                    self.recycle(address);
                }
            }
        }
        if let Some(earlier) = deferred {
            if ended.is_ok() || !is_capture_error(earlier) {
                self.ctx.record_err::<()>(Err(earlier));
            }
        }
        ended
    }

    fn end_bound_capture(
        self: &Arc<Self>,
        flags: sys::CUgraphInstantiate_flags,
    ) -> Result<Option<CudaGraph>, DriverError> {
        self.ctx.bind_to_thread_unchecked()?;
        #[cfg(all(feature = "cublas", not(feature = "no-std")))]
        let (cu_graph, owners) = super::workspace_graph::finish(self)?;
        #[cfg(not(all(feature = "cublas", not(feature = "no-std"))))]
        let cu_graph = unsafe { result::stream::end_capture(self.cu_stream) }?;
        if cu_graph.is_null() {
            return Ok(None);
        }
        #[cfg(all(feature = "cublas", not(feature = "no-std")))]
        let workspace = match super::workspace_graph::JoinedWorkspaces::new(self, owners) {
            Ok(workspace) => workspace,
            Err(error) => {
                self.ctx
                    .record_err(unsafe { result::graph::destroy(cu_graph) });
                return Err(error);
            }
        };
        let cu_graph_exec = match unsafe { result::graph::instantiate(cu_graph, flags) } {
            Ok(exec) => exec,
            Err(error) => {
                self.ctx
                    .record_err(unsafe { result::graph::destroy(cu_graph) });
                return Err(error);
            }
        };
        Ok(Some(CudaGraph {
            cu_graph,
            cu_graph_exec,
            stream: self.clone(),
            #[cfg(all(feature = "cublas", not(feature = "no-std")))]
            workspace,
            #[cfg(not(feature = "no-std"))]
            captured_blocks: Vec::new(),
        }))
    }

    /// See [cuda docs](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__STREAM.html#group__CUDA__STREAM_1g37823c49206e3704ae23c7ad78560bca)
    pub fn capture_status(&self) -> Result<sys::CUstreamCaptureStatus, DriverError> {
        self.ctx.bind_to_thread()?;
        unsafe { result::stream::is_capturing(self.cu_stream) }
    }
}

/// Errors that belong to a stream capture rather than to the context.
fn is_capture_error(error: DriverError) -> bool {
    use sys::CUresult as Code;
    matches!(
        error.0,
        Code::CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED
            | Code::CUDA_ERROR_STREAM_CAPTURE_INVALIDATED
            | Code::CUDA_ERROR_STREAM_CAPTURE_MERGE
            | Code::CUDA_ERROR_STREAM_CAPTURE_UNMATCHED
            | Code::CUDA_ERROR_STREAM_CAPTURE_UNJOINED
            | Code::CUDA_ERROR_STREAM_CAPTURE_ISOLATION
            | Code::CUDA_ERROR_STREAM_CAPTURE_IMPLICIT
            | Code::CUDA_ERROR_CAPTURED_EVENT
            | Code::CUDA_ERROR_STREAM_CAPTURE_WRONG_THREAD
    )
}

impl CudaGraph {
    /// Update this executable graph from a capture on the same stream.
    /// An incompatible topology leaves the original executable intact.
    /// Previous launches complete before their workspace ownership is released.
    pub fn update(&mut self, mut replacement: Self) -> Result<(), DriverError> {
        if !Arc::ptr_eq(&self.stream, &replacement.stream) {
            return Err(DriverError(sys::CUresult::CUDA_ERROR_INVALID_VALUE));
        }
        self.stream.synchronize()?;

        use sys::CUgraphExecUpdateResult::CU_GRAPH_EXEC_UPDATE_SUCCESS;
        #[cfg(any(
            feature = "cuda-11040",
            feature = "cuda-11050",
            feature = "cuda-11060",
            feature = "cuda-11070",
            feature = "cuda-11080"
        ))]
        let update_result = {
            let mut result = CU_GRAPH_EXEC_UPDATE_SUCCESS;
            let mut error_node = core::ptr::null_mut();
            // Both graphs are live and bound to the current stream's context.
            unsafe {
                sys::cuGraphExecUpdate(
                    self.cu_graph_exec,
                    replacement.cu_graph,
                    &mut error_node,
                    &mut result,
                )
            }
            .result()?;
            result
        };
        #[cfg(not(any(
            feature = "cuda-11040",
            feature = "cuda-11050",
            feature = "cuda-11060",
            feature = "cuda-11070",
            feature = "cuda-11080"
        )))]
        let update_result = {
            let mut info = sys::CUgraphExecUpdateResultInfo {
                result: CU_GRAPH_EXEC_UPDATE_SUCCESS,
                errorNode: core::ptr::null_mut(),
                errorFromNode: core::ptr::null_mut(),
            };
            // Both graphs are live and bound to the current stream's context.
            unsafe {
                sys::cuGraphExecUpdate_v2(self.cu_graph_exec, replacement.cu_graph, &mut info)
            }
            .result()?;
            info.result
        };
        if update_result != CU_GRAPH_EXEC_UPDATE_SUCCESS {
            return Err(DriverError(
                sys::CUresult::CUDA_ERROR_GRAPH_EXEC_UPDATE_FAILURE,
            ));
        }

        core::mem::swap(&mut self.cu_graph, &mut replacement.cu_graph);
        #[cfg(all(feature = "cublas", not(feature = "no-std")))]
        core::mem::swap(&mut self.workspace, &mut replacement.workspace);
        #[cfg(not(feature = "no-std"))]
        core::mem::swap(&mut self.captured_blocks, &mut replacement.captured_blocks);
        Ok(())
    }

    /// See [cuda docs](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__GRAPH.html#group__CUDA__GRAPH_1g6b2dceb3901e71a390d2bd8b0491e471)
    ///
    /// With the `cublas` feature, launching into a stream that is itself
    /// capturing (while a typed capture is registered), or into a graph whose
    /// joined workspace streams are capturing, returns
    /// `CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED` instead of recording the
    /// launch: a nested launch would not carry the workspace ownership of
    /// this graph into the outer capture.
    pub fn launch(&self) -> Result<(), DriverError> {
        self.stream.ctx.bind_to_thread()?;
        #[cfg(all(feature = "cublas", not(feature = "no-std")))]
        {
            if let Some(workspace) = &self.workspace {
                return workspace.launch(self.cu_graph_exec);
            }
            self.stream.with_blas_submission(|| {
                self.stream.check_blas_replay()?;
                super::workspace_graph::reject_captured_launch(&self.stream)?;
                unsafe { result::graph::launch(self.cu_graph_exec, self.stream.cu_stream) }
            })
        }
        #[cfg(not(all(feature = "cublas", not(feature = "no-std"))))]
        unsafe {
            result::graph::launch(self.cu_graph_exec, self.stream.cu_stream)
        }
    }

    /// Pre-uploads the graph's resources to the device so that the
    /// first [CudaGraph::launch()] does not incur setup overhead.
    ///
    /// See [cuda docs](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__GRAPH.html#group__CUDA__GRAPH_1gdb81438b083d42a26693f6f2bce150cd)
    pub fn upload(&self) -> Result<(), DriverError> {
        self.stream.ctx.bind_to_thread()?;
        unsafe { result::graph::upload(self.cu_graph_exec, self.stream.cu_stream) }
    }

    /// Get the underlying [sys::CUgraph].
    ///
    /// # Safety
    /// While this function is marked as safe, actually using the
    /// returned object is unsafe.
    ///
    /// **You must not destroy the graph**, as it is still
    /// owned by the [CudaGraph].
    pub fn cu_graph(&self) -> sys::CUgraph {
        self.cu_graph
    }

    /// Get the underlying [sys::CUgraphExec].
    ///
    /// # Safety
    /// While this function is marked as safe, actually using the
    /// returned object is unsafe.
    ///
    /// **You must not destroy the graph exec**, as it is still
    /// owned by the [CudaGraph].
    pub fn cu_graph_exec(&self) -> sys::CUgraphExec {
        self.cu_graph_exec
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::driver::{sys::CUgraphInstantiate_flags as Flags, CudaContext};

    #[test]
    fn test_end_capture_flags() {
        let ctx = CudaContext::new(0).unwrap();
        // All accesses use one stream; avoid waits on events recorded outside capture.
        unsafe { ctx.disable_event_tracking() };
        let stream = ctx.new_stream().unwrap();
        let flags = [
            Flags(0),
            Flags::CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH,
            #[cfg(not(any(
                feature = "cuda-11040",
                feature = "cuda-11050",
                feature = "cuda-11060"
            )))]
            {
                Flags::CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH
                    | Flags::CUDA_GRAPH_INSTANTIATE_FLAG_USE_NODE_PRIORITY
            },
        ];
        for flags in flags {
            let mut data = stream.clone_htod(&[1u32; 4]).unwrap();
            stream.synchronize().unwrap();
            stream
                .begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)
                .unwrap();
            stream.memset_zeros(&mut data).unwrap();
            let graph = stream.end_capture(flags).unwrap().unwrap();

            graph.launch().unwrap();
            assert_eq!(stream.clone_dtoh(&data).unwrap(), [0; 4]);
            stream.memcpy_htod(&[2u32; 4], &mut data).unwrap();
            graph.launch().unwrap();
            assert_eq!(stream.clone_dtoh(&data).unwrap(), [0; 4]);
        }
    }

    /// A free inside a broken capture records CAPTURE_INVALIDATED on the
    /// context. Ending the capture must still end it, drop that error, and
    /// leave the stream usable for eager work and a new capture.
    #[test]
    fn test_broken_capture_ends_despite_deferred_error() {
        let ctx = CudaContext::new(0).unwrap();
        unsafe { ctx.disable_event_tracking() };
        let stream = ctx.new_stream().unwrap();
        let mut data = stream.clone_htod(&[1u32; 4]).unwrap();
        let doomed = stream.clone_htod(&[3u32; 4]).unwrap();
        stream.synchronize().unwrap();

        stream
            .begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)
            .unwrap();
        // Synchronizing a capturing stream is not allowed and invalidates it.
        assert!(stream.synchronize().is_err());
        drop(doomed);
        assert!(matches!(
            stream.end_capture(Flags(0)),
            Err(DriverError(
                sys::CUresult::CUDA_ERROR_STREAM_CAPTURE_INVALIDATED
            ))
        ));
        assert_eq!(
            stream.capture_status().unwrap(),
            sys::CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_NONE
        );
        ctx.check_err().unwrap();

        stream.memset_zeros(&mut data).unwrap();
        assert_eq!(stream.clone_dtoh(&data).unwrap(), [0; 4]);

        stream
            .begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)
            .unwrap();
        stream.memcpy_htod(&[5u32; 4], &mut data).unwrap();
        let graph = stream.end_capture(Flags(0)).unwrap().unwrap();
        graph.launch().unwrap();
        assert_eq!(stream.clone_dtoh(&data).unwrap(), [5; 4]);
    }

    /// A deferred error that is not the capture's own survives a capture that
    /// ends normally.
    #[test]
    fn test_successful_capture_keeps_deferred_error() {
        let ctx = CudaContext::new(0).unwrap();
        unsafe { ctx.disable_event_tracking() };
        let stream = ctx.new_stream().unwrap();
        let mut data = stream.clone_htod(&[1u32; 4]).unwrap();
        stream.synchronize().unwrap();
        stream
            .begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)
            .unwrap();
        stream.memset_zeros(&mut data).unwrap();
        let deferred = DriverError(sys::CUresult::CUDA_ERROR_STREAM_CAPTURE_INVALIDATED);
        ctx.record_err::<()>(Err(deferred));
        let graph = stream.end_capture(Flags(0)).unwrap();
        assert!(graph.is_some());
        assert_eq!(ctx.check_err(), Err(deferred));
    }

    #[test]
    #[cfg(not(any(
        feature = "cuda-11040",
        feature = "cuda-11050",
        feature = "cuda-11060",
        feature = "cuda-11070",
        feature = "cuda-11080"
    )))]
    fn test_end_capture_invalid_flags() {
        let ctx = CudaContext::new(0).unwrap();
        let stream = ctx.new_stream().unwrap();
        stream
            .begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)
            .unwrap();
        let flags = Flags::CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH
            | Flags::CUDA_GRAPH_INSTANTIATE_FLAG_DEVICE_LAUNCH;
        assert!(matches!(
            stream.end_capture(flags),
            Err(DriverError(sys::CUresult::CUDA_ERROR_INVALID_VALUE))
        ));

        stream
            .begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)
            .unwrap();
        let graph = stream.end_capture(Flags(0)).unwrap().unwrap();
        graph.launch().unwrap();
        stream.synchronize().unwrap();
    }
}
