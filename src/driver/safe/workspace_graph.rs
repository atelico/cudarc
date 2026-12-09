//! Tracks typed graph capture dependencies on stream-owned cuBLAS workspaces.
use super::{CudaEvent, CudaStream, DriverError};
use crate::driver::{result, sys};
use std::collections::BTreeMap;
use std::ptr::null_mut;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

type Owners = BTreeMap<usize, Arc<CudaStream>>;
static ACTIVE_CAPTURES: AtomicUsize = AtomicUsize::new(0);
static CAPTURES: Mutex<BTreeMap<u64, Arc<Capture>>> = Mutex::new(BTreeMap::new());

struct Capture {
    origin: usize,
    owners: Mutex<Option<Owners>>,
}

fn address(stream: &CudaStream) -> usize {
    stream as *const CudaStream as usize
}

fn invalid_capture() -> DriverError {
    DriverError(sys::CUresult::CUDA_ERROR_STREAM_CAPTURE_INVALIDATED)
}

fn capture_id(stream: &CudaStream) -> Result<Option<u64>, DriverError> {
    // A status query must neither consume nor fail on a deferred error: callers
    // use it to decide whether a registration can be retired.
    stream.context().bind_to_thread_unchecked()?;
    let mut status = sys::CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_NONE;
    let mut id = 0;
    #[cfg(any(
        feature = "cuda-13000",
        feature = "cuda-13010",
        feature = "cuda-13020",
        feature = "cuda-13030",
        feature = "cuda-13040"
    ))]
    unsafe {
        sys::cuStreamGetCaptureInfo_v3(
            stream.cu_stream(),
            &mut status,
            &mut id,
            null_mut(),
            null_mut(),
            null_mut(),
            null_mut(),
        )
        .result()?;
    }
    #[cfg(not(any(
        feature = "cuda-13000",
        feature = "cuda-13010",
        feature = "cuda-13020",
        feature = "cuda-13030",
        feature = "cuda-13040"
    )))]
    unsafe {
        sys::cuStreamGetCaptureInfo_v2(
            stream.cu_stream(),
            &mut status,
            &mut id,
            null_mut(),
            null_mut(),
            null_mut(),
        )
        .result()?;
    }
    match status {
        sys::CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_ACTIVE => Ok(Some(id)),
        sys::CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_NONE => Ok(None),
        _ => Err(invalid_capture()),
    }
}

pub(super) fn reject_captured_launch(stream: &CudaStream) -> Result<(), DriverError> {
    if ACTIVE_CAPTURES.load(Ordering::Acquire) != 0 && capture_id(stream)?.is_some() {
        return Err(DriverError(
            sys::CUresult::CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED,
        ));
    }
    Ok(())
}

pub(super) fn register(stream: &CudaStream) -> Result<(), DriverError> {
    let id = capture_id(stream)?.ok_or_else(invalid_capture)?;
    let mut current = stream
        .blas_capture
        .lock()
        .unwrap_or_else(|err| err.into_inner());
    let mut captures = CAPTURES.lock().unwrap_or_else(|err| err.into_inner());
    if current.is_some() || captures.contains_key(&id) {
        return Err(invalid_capture());
    }
    captures.insert(
        id,
        Arc::new(Capture {
            origin: address(stream),
            owners: Mutex::new(Some(Owners::new())),
        }),
    );
    *current = Some(id);
    ACTIVE_CAPTURES.fetch_add(1, Ordering::Release);
    Ok(())
}

pub(super) fn retire(id: u64) {
    let capture = CAPTURES
        .lock()
        .unwrap_or_else(|err| err.into_inner())
        .remove(&id);
    if capture.is_some() {
        ACTIVE_CAPTURES.fetch_sub(1, Ordering::Release);
    }
    // Last stream owners may also retire their own registrations during drop.
    drop(capture);
}

pub(super) fn abandon(id: u64) {
    let capture = CAPTURES
        .lock()
        .unwrap_or_else(|err| err.into_inner())
        .remove(&id);
    if let Some(capture) = capture {
        let owners = capture
            .owners
            .lock()
            .unwrap_or_else(|err| err.into_inner())
            .take();
        if let Some(owners) = owners {
            for owner in owners.into_values() {
                owner.fail_blas_replay();
                // An abandoned capture has no completed ownership transfer.
                // Keep addresses alive until process teardown.
                std::mem::forget(owner);
            }
        }
        ACTIVE_CAPTURES.fetch_sub(1, Ordering::Release);
    }
}

/// Destroys a graph ended for a capture that cannot be returned.
fn destroy_ended(stream: &CudaStream, graph: Result<sys::CUgraph, DriverError>) {
    if let Ok(handle) = graph {
        if !handle.is_null() {
            stream
                .context()
                .record_err(unsafe { result::graph::destroy(handle) });
        }
    }
}

pub(super) fn finish(
    stream: &CudaStream,
) -> Result<(sys::CUgraph, Vec<Arc<CudaStream>>), DriverError> {
    let mut current = stream
        .blas_capture
        .lock()
        .unwrap_or_else(|err| err.into_inner());
    let Some(id) = *current else {
        let graph = unsafe { result::stream::end_capture(stream.cu_stream()) }?;
        return Ok((graph, Vec::new()));
    };
    let capture = CAPTURES
        .lock()
        .unwrap_or_else(|err| err.into_inner())
        .get(&id)
        .cloned();
    let Some(capture) = capture else {
        // The registration is gone (abandoned with its owners): still end the
        // capture so the stream does not stay capturing.
        *current = None;
        drop(current);
        destroy_ended(stream, unsafe {
            result::stream::end_capture(stream.cu_stream())
        });
        return Err(invalid_capture());
    };
    let mut owners = capture.owners.lock().unwrap_or_else(|err| err.into_inner());
    let graph = unsafe { result::stream::end_capture(stream.cu_stream()) };
    // An incorrect thread does not terminate a non-relaxed capture. Keep its owners.
    let terminal = match graph {
        Ok(_) => true,
        Err(DriverError(error)) => matches!(
            error,
            sys::CUresult::CUDA_ERROR_STREAM_CAPTURE_INVALIDATED
                | sys::CUresult::CUDA_ERROR_STREAM_CAPTURE_UNJOINED
        ),
    };
    if !terminal {
        // A failed end that leaves the stream capturing (a non-relaxed capture
        // ended from the wrong thread) keeps its registration so the owning
        // thread can still end it. Any other failure that ended the capture
        // (e.g. CUDA_ERROR_ILLEGAL_STATE) produced no graph: retire the
        // registration so the stream can capture again and the active count
        // returns to zero. No graph references the collected owners.
        let ended = match capture_id(stream) {
            Ok(None) => true,
            Ok(Some(other)) => other != id,
            Err(_) => false,
        };
        if ended {
            let released = owners.take();
            *current = None;
            drop(owners);
            drop(current);
            retire(id);
            // Owner streams drop outside every registration lock.
            drop(released);
        }
        return graph.map(|handle| (handle, Vec::new()));
    }
    let collected = owners.take();
    *current = None;
    drop(owners);
    drop(current);
    retire(id);
    let Some(collected) = collected else {
        // Abandoned while capturing: no workspace owners to hand to a graph.
        destroy_ended(stream, graph);
        return Err(invalid_capture());
    };
    graph.map(|handle| (handle, collected.into_values().collect()))
}

pub(super) fn has_active() -> bool {
    ACTIVE_CAPTURES.load(Ordering::Acquire) != 0
}

/// Associates workspace owners with the capture before its CUDA submission.
/// None means the stream is eager and the callback was not called.
pub(super) fn during_capture<T>(
    stream: &CudaStream,
    contributors: impl IntoIterator<Item = Arc<CudaStream>>,
    submit: impl FnOnce() -> T,
) -> Result<Option<T>, DriverError> {
    // The map is normally empty. Avoid a driver query for ordinary eager work.
    if !has_active() {
        return Ok(None);
    }
    let Some(id) = capture_id(stream)? else {
        return Ok(None);
    };
    let capture = {
        let captures = CAPTURES.lock().unwrap_or_else(|err| err.into_inner());
        captures.get(&id).cloned().ok_or_else(invalid_capture)?
    };
    let mut owners = capture.owners.lock().unwrap_or_else(|err| err.into_inner());
    let owners = owners.as_mut().ok_or_else(invalid_capture)?;
    for owner in contributors {
        let key = address(&owner);
        if key != capture.origin {
            owners.entry(key).or_insert(owner);
        }
    }
    Ok(Some(submit()))
}

pub(super) struct JoinedWorkspaces {
    origin: Arc<CudaStream>,
    owners: Vec<(Arc<CudaStream>, CudaEvent)>,
    finished: CudaEvent,
    failed: AtomicBool,
}

impl JoinedWorkspaces {
    pub(super) fn new(
        origin: &Arc<CudaStream>,
        owners: Vec<Arc<CudaStream>>,
    ) -> Result<Option<Self>, DriverError> {
        if owners.is_empty() {
            return Ok(None);
        }
        let owners = owners
            .into_iter()
            .map(|owner| {
                let event = owner.context().new_event(None)?;
                Ok((owner, event))
            })
            .collect::<Result<Vec<_>, DriverError>>()?;
        Ok(Some(Self {
            origin: origin.clone(),
            owners,
            finished: origin.context().new_event(None)?,
            failed: AtomicBool::new(false),
        }))
    }

    pub(super) fn launch(&self, exec: sys::CUgraphExec) -> Result<(), DriverError> {
        let mut streams: Vec<_> = self.owners.iter().map(|(stream, _)| stream).collect();
        streams.push(&self.origin);
        streams.sort_unstable_by_key(|stream| address(stream));
        let _guards: Vec<_> = streams
            .iter()
            .map(|stream| stream.lock_blas_submission())
            .collect();
        for stream in &streams {
            stream.check_blas_replay()?;
        }
        for stream in &streams {
            if capture_id(stream)?.is_some() {
                return Err(DriverError(
                    sys::CUresult::CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED,
                ));
            }
        }
        for (owner, ready) in &self.owners {
            ready.record(owner)?;
            self.origin.wait(ready)?;
        }
        let launched = unsafe { result::graph::launch(exec, self.origin.cu_stream()) };
        let ordered = launched.and_then(|()| {
            self.finished.record(&self.origin)?;
            for (owner, _) in &self.owners {
                owner.wait(&self.finished)?;
            }
            Ok(())
        });
        if ordered.is_err() {
            // A submitted graph may still touch the addresses. Stop managed work
            // on these streams and keep the owners alive if the graph is dropped.
            self.failed.store(true, Ordering::Release);
            for stream in &streams {
                stream.fail_blas_replay();
            }
        }
        ordered
    }
}

impl Drop for JoinedWorkspaces {
    fn drop(&mut self) {
        if self.failed.load(Ordering::Acquire) {
            std::mem::forget(self.origin.clone());
            for (owner, _) in &self.owners {
                std::mem::forget(owner.clone());
            }
        }
    }
}
