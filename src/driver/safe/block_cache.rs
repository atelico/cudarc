//! Stream-ordered reuse of `cuMemAlloc` memory, for contexts whose
//! `cuMemAllocAsync` memory is unusable (see
//! [`CudaContext::from_raw_context`](super::CudaContext::from_raw_context)).
//!
//! `cuMemFree` needs the stream drained first, and `cuMemAlloc` maps every
//! allocation above 2 MiB anew: on an RTX 5080 under Windows a pair costs about
//! 220 us for 8 MiB and 1 ms for 64 MiB. A freed block is kept instead and
//! handed to the next allocation on the same stream. That stream runs the old
//! owner's work before the new owner's, so neither needs a wait: the guarantee
//! of `cuMemAllocAsync` and `cuMemFreeAsync`.
//!
//! A block allocated while its stream captures belongs to the graph as well as to its
//! slice, like the memory nodes that `cuMemAllocAsync` records: every launch writes to
//! it, so it is available again only once both have dropped it.
//!
//! This module holds the bookkeeping and makes no driver calls.

use crate::driver::sys;
use std::collections::{BTreeMap, BTreeSet};
use std::vec::Vec;

/// Every block starts at a multiple of this, as `cuMemAlloc` memory does.
const ALIGNMENT: usize = 512;
/// Requests below this share small segments, so a small tensor that lives long
/// does not keep a large segment from being released.
const SMALL_REQUEST: usize = 1 << 20;
const SMALL_SEGMENT: usize = 2 << 20;
/// Segments for larger requests: at least this, in steps of `SMALL_SEGMENT`,
/// the driver's page size.
const MIN_LARGE_SEGMENT: usize = 20 << 20;

/// A stream handle as a map key.
pub(crate) type StreamKey = usize;

/// Which free blocks may serve a request: same stream, same size class.
type FreeList = (StreamKey, bool);

#[derive(Debug)]
struct Block {
    size: usize,
    /// 0 when free; 2 while both a slice and the graph that captured it hold it.
    owners: u32,
    segment: sys::CUdeviceptr,
}

#[derive(Debug)]
struct Segment {
    size: usize,
    stream: StreamKey,
    is_small: bool,
}

/// Segments of device memory from `cuMemAlloc`, split into blocks.
#[derive(Debug)]
pub(crate) struct BlockCache {
    segments: BTreeMap<sys::CUdeviceptr, Segment>,
    blocks: BTreeMap<sys::CUdeviceptr, Block>,
    /// Free blocks by size, so the first match is the tightest fit.
    free: BTreeMap<FreeList, BTreeSet<(usize, sys::CUdeviceptr)>>,
    /// Blocks allocated since [`Self::begin_capture`], per capturing stream.
    captured: BTreeMap<StreamKey, Vec<sys::CUdeviceptr>>,
    /// Idle segment bytes a stream synchronization leaves in place.
    release_threshold: u64,
}

impl Default for BlockCache {
    fn default() -> Self {
        Self {
            segments: BTreeMap::new(),
            blocks: BTreeMap::new(),
            free: BTreeMap::new(),
            captured: BTreeMap::new(),
            release_threshold: u64::MAX,
        }
    }
}

fn block_size(bytes: usize) -> usize {
    bytes.next_multiple_of(ALIGNMENT)
}

fn is_small(bytes: usize) -> bool {
    bytes < SMALL_REQUEST
}

impl BlockCache {
    /// Bytes to ask the driver for when no free block fits `bytes`.
    pub(crate) fn segment_size(bytes: usize) -> usize {
        if is_small(bytes) {
            SMALL_SEGMENT
        } else {
            bytes.next_multiple_of(SMALL_SEGMENT).max(MIN_LARGE_SEGMENT)
        }
    }

    /// A tight segment for `bytes`, for when the driver has no room for
    /// [`Self::segment_size`]. Never `SMALL_SEGMENT` for a large request, since the size
    /// tells the two classes apart.
    pub(crate) fn exact_segment_size(bytes: usize) -> usize {
        if is_small(bytes) {
            SMALL_SEGMENT
        } else {
            bytes.next_multiple_of(SMALL_SEGMENT).max(2 * SMALL_SEGMENT)
        }
    }

    /// Takes the tightest free block of `stream` for `bytes`, or `None` when
    /// a new segment is needed. `bytes` must be positive.
    pub(crate) fn allocate(&mut self, stream: StreamKey, bytes: usize) -> Option<sys::CUdeviceptr> {
        let size = block_size(bytes);
        let list = self.free.get_mut(&(stream, is_small(bytes)))?;
        let &(found, address) = list.range((size, 0)..).next()?;
        list.remove(&(found, address));
        let block = self.blocks.get_mut(&address)?;
        block.owners = 1;
        block.size = size;
        let segment = block.segment;
        if let Some(captured) = self.captured.get_mut(&stream) {
            block.owners += 1;
            captured.push(address);
        }
        if found > size {
            self.insert_free(address + size as u64, found - size, segment);
        }
        Some(address)
    }

    /// Adds memory from the driver; the next [`Self::allocate`] can use it.
    pub(crate) fn add_segment(
        &mut self,
        stream: StreamKey,
        address: sys::CUdeviceptr,
        size: usize,
    ) {
        self.segments.insert(
            address,
            Segment {
                size,
                stream,
                is_small: size == SMALL_SEGMENT,
            },
        );
        self.insert_free(address, size, address);
    }

    fn insert_free(&mut self, address: sys::CUdeviceptr, size: usize, segment: sys::CUdeviceptr) {
        let owner = &self.segments[&segment];
        self.free
            .entry((owner.stream, owner.is_small))
            .or_default()
            .insert((size, address));
        self.blocks.insert(
            address,
            Block {
                size,
                owners: 0,
                segment,
            },
        );
    }

    /// Removes the free block at `address` when it belongs to `segment`, and
    /// returns its size.
    fn take_free(&mut self, address: sys::CUdeviceptr, segment: sys::CUdeviceptr) -> Option<usize> {
        let block = self.blocks.get(&address)?;
        if block.owners > 0 || block.segment != segment {
            return None;
        }
        let size = block.size;
        self.blocks.remove(&address);
        let owner = &self.segments[&segment];
        if let Some(list) = self.free.get_mut(&(owner.stream, owner.is_small)) {
            list.remove(&(size, address));
        }
        Some(size)
    }

    /// The stream whose order governs the allocated block at `address`, or
    /// `None` when the address is not an allocated block of this cache.
    pub(crate) fn stream_of(&self, address: sys::CUdeviceptr) -> Option<StreamKey> {
        let block = self.blocks.get(&address).filter(|block| block.owners > 0)?;
        Some(self.segments[&block.segment].stream)
    }

    /// Starts giving the blocks `stream` allocates a second owner, the graph.
    pub(crate) fn begin_capture(&mut self, stream: StreamKey) {
        self.captured.insert(stream, Vec::new());
    }

    /// Ends [`Self::begin_capture`] and returns the blocks to [`Self::release`] once more
    /// when the graph is destroyed.
    pub(crate) fn end_capture(&mut self, stream: StreamKey) -> Vec<sys::CUdeviceptr> {
        self.captured.remove(&stream).unwrap_or_default()
    }

    /// Whether the block at `address` was allocated by the capture `stream` is recording.
    pub(crate) fn is_captured(&self, stream: StreamKey, address: sys::CUdeviceptr) -> bool {
        self.captured
            .get(&stream)
            .is_some_and(|captured| captured.contains(&address))
    }

    /// Drops one owner of the allocated block at `address`. After the last one the block
    /// is available again, merged with its free neighbours. Unknown addresses are ignored.
    pub(crate) fn release(&mut self, address: sys::CUdeviceptr) {
        let Some(block) = self.blocks.get_mut(&address) else {
            return;
        };
        if block.owners != 1 {
            block.owners = block.owners.saturating_sub(1);
            return;
        }
        let (mut start, mut size, segment) = (address, block.size, block.segment);
        self.blocks.remove(&address);
        if let Some(after) = self.take_free(address + size as u64, segment) {
            size += after;
        }
        let before = self.blocks.range(..address).next_back().map(|(&at, _)| at);
        if let Some(before) = before {
            if let Some(before_size) = self.take_free(before, segment) {
                start = before;
                size += before_size;
            }
        }
        self.insert_free(start, size, segment);
    }

    fn is_idle(&self, address: sys::CUdeviceptr) -> bool {
        let block = &self.blocks[&address];
        block.owners == 0 && block.size == self.segments[&address].size
    }

    /// Forgets the segments with no allocated block, of `stream` or of every
    /// stream, and returns their addresses for `cuMemFree`. The work that used
    /// them must have completed.
    pub(crate) fn take_idle_segments(
        &mut self,
        stream: Option<StreamKey>,
    ) -> Vec<sys::CUdeviceptr> {
        let idle: Vec<_> = self
            .segments
            .iter()
            .filter(|(_, segment)| stream.is_none_or(|stream| segment.stream == stream))
            .map(|(&address, _)| address)
            .filter(|&address| self.is_idle(address))
            .collect();
        for &address in &idle {
            self.take_free(address, address);
            self.segments.remove(&address);
        }
        idle
    }

    pub(crate) fn set_release_threshold(&mut self, bytes: u64) {
        self.release_threshold = bytes;
    }

    /// Whether synchronizing `stream` should release its idle segments.
    pub(crate) fn exceeds_release_threshold(&self, stream: StreamKey) -> bool {
        if self.release_threshold == u64::MAX {
            return false;
        }
        let idle_bytes: u64 = self
            .segments
            .iter()
            .filter(|(&address, segment)| segment.stream == stream && self.is_idle(address))
            .map(|(_, segment)| segment.size as u64)
            .sum();
        idle_bytes > self.release_threshold
    }

    /// Device memory held, in bytes: `(all segments, allocated blocks)`.
    pub(crate) fn usage(&self) -> (usize, usize) {
        (
            self.segments.values().map(|segment| segment.size).sum(),
            self.blocks
                .values()
                .filter(|block| block.owners > 0)
                .map(|block| block.size)
                .sum(),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MIB: usize = 1 << 20;

    /// Allocates like `CudaStream::alloc`, with made-up segment addresses.
    fn allocate(cache: &mut BlockCache, stream: StreamKey, bytes: usize) -> sys::CUdeviceptr {
        if let Some(address) = cache.allocate(stream, bytes) {
            return address;
        }
        let base = cache
            .segments
            .iter()
            .next_back()
            .map_or(1 << 32, |(address, segment)| address + segment.size as u64);
        cache.add_segment(stream, base, BlockCache::segment_size(bytes));
        cache.allocate(stream, bytes).unwrap()
    }

    #[test]
    fn a_released_block_serves_the_next_request_of_its_stream_only() {
        let mut cache = BlockCache::default();
        let first = allocate(&mut cache, 1, 64 * MIB);
        assert_eq!(cache.stream_of(first), Some(1));
        cache.release(first);
        assert_eq!(cache.allocate(2, 64 * MIB), None);
        assert_eq!(cache.allocate(1, 64 * MIB), Some(first));
        assert_eq!(cache.allocate(1, 64 * MIB), None);
    }

    #[test]
    fn neighbours_merge_back_into_the_whole_segment() {
        let mut cache = BlockCache::default();
        let blocks: Vec<_> = (0..5).map(|_| allocate(&mut cache, 1, 4 * MIB)).collect();
        assert_eq!(cache.segments.len(), 1);
        for index in [1, 3, 2, 0, 4] {
            cache.release(blocks[index]);
        }
        assert_eq!(cache.blocks.len(), 1);
        assert_eq!(cache.allocate(1, 20 * MIB), Some(blocks[0]));
    }

    #[test]
    fn adjacent_segments_never_merge() {
        let mut cache = BlockCache::default();
        let first = allocate(&mut cache, 1, 20 * MIB);
        let second = allocate(&mut cache, 1, 20 * MIB);
        assert_eq!(second, first + 20 * MIB as u64);
        cache.release(first);
        cache.release(second);
        assert_eq!(cache.allocate(1, 40 * MIB), None);
        assert_eq!(cache.take_idle_segments(Some(1)), [first, second]);
    }

    #[test]
    fn small_and_large_requests_use_different_segments() {
        let mut cache = BlockCache::default();
        let large = allocate(&mut cache, 1, 30 * MIB);
        cache.release(large);
        let small = allocate(&mut cache, 1, 100);
        assert_eq!(small % ALIGNMENT as u64, 0);
        assert_eq!(cache.take_idle_segments(None), [large]);
        assert_eq!(cache.usage(), (SMALL_SEGMENT, ALIGNMENT));
    }

    #[test]
    fn a_captured_block_waits_for_its_slice_and_its_graph() {
        let mut cache = BlockCache::default();
        let earlier = allocate(&mut cache, 1, 2 * MIB);
        cache.begin_capture(1);
        let captured = allocate(&mut cache, 1, 2 * MIB);
        let other_stream = allocate(&mut cache, 2, 2 * MIB);
        assert!(cache.is_captured(1, captured));
        assert!(!cache.is_captured(1, earlier) && !cache.is_captured(2, other_stream));
        cache.release(captured);
        assert_ne!(allocate(&mut cache, 1, 2 * MIB), captured);

        let graph_blocks = cache.end_capture(1);
        assert_eq!(graph_blocks.len(), 2);
        assert_eq!(cache.stream_of(captured), Some(1));
        cache.release(captured);
        assert_eq!(cache.stream_of(captured), None);
        assert_eq!(allocate(&mut cache, 1, 2 * MIB), captured);
        assert!(!cache.is_captured(1, captured));
    }

    #[test]
    fn a_tight_segment_serves_its_request() {
        for bytes in [1, SMALL_REQUEST - 1, SMALL_REQUEST, 2 * MIB, 21 * MIB + 1] {
            let mut cache = BlockCache::default();
            cache.add_segment(1, 1 << 32, BlockCache::exact_segment_size(bytes));
            assert_eq!(cache.allocate(1, bytes), Some(1 << 32), "{bytes} bytes");
        }
    }

    #[test]
    fn unknown_and_repeated_releases_change_nothing() {
        let mut cache = BlockCache::default();
        let block = allocate(&mut cache, 1, 2 * MIB);
        cache.release(block + 512);
        assert_eq!(cache.usage().1, 2 * MIB);
        cache.release(block);
        cache.release(block);
        assert_eq!(cache.stream_of(block), None);
        assert_eq!(cache.usage(), (MIN_LARGE_SEGMENT, 0));
    }

    #[test]
    fn the_release_threshold_counts_idle_segments_of_the_stream() {
        let mut cache = BlockCache::default();
        let block = allocate(&mut cache, 1, 30 * MIB);
        cache.set_release_threshold(16 * MIB as u64);
        assert!(!cache.exceeds_release_threshold(1));
        cache.release(block);
        assert!(cache.exceeds_release_threshold(1));
        assert!(!cache.exceeds_release_threshold(2));
    }

    /// Random traffic never hands out overlapping memory and always merges
    /// back to idle segments.
    #[test]
    fn live_blocks_never_overlap() {
        let mut cache = BlockCache::default();
        let mut live: Vec<(sys::CUdeviceptr, usize)> = Vec::new();
        let mut state = 0x9e37_79b9_u64;
        let mut random = |limit: usize| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state % limit as u64) as usize
        };
        for _ in 0..4000 {
            if live.len() > 40 || (!live.is_empty() && random(2) == 0) {
                let index = random(live.len());
                let (address, _) = live.swap_remove(index);
                cache.release(address);
            } else {
                let magnitude = 8 + random(18);
                let bytes = 1 + random(1 << magnitude);
                let address = allocate(&mut cache, random(2), bytes);
                for &(other, size) in &live {
                    assert!(address + bytes as u64 <= other || other + size as u64 <= address);
                }
                live.push((address, bytes));
            }
        }
        for (address, _) in live {
            cache.release(address);
        }
        let segments = cache.segments.len();
        assert_eq!(cache.take_idle_segments(None).len(), segments);
        assert_eq!(cache.usage(), (0, 0));
        assert!(cache.blocks.is_empty());
    }
}
