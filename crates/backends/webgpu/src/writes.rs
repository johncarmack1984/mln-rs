//! Upload small writes together. Overlapping writes keep their order,
//! including direct writes from a JS array.

use std::ops::Range;

/// Writes up to this size are gathered; larger ones go to the queue.
#[cfg(target_family = "wasm")]
const GATHERED: usize = 64 << 10;

/// A gathered write: `len` bytes at `offset` in `buffer`, from `at` in the
/// gathered data.
#[derive(Clone, Debug)]
struct Write {
    buffer: u32,
    offset: u64,
    at: u64,
    len: u64,
}

/// One copy into place: `len` bytes at `offset` in the buffer of its writes,
/// made of the writes `order[writes]`.
#[derive(Clone, Debug)]
struct Run {
    offset: u64,
    len: u64,
    writes: Range<usize>,
    /// Whether its writes overlap, so must land in the order they came.
    overlapping: bool,
}

#[derive(Debug, Default)]
struct Pending {
    data: Vec<u8>,
    writes: Vec<Write>,
    /// The writes' indices by buffer and offset, and the runs they merge
    /// into: kept for their allocations.
    order: Vec<usize>,
    runs: Vec<Run>,
}

impl Pending {
    /// Gathers `data` and the zeros after it up to `padded` bytes.
    fn gather(&mut self, buffer: u32, offset: u64, data: &[u8], padded: u64) {
        let at = self.data.len();
        self.data.extend_from_slice(data);
        self.data.resize(at + padded as usize, 0);
        self.writes.push(Write { buffer, offset, at: at as u64, len: padded });
    }

    #[cfg(target_family = "wasm")]
    /// Whether a gathered write touches `len` bytes at `offset` of `buffer`:
    /// a write that goes to the queue directly would land before it.
    fn overlaps(&self, buffer: u32, offset: u64, len: u64) -> bool {
        self.writes.iter().any(|w| w.buffer == buffer && w.offset < offset + len && offset < w.offset + w.len)
    }

    /// Merges the writes into contiguous runs.
    fn plan(&mut self) {
        let Self { writes, order, runs, .. } = self;
        order.clear();
        order.extend(0..writes.len());
        order.sort_unstable_by(|&a, &b| {
            (writes[a].buffer, writes[a].offset, a).cmp(&(writes[b].buffer, writes[b].offset, b))
        });
        runs.clear();
        for (n, &i) in order.iter().enumerate() {
            let w = &writes[i];
            if let Some(run) = runs.last_mut()
                && writes[order[run.writes.start]].buffer == w.buffer
                && w.offset <= run.offset + run.len
            {
                let end = run.offset + run.len;
                run.overlapping |= w.offset < end;
                run.len += (w.offset + w.len).saturating_sub(end);
                run.writes.end = n + 1;
            } else {
                runs.push(Run { offset: w.offset, len: w.len, writes: n..n + 1, overlapping: false });
            }
        }
        for run in runs.iter().filter(|run| run.overlapping) {
            order[run.writes.clone()].sort_unstable();
        }
    }

    /// Merges adjacent and overlapping writes into contiguous slices inside
    /// `self.data`, packing `[data_offset, buffer, buffer_offset, size]`
    /// quadruples into `cmds` for a single batched JS `writeBuffer` loop.
    /// Single-write runs point directly at their original slice in `self.data`.
    /// Returns `true` if `cmds` is non-empty.
    fn prepare_writes(&mut self, cmds: &mut Vec<u32>) -> bool {
        cmds.clear();
        if self.writes.is_empty() {
            return false;
        }
        self.plan();
        let Self { data, writes, order, runs } = self;
        cmds.reserve(runs.len() * 4);
        for run in runs.iter() {
            let first = &writes[order[run.writes.start]];
            let buffer = first.buffer;
            let src_at = if run.writes.len() == 1 {
                first.at as u32
            } else {
                let at = data.len();
                data.resize(at + run.len as usize, 0);
                let (src, dst) = data.split_at_mut(at);
                for &i in &order[run.writes.clone()] {
                    let w = &writes[i];
                    let (w_at, w_len) = (w.at as usize, w.len as usize);
                    let to = (w.offset - run.offset) as usize;
                    dst[to..to + w_len].copy_from_slice(&src[w_at..w_at + w_len]);
                }
                at as u32
            };
            cmds.extend([src_at, buffer, run.offset as u32, run.len as u32]);
        }
        true
    }

    #[cfg(target_family = "wasm")]
    fn clear(&mut self) {
        self.data.clear();
        self.writes.clear();
        self.runs.clear();
    }
}

#[cfg(target_family = "wasm")]
pub(crate) use upload::Writes;
#[cfg(target_family = "wasm")]
mod upload {
    use mln_gfx::gpu::GpuError;

    use super::{GATHERED, Pending};
    use crate::{Device, js};

    #[derive(Default)]
    pub(crate) struct Writes {
        pending: Pending,
        cmds: Vec<u32>,
        queue_writes: bool,
    }

    impl Writes {
        pub(crate) fn write_padded(&mut self, queue: u32, buffer: u32, offset: u64, data: &[u8], padded: u64) {
            if data.is_empty() {
                return;
            }
            let len = data.len() as u64;
            if data.len() <= GATHERED || self.pending.overlaps(buffer, offset, len) {
                self.pending.gather(buffer, offset, data, padded);
                return;
            }
            js::write_buffer(queue, buffer, offset as f64, data);
            self.queue_writes = true;
        }

        pub(crate) fn write_from_host(
            &mut self,
            device: &Device,
            buffer: u32,
            offset: u64,
            data: &js_sys::Uint8Array,
            len: u64,
        ) -> Result<(), GpuError> {
            if len == 0 {
                return Ok(());
            }
            if self.pending.overlaps(buffer, offset, len) {
                self.flush(device.queue_id());
            }
            js::write_buffer_host(device.queue_id(), buffer, offset as f64, data, len as u32)
                .map_err(|e| GpuError::invalid(format!("writing a JS array: {e:?}")))?;
            self.queue_writes = true;
            Ok(())
        }

        pub(crate) fn note_queue_write(&mut self) {
            self.queue_writes = true;
        }

        pub(crate) fn submitted(&mut self) {
            self.queue_writes = false;
        }

        pub(crate) fn is_empty(&self) -> bool {
            !self.queue_writes && self.pending.writes.is_empty()
        }

        /// Flushes all gathered writes directly through `GPUQueue.writeBuffer`
        /// in one Wasm→JS call, avoiding a staging buffer and second command
        /// encoder while keeping merged adjacent/overlapping writes ordered
        /// before subsequent queue operations and command submissions.
        pub(crate) fn flush(&mut self, queue: u32) {
            if !self.pending.prepare_writes(&mut self.cmds) {
                return;
            }
            js::write_buffers(queue, &self.pending.data, &self.cmds);
            self.pending.clear();
            self.queue_writes = true;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn upload(writes: &[(u32, u64, &[u8])]) -> Vec<(u32, u64, Vec<u8>)> {
        let padded: Vec<_> = writes.iter().map(|&(b, o, d)| (b, o, d, d.len() as u64)).collect();
        upload_padded(&padded)
    }

    fn upload_padded(writes: &[(u32, u64, &[u8], u64)]) -> Vec<(u32, u64, Vec<u8>)> {
        let mut pending = Pending::default();
        for &(b, o, d, padded) in writes {
            pending.gather(b, o, d, padded);
        }
        let mut cmds = Vec::new();
        let has_writes = pending.prepare_writes(&mut cmds);
        assert_eq!(has_writes, !writes.is_empty());
        cmds.as_chunks::<4>()
            .0
            .iter()
            .map(|c| {
                let (at, buffer, offset, len) = (c[0] as usize, c[1], u64::from(c[2]), c[3] as usize);
                (buffer, offset, pending.data[at..at + len].to_vec())
            })
            .collect()
    }

    #[test]
    fn merges_touching_writes_into_one_copy() {
        let runs = upload(&[
            (1, 8, &[3, 3, 3, 3]),
            (0, 0, &[1, 1, 1, 1]),
            (1, 0, &[2, 2, 2, 2, 2, 2, 2, 2]),
            (0, 8, &[4, 4, 4, 4]),
        ]);
        assert_eq!(
            runs,
            [(0, 0, vec![1, 1, 1, 1]), (0, 8, vec![4, 4, 4, 4]), (1, 0, vec![2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3])]
        );
    }

    #[test]
    fn later_writes_win_where_they_overlap() {
        let runs = upload(&[
            (0, 4, &[1, 1, 1, 1, 1, 1, 1, 1]),
            (0, 0, &[2, 2, 2, 2, 2, 2, 2, 2]),
            (0, 8, &[3, 3, 3, 3]),
            (0, 4, &[4, 4, 4, 4]),
        ]);
        assert_eq!(runs, [(0, 0, vec![2, 2, 2, 2, 4, 4, 4, 4, 3, 3, 3, 3])]);
    }

    #[test]
    fn padding_joins_writes_to_neighboring_slots() {
        let runs = upload_padded(&[(0, 0, &[1, 1, 1, 1], 8), (0, 8, &[2, 2, 2, 2], 8)]);
        assert_eq!(runs, [(0, 0, vec![1, 1, 1, 1, 0, 0, 0, 0, 2, 2, 2, 2, 0, 0, 0, 0])]);
    }

    #[test]
    fn single_write_run_points_directly_into_gathered_data() {
        let mut pending = Pending::default();
        pending.gather(7, 16, &[10, 20, 30, 40], 4);
        let initial_len = pending.data.len();
        let mut cmds = Vec::new();
        assert!(pending.prepare_writes(&mut cmds));
        assert_eq!(pending.data.len(), initial_len);
        assert_eq!(cmds, [0, 7, 16, 4]);
    }
}
