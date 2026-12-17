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
/// from `at` in the upload, made of the writes `order[writes]`.
#[derive(Clone, Debug)]
struct Run {
    offset: u64,
    at: u64,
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

    /// The buffer that `run` copies into.
    fn target(&self, run: &Run) -> u32 {
        self.writes[self.order[run.writes.start]].buffer
    }

    /// Merges the writes into runs and returns the upload's size.
    fn plan(&mut self) -> u64 {
        let Self { writes, order, runs, .. } = self;
        order.clear();
        order.extend(0..writes.len());
        order.sort_unstable_by(|&a, &b| {
            (writes[a].buffer, writes[a].offset, a).cmp(&(writes[b].buffer, writes[b].offset, b))
        });
        runs.clear();
        let mut size = 0;
        for (n, &i) in order.iter().enumerate() {
            let w = &writes[i];
            if let Some(run) = runs.last_mut()
                && writes[order[run.writes.start]].buffer == w.buffer
                && w.offset <= run.offset + run.len
            {
                let end = run.offset + run.len;
                run.overlapping |= w.offset < end;
                let grown = (w.offset + w.len).saturating_sub(end);
                run.len += grown;
                run.writes.end = n + 1;
                size += grown;
            } else {
                runs.push(Run { offset: w.offset, at: size, len: w.len, writes: n..n + 1, overlapping: false });
                size += w.len;
            }
        }
        for run in runs.iter().filter(|run| run.overlapping) {
            order[run.writes.clone()].sort_unstable();
        }
        size
    }

    /// Writes to the same bytes land in their original order.
    fn fill_run(&self, run: &Run, output: &mut [u8]) {
        for &i in &self.order[run.writes.clone()] {
            let w = &self.writes[i];
            let (at, len) = (w.at as usize, w.len as usize);
            let to = (w.offset - run.offset) as usize;
            output[to..to + len].copy_from_slice(&self.data[at..at + len]);
        }
    }

    fn fill(&self, output: &mut [u8]) {
        for run in &self.runs {
            self.fill_run(run, &mut output[run.at as usize..]);
        }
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
    use crate::Device;
    use crate::js::{self, buffer_usage};
    #[derive(Default)]
    pub(crate) struct Writes {
        pending: Pending,
        staging: Option<(u32, u64)>,
        upload: Vec<u8>,
        copy_cmds: Vec<u32>,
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
            deferred: &mut Vec<u32>,
        ) -> Result<(), GpuError> {
            if len == 0 {
                return Ok(());
            }
            if self.pending.overlaps(buffer, offset, len)
                && let Some(enc) = self.encode(device, deferred)
            {
                js::submit(device.queue_id(), enc, 0);
            }
            js::write_buffer_host(device.queue_id(), buffer, offset as f64, data, len as u32)
                .map_err(|e| GpuError::Invalid(format!("writing a JS array: {e:?}")))?;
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

        pub(crate) fn encode(&mut self, device: &Device, deferred: &mut Vec<u32>) -> Option<u32> {
            let size = self.pending.plan();
            if size == 0 {
                return None;
            }
            let dev = device.id();
            let queue = device.queue_id();
            let limit = u64::from(device.limits().max_buffer_size);
            // A single run needs no staging buffer. A batch larger than the
            // device limit still fits when sent one destination at a time.
            if self.pending.runs.len() == 1 || size > limit {
                for run in &self.pending.runs {
                    let buffer = self.pending.target(run);
                    if run.writes.len() == 1 {
                        let write = &self.pending.writes[self.pending.order[run.writes.start]];
                        let start = write.at as usize;
                        js::write_buffer(
                            queue,
                            buffer,
                            run.offset as f64,
                            &self.pending.data[start..start + run.len as usize],
                        );
                    } else {
                        self.upload.clear();
                        self.upload.resize(run.len as usize, 0);
                        self.pending.fill_run(run, &mut self.upload);
                        js::write_buffer(queue, buffer, run.offset as f64, &self.upload);
                    }
                }
                self.pending.clear();
                return None;
            }
            self.upload.clear();
            self.upload.resize(size as usize, 0);
            self.pending.fill(&mut self.upload);
            let staging = match self.staging {
                Some((buf, cap)) if cap >= size => buf,
                old => {
                    if let Some((old_buf, _)) = old {
                        deferred.push(old_buf);
                    }
                    let cap = size.next_power_of_two().max(GATHERED as u64).min(limit);
                    let buf = js::create_buffer(dev, cap as f64, buffer_usage::COPY_SRC | buffer_usage::COPY_DST);
                    self.staging = Some((buf, cap));
                    buf
                }
            };
            js::write_buffer(queue, staging, 0.0, &self.upload);
            self.copy_cmds.clear();
            for run in &self.pending.runs {
                self.copy_cmds.extend([run.at as u32, self.pending.target(run), run.offset as u32, run.len as u32]);
            }
            let enc = js::create_command_encoder(dev);
            js::copy_buffers(enc, staging, &self.copy_cmds);
            self.pending.clear();
            Some(enc)
        }
    }

    impl Drop for Writes {
        fn drop(&mut self) {
            if let Some((buf, _)) = self.staging {
                js::destroy_free(buf);
            }
        }
    }
}
#[cfg(test)]
mod tests {
    use super::*;

    fn upload(writes: &[(u32, u64, &[u8])]) -> (Vec<(u32, u64, Vec<u8>)>, u64) {
        let padded: Vec<_> = writes.iter().map(|&(b, o, d)| (b, o, d, d.len() as u64)).collect();
        upload_padded(&padded)
    }

    fn upload_padded(writes: &[(u32, u64, &[u8], u64)]) -> (Vec<(u32, u64, Vec<u8>)>, u64) {
        let mut pending = Pending::default();
        for &(b, o, d, padded) in writes {
            pending.gather(b, o, d, padded);
        }
        let size = pending.plan();
        let mut bytes = vec![0; size as usize];
        pending.fill(&mut bytes);
        let runs = pending
            .runs
            .iter()
            .map(|r| {
                let at = r.at as usize;
                (pending.target(r), r.offset, bytes[at..at + r.len as usize].to_vec())
            })
            .collect();
        (runs, size)
    }

    #[test]
    fn merges_touching_writes_into_one_copy() {
        let (runs, size) = upload(&[
            (1, 8, &[3, 3, 3, 3]),
            (0, 0, &[1, 1, 1, 1]),
            (1, 0, &[2, 2, 2, 2, 2, 2, 2, 2]),
            (0, 8, &[4, 4, 4, 4]),
        ]);
        assert_eq!(
            runs,
            [(0, 0, vec![1, 1, 1, 1]), (0, 8, vec![4, 4, 4, 4]), (1, 0, vec![2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3])]
        );
        assert_eq!(size, 20);
    }

    #[test]
    fn later_writes_win_where_they_overlap() {
        let (runs, _) = upload(&[
            (0, 4, &[1, 1, 1, 1, 1, 1, 1, 1]),
            (0, 0, &[2, 2, 2, 2, 2, 2, 2, 2]),
            (0, 8, &[3, 3, 3, 3]),
            (0, 4, &[4, 4, 4, 4]),
        ]);
        assert_eq!(runs, [(0, 0, vec![2, 2, 2, 2, 4, 4, 4, 4, 3, 3, 3, 3])]);
    }

    #[test]
    fn padding_joins_writes_to_neighboring_slots() {
        let (runs, size) = upload_padded(&[(0, 0, &[1, 1, 1, 1], 8), (0, 8, &[2, 2, 2, 2], 8)]);
        assert_eq!(runs, [(0, 0, vec![1, 1, 1, 1, 0, 0, 0, 0, 2, 2, 2, 2, 0, 0, 0, 0])]);
        assert_eq!(size, 16);
    }
}
