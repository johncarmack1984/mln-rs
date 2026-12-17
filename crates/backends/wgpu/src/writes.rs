//! Small buffer writes, copied into place ahead of the next frame's commands.
//! A frame writes many small runs (uniforms, symbol vertices), and on Metal
//! wgpu's `Queue::write_buffer` makes a staging buffer for every call, a trip
//! into the kernel each.
//!
//! Natively each write goes straight into a staging belt's mapped memory, and
//! a write that continues the previous one, in both its buffer and the belt,
//! joins its copy.

/// Writes up to this size are gathered; larger ones go to the queue.
const GATHERED: usize = 64 << 10;

/// The buffer writes made since the last submission, and the staging
/// memory that uploads them.
#[derive(Debug, Default)]
pub(crate) struct Writes {
    belt: Option<wgpu::util::StagingBelt>,
    copies: Vec<Copy>,
    /// Whether direct `Queue::write_buffer` / `Queue::write_texture` writes
    /// have been queued since the last submission.
    queue_writes: bool,
}

/// A copy from the belt into place.
#[derive(Debug)]
struct Copy {
    staging: wgpu::Buffer,
    at: u64,
    target: wgpu::Buffer,
    offset: u64,
    len: u64,
}

impl Writes {
    /// Writes `data` at `offset` in `buffer` ahead of the commands submitted
    /// after the next [`encode`](Self::encode)'s, as `Queue::write_buffer`
    /// does ahead of the next submission's. The bytes after `data` up to
    /// `padded` bytes from `offset` already hold zeros: those may be written
    /// too, so that the copy can join the next write's.
    pub(crate) fn write_padded(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        buffer: &wgpu::Buffer,
        offset: u64,
        data: &[u8],
        padded: u64,
    ) {
        debug_assert!(padded >= data.len() as u64);
        if data.is_empty() {
            return;
        }
        // Copies take 4-byte offsets and sizes: the queue reports an
        // unaligned write.
        let len = data.len() as u64;
        let aligned =
            offset.is_multiple_of(wgpu::COPY_BUFFER_ALIGNMENT) && len.is_multiple_of(wgpu::COPY_BUFFER_ALIGNMENT);
        let padded = if padded.is_multiple_of(wgpu::COPY_BUFFER_ALIGNMENT) { padded } else { len };
        if aligned
            && (data.len() <= GATHERED || self.overlaps(buffer, offset, len))
            && self.gather(device, buffer, offset, data, padded)
        {
            return;
        }
        queue.write_buffer(buffer, offset, data);
        self.queue_writes = true;
    }

    /// Copies `data` and the zeros after it up to `padded` bytes into the
    /// belt, to land at `offset` in `buffer`; false if the belt's slice isn't
    /// mapped.
    fn gather(&mut self, device: &wgpu::Device, buffer: &wgpu::Buffer, offset: u64, data: &[u8], padded: u64) -> bool {
        let Some(size) = wgpu::BufferSize::new(padded) else {
            return true;
        };
        let belt = self.belt.get_or_insert_with(|| wgpu::util::StagingBelt::new(device.clone(), GATHERED as u64));
        let slice = belt.allocate(size, wgpu::BufferSize::MIN);
        let Ok(mut view) = slice.get_mapped_range_mut() else {
            return false;
        };
        view.slice(0..data.len()).copy_from_slice(data);
        view.slice(data.len()..padded as usize).fill(0);
        drop(view);
        let (staging, at, len) = (slice.buffer().clone(), slice.offset(), size.get());
        if let Some(last) = self.copies.last_mut()
            && last.staging == staging
            && last.target == *buffer
            && last.at + last.len == at
            && last.offset + last.len == offset
        {
            last.len += len;
        } else {
            self.copies.push(Copy { staging, at, target: buffer.clone(), offset, len });
        }
        true
    }

    /// Whether a write made since the last submission touches `len` bytes at
    /// `offset` of `buffer`: a write that goes to the queue directly would
    /// land before it.
    fn overlaps(&self, buffer: &wgpu::Buffer, offset: u64, len: u64) -> bool {
        self.copies.iter().any(|c| c.target == *buffer && c.offset < offset + len && offset < c.offset + c.len)
    }

    /// Records a direct write made on the wgpu queue outside this buffer
    /// uploader, so a nonblocking flush still submits it.
    pub(crate) fn note_queue_write(&mut self) {
        self.queue_writes = true;
    }

    /// Marks any direct queue writes as submitted.
    pub(crate) fn submitted(&mut self) {
        self.queue_writes = false;
    }

    /// Whether there are no pending writes to encode or submit.
    pub(crate) fn is_empty(&self) -> bool {
        if self.queue_writes {
            return false;
        }
        self.copies.is_empty()
    }

    /// Returns the commands that copy the writes into place, to submit ahead
    /// of the rest, or `None` when there are none.
    pub(crate) fn encode(&mut self, device: &wgpu::Device) -> Option<wgpu::CommandBuffer> {
        if self.copies.is_empty() {
            return None;
        }
        let mut encoder =
            device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("Buffer writes") });
        for c in self.copies.drain(..) {
            encoder.copy_buffer_to_buffer(&c.staging, c.at, &c.target, c.offset, c.len);
        }
        if let Some(belt) = &mut self.belt {
            belt.finish_and_recall_on_submit(&encoder);
        }
        Some(encoder.finish())
    }
}
