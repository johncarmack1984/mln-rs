//! Dynamic uniform offsets for indexed draws.

use mln_gfx::shaders::bindings::GLOBAL_INDEX_ID;

use crate::Device;
use crate::js::{self, bgl_kind, buffer_usage, shader_stage};

/// Size of WGSL's `GlobalIndexUBO` (`u32` + `vec3<u32>` padding).
const INDEX_ENTRY_SIZE: u32 = 32;

/// Initial capacity of the `globalIndex` table.
const INITIAL_INDEX_CAPACITY: u32 = 256;

/// Indexed draws use a dynamic offset into a table of padded WGSL uniforms.
pub(crate) struct IndexTable {
    limit: u32,
    layout: u32,
    stride: u32,
    /// `(buffer_handle, bind_group_handle, capacity)`.
    table: Option<(u32, u32, u32)>,
}

impl IndexTable {
    pub(crate) fn new(device: &Device) -> Self {
        let dev = device.id();
        let uniform_alignment = device.limits().min_uniform_buffer_offset_alignment;
        let layout = js::create_bind_group_layout(
            dev,
            &[
                GLOBAL_INDEX_ID.index() as u32,
                shader_stage::VERTEX | shader_stage::FRAGMENT,
                bgl_kind::UNIFORM_DYNAMIC_INDEX,
            ],
        );
        let stride = INDEX_ENTRY_SIZE.next_multiple_of(uniform_alignment);
        Self { layout, stride, limit: device.limits().max_buffer_size / stride, table: None }
    }

    pub(crate) fn layout(&self) -> u32 {
        self.layout
    }

    pub(crate) fn supports(&self, index: u32) -> bool {
        index < self.limit
    }

    pub(crate) fn contains(&self, index: u32) -> bool {
        self.table.is_some_and(|(_, _, capacity)| index < capacity)
    }

    /// Grows to include a previously checked index. Older commands can
    /// keep reading the replaced buffer until submission.
    pub(crate) fn reserve(&mut self, device: &Device, index: u32, deferred: &mut Vec<u32>) {
        let dev = device.id();
        let capacity = (index + 1).next_power_of_two().max(INITIAL_INDEX_CAPACITY).min(self.limit);
        let mut contents = vec![0u8; capacity as usize * self.stride as usize];
        for (i, entry) in contents.chunks_exact_mut(self.stride as usize).enumerate() {
            entry[..4].copy_from_slice(&(i as u32).to_ne_bytes());
        }
        let buffer = js::create_buffer(dev, contents.len() as f64, buffer_usage::UNIFORM | buffer_usage::COPY_DST);
        js::write_buffer(device.queue_id(), buffer, 0.0, &contents);
        let bind_group =
            js::create_bind_group(dev, self.layout, &[GLOBAL_INDEX_ID.index() as u32, 0, buffer, 0, INDEX_ENTRY_SIZE]);
        if let Some((old_buf, old_bg, _)) = self.table.replace((buffer, bind_group, capacity)) {
            js::free(old_bg);
            deferred.push(old_buf);
        }
    }

    pub(crate) fn get(&self, index: u32) -> Option<(u32, u32)> {
        let (_, bind_group, capacity) = self.table?;
        (index < capacity).then(|| (bind_group, index * self.stride))
    }
}

impl Drop for IndexTable {
    fn drop(&mut self) {
        if let Some((buf, bg, _)) = self.table {
            js::free(bg);
            js::destroy_free(buf);
        }
        js::free(self.layout);
    }
}
