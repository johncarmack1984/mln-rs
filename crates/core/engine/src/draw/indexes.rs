//! The indexes of draws. A draw owns indexes of its own ([`Indexes`]), and
//! holds those it shares with other draws, such as a tile's bucket's or a
//! layer's quad, in the context's store ([`IndexBuffer`]). The first
//! draw's upload writes them to a buffer of the context's `Gpu`, freeing
//! their data.

use mln_gfx::gpu::{BufferId, BufferUsage, Gpu, GpuError};
#[cfg(target_family = "wasm")]
use mln_wire::host_bytes::HostBytes;

use crate::draw::buffer::Buffer;
use crate::draw::context::Context;
use crate::draw::owned::Held;
use crate::draw::resources::Device;
pub(crate) use crate::draw::store::IndexBuffer;

/// The indexes before their upload.
enum IndexData {
    Vec(Vec<u16>),
    /// The indexes in the JS array they arrived in, which the upload
    /// writes from there.
    #[cfg(target_family = "wasm")]
    Host(HostBytes),
}

/// Where the indexes are.
enum Place {
    Data(IndexData),
    Buffer(Buffer),
    Dynamic { data: Vec<u16>, capacity: usize, buffer: Option<Buffer>, dirty: bool },
}

/// Indexes, static (freed after upload) or dynamic (updated in place within
/// their initial capacity without reallocating their GPU buffer).
pub(crate) struct Indexes {
    len: usize,
    place: Place,
}

impl Indexes {
    /// Indexes holding `indexes`.
    #[must_use]
    pub(crate) fn new(indexes: Vec<u16>) -> Indexes {
        Indexes { len: indexes.len(), place: Place::Data(IndexData::Vec(indexes)) }
    }

    /// Dynamic indexes holding `indexes` in a GPU buffer sized for up to
    /// `capacity` indexes so subsequent updates write in place.
    #[must_use]
    pub(crate) fn dynamic(indexes: &[u16], capacity: usize) -> Indexes {
        let capacity = capacity.max(indexes.len());
        Indexes {
            len: indexes.len(),
            place: Place::Dynamic { data: indexes.to_vec(), capacity, buffer: None, dirty: !indexes.is_empty() },
        }
    }

    /// Replaces dynamic indexes in place when `indexes` fits in the buffer's
    /// capacity. Returns `false` if this buffer is static or too small.
    pub(crate) fn update(&mut self, indexes: &[u16]) -> bool {
        let Place::Dynamic { data, capacity, buffer, dirty } = &mut self.place else {
            return false;
        };
        if indexes.len() > *capacity {
            return false;
        }
        if data.as_slice() != indexes {
            data.clear();
            data.extend_from_slice(indexes);
            *dirty = !data.is_empty();
            self.len = data.len();
        } else if buffer.is_none() && !data.is_empty() {
            *dirty = true;
        }
        true
    }

    /// Whether these indexes can be updated in place.
    #[must_use]
    pub(crate) fn is_dynamic(&self) -> bool {
        matches!(self.place, Place::Dynamic { .. })
    }

    /// Whether the next upload needs to create or write these indexes' buffer.
    #[must_use]
    pub(crate) fn needs_upload(&self) -> bool {
        match &self.place {
            Place::Buffer(_) => false,
            Place::Data(_) => true,
            Place::Dynamic { buffer, dirty, capacity, .. } => *dirty || (buffer.is_none() && *capacity > 0),
        }
    }

    /// Marks uploaded dynamic indexes dirty after a failed GPU submission.
    pub(crate) fn write_all_again(&mut self) {
        if let Place::Dynamic { data, buffer: Some(_), dirty, .. } = &mut self.place {
            *dirty = !data.is_empty();
        }
    }

    /// Indexes holding the indexes in a JS array.
    #[cfg(target_family = "wasm")]
    #[must_use]
    pub(crate) fn from_host(indexes: HostBytes) -> Indexes {
        debug_assert!(indexes.len().is_multiple_of(size_of::<u16>()));
        Indexes { len: indexes.len() / size_of::<u16>(), place: Place::Data(IndexData::Host(indexes)) }
    }

    /// The number of indexes, which stays once the upload freed them.
    #[must_use]
    pub(crate) fn len(&self) -> usize {
        self.len
    }

    /// Whether the CPU copy of the indexes is still there.
    #[cfg(test)]
    #[must_use]
    pub(crate) fn has_data(&self) -> bool {
        matches!(self.place, Place::Data(_))
    }

    /// The buffer of the indexes, once uploaded.
    #[must_use]
    fn buffer(&self) -> Option<BufferId> {
        match &self.place {
            Place::Buffer(buffer) | Place::Dynamic { buffer: Some(buffer), .. } => Some(buffer.id()),
            Place::Data(_) | Place::Dynamic { buffer: None, .. } => None,
        }
    }

    /// Writes the indexes to a buffer of `gpu` through `device`, unless
    /// they have one, and frees static data. Indexes that fail to upload stay
    /// for the next try.
    pub(crate) fn upload(&mut self, gpu: &mut dyn Gpu, device: &mut Device) -> Result<(), GpuError> {
        match &mut self.place {
            Place::Buffer(_) => Ok(()),
            Place::Data(data) => {
                let buffer = match data {
                    IndexData::Vec(indexes) => {
                        let padded = !indexes.len().is_multiple_of(2) && indexes.capacity() > indexes.len();
                        if padded {
                            indexes.push(0);
                        }
                        let uploaded = device.buffer(gpu, BufferUsage::Index, bytemuck::cast_slice(indexes));
                        if uploaded.is_err() && padded {
                            indexes.pop();
                        }
                        uploaded?
                    }
                    #[cfg(target_family = "wasm")]
                    IndexData::Host(bytes) => device.buffer_from_host(gpu, BufferUsage::Index, bytes)?,
                };
                self.place = Place::Buffer(buffer);
                Ok(())
            }
            Place::Dynamic { data, capacity, buffer, dirty } => {
                if let Some(existing) = buffer {
                    if *dirty {
                        if !data.is_empty() {
                            device.write(gpu, existing, bytemuck::cast_slice(data))?;
                        }
                        *dirty = false;
                    }
                    return Ok(());
                }
                if *capacity == 0 {
                    *dirty = false;
                    return Ok(());
                }
                let created = device.buffer_of_size(
                    gpu,
                    BufferUsage::Index,
                    bytemuck::cast_slice(data),
                    *capacity * size_of::<u16>(),
                )?;
                *buffer = Some(created);
                *dirty = false;
                Ok(())
            }
        }
    }
}

/// The indexes a draw binds: its own, or those it shares through the
/// context's store.
pub(crate) enum DrawIndexes {
    Own(Indexes),
    Shared(IndexBuffer),
}

impl From<Indexes> for DrawIndexes {
    fn from(indexes: Indexes) -> DrawIndexes {
        DrawIndexes::Own(indexes)
    }
}

impl From<IndexBuffer> for DrawIndexes {
    fn from(indexes: IndexBuffer) -> DrawIndexes {
        DrawIndexes::Shared(indexes)
    }
}

impl DrawIndexes {
    /// The draw's own indexes holding `indexes`.
    #[must_use]
    pub(crate) fn new(indexes: Vec<u16>) -> DrawIndexes {
        DrawIndexes::Own(Indexes::new(indexes))
    }

    /// The indexes, the draw's own or the store's.
    fn indexes<'a>(&'a self, context: &'a Context) -> Option<&'a Indexes> {
        match self {
            DrawIndexes::Own(indexes) => Some(indexes),
            DrawIndexes::Shared(shared) => context.indexes(shared),
        }
    }

    /// The number of indexes, which stays once the upload freed them.
    #[must_use]
    pub(crate) fn len(&self, context: &Context) -> usize {
        self.indexes(context).map_or(0, Indexes::len)
    }

    /// Whether the CPU copy of the indexes is still there.
    #[cfg(test)]
    pub(crate) fn has_data(&self, context: &Context) -> bool {
        self.indexes(context).is_some_and(Indexes::has_data)
    }

    /// Writes the indexes to a buffer of `gpu`, unless they have one.
    pub(crate) fn upload(&mut self, gpu: &mut dyn Gpu, context: &mut Context) -> Result<(), GpuError> {
        match self {
            DrawIndexes::Own(indexes) => indexes.upload(gpu, context.device()),
            DrawIndexes::Shared(shared) => context.upload_indexes(gpu, shared),
        }
    }

    /// The buffer of the indexes, once uploaded.
    #[must_use]
    pub(crate) fn buffer(&self, context: &Context) -> Option<BufferId> {
        self.indexes(context).and_then(Indexes::buffer)
    }

    /// Whether these indexes can be updated in place.
    #[must_use]
    pub(crate) fn is_dynamic(&self, context: &Context) -> bool {
        self.indexes(context).is_some_and(Indexes::is_dynamic)
    }

    /// What geometry made of the indexes holds: the store's indexes, which
    /// other draws share. The draw keeps its own.
    pub(crate) fn held(&self) -> Option<Held> {
        match self {
            DrawIndexes::Own(_) => None,
            DrawIndexes::Shared(shared) => Some(Held::Indexes(shared.clone())),
        }
    }
}
