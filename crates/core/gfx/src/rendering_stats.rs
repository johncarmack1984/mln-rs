/// Counters of the rendering backend. The `num_*` and `mem_*` counters of
/// buffers, textures and frame buffers count the live resources; `total_*`,
/// `*_updates`, `*_bytes`, `num_frames`, `num_created_textures` and the
/// stencil counters grow over the context's life, in 64 bits on every target.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct RenderingStats {
    /// Frame CPU encoding time (seconds).
    pub encoding_time: f64,
    /// Frame CPU rendering time (seconds).
    pub rendering_time: f64,
    /// Number of frames rendered.
    pub num_frames: u64,
    /// Draw calls executed during the most recent frame.
    pub num_draw_calls: i32,
    /// Draw calls executed during all the frames.
    pub total_draw_calls: u64,
    /// Textures created.
    pub num_created_textures: u64,
    /// Live textures.
    pub num_active_textures: i32,
    /// Net texture bindings.
    pub num_texture_bindings: i32,
    /// Times a texture was updated.
    pub num_texture_updates: u64,
    /// Bytes written in texture updates.
    pub texture_update_bytes: u64,
    /// Buffers created.
    pub total_buffers: u64,
    /// Backend buffer objects created.
    pub total_buffer_objs: u64,
    /// Times a buffer was updated.
    pub buffer_updates: u64,
    /// Times a backend buffer object was updated.
    pub buffer_obj_updates: u64,
    /// Bytes written in buffer updates.
    pub buffer_update_bytes: u64,
    /// Live buffers of every kind.
    pub num_buffers: i32,
    /// Live offscreen frame buffers.
    pub num_frame_buffers: i32,
    /// Live index buffers.
    pub num_index_buffers: i32,
    /// Bytes written in index buffer updates.
    pub index_update_bytes: u64,
    /// Live vertex buffers.
    pub num_vertex_buffers: i32,
    /// Bytes written in vertex buffer updates.
    pub vertex_update_bytes: u64,
    /// Live uniform and storage buffers.
    pub num_uniform_buffers: i32,
    /// Times a uniform or storage buffer was updated.
    pub num_uniform_updates: u64,
    /// Bytes written in uniform and storage buffer updates.
    pub uniform_update_bytes: u64,
    /// Bytes of the live textures.
    pub mem_textures: usize,
    /// Bytes of the live buffers of every kind.
    pub mem_buffers: usize,
    /// Bytes of the live index buffers.
    pub mem_index_buffers: usize,
    /// Bytes of the live vertex buffers.
    pub mem_vertex_buffers: usize,
    /// Bytes of the live uniform and storage buffers.
    pub mem_uniform_buffers: usize,
    /// Stencil buffer clears.
    pub stencil_clears: u64,
    /// Stencil buffer updates.
    pub stencil_updates: u64,
    /// What the drapes of 3D terrain hold, and what the most recent frame
    /// drew of them.
    pub terrain: TerrainStats,
}

impl RenderingStats {
    /// Counts `draws` draw calls of the current frame.
    pub fn count_draws(&mut self, draws: u32) {
        self.num_draw_calls = self.num_draw_calls.saturating_add_unsigned(draws);
        self.total_draw_calls += u64::from(draws);
    }
}

/// What the drapes of 3D terrain hold after the most recent frame, and what
/// that frame drew of them: all zero for a frame without terrain. Its byte
/// counts are of what the drapes hold now, as the `mem_*` counters of
/// [`RenderingStats`] are; a depth and stencil texture counts 4 bytes a
/// texel, though a backend may store it in more.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TerrainStats {
    /// Drapes whose textures are made: one for each terrain tile and stack
    /// whose layers draw something there.
    pub drapes: usize,
    /// Drapes drawn during the most recent frame, each followed by the
    /// generation of its mips. The others kept what they last drew.
    pub drapes_drawn: usize,
    /// Bytes of the drapes' textures, their mips included, and of the depth
    /// and stencil and composite textures they draw with.
    pub mem_drapes: usize,
}

#[cfg(test)]
mod tests {
    use super::*;

    // A context that renders for hours makes more draw calls than an `i32`
    // counts.
    #[test]
    fn draws_keep_counting_past_i32_max() {
        let mut stats = RenderingStats { total_draw_calls: 0x7fff_ffff, ..RenderingStats::default() };
        stats.count_draws(2);
        assert_eq!((stats.num_draw_calls, stats.total_draw_calls), (2, 0x8000_0001));
    }
}
