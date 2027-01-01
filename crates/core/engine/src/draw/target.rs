//! Textures of a layer's own that its draws draw into ahead of a frame and
//! that its other draws sample: [`Target`]s.
//!
//! A layer makes a target of a size and a clear color
//! ([`Resources::target`]) and keeps it. In a frame it pushes the
//! draws into the target into the target's group of its draws
//! ([`Draws::target`](crate::draw::draws::Draws::target)), and binds the
//! target's [`texture`](Target::texture) to the draws that sample it. The
//! engine makes the target's texture, and the depth it draws with, of its
//! size; clears it to its clear color and draws the group into it before the frame, or the
//! drape, whose draws sample it; and keeps whether it holds what was drawn
//! into it ([`Target::holds`]), so that a layer whose target holds the same
//! from frame to frame draws into it once.

use mln_gfx::gpu::{ColorAttachment, Gpu, GpuError, LoadOp, Scissor, TargetFormats, TextureFormat};
use mln_gfx::texture2d::{SamplerState, texture_format};
use mln_gfx::types::{TextureChannelDataType, TextureFilterType, TexturePixelType, TextureWrapType};
use mln_gfx::{Rgba, Size};

use crate::draw::context::Context;
use crate::draw::resources::Resources;
use crate::draw::store::{Shared, TargetKey, Texture};
use crate::draw::texture2d::Texture2D;
use crate::render::paint_parameters::{OpenPass, PaintParameters};
use crate::render::pass::Pass;

/// A texture that a layer's draws draw into ahead of the frame, which its
/// other draws sample: a handle of the target in the context's store, which
/// stays while a clone of the handle does.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Target {
    key: Shared<TargetKey>,
    texture: Texture,
}

/// What the context keeps of a [`Target`].
pub(crate) struct TargetObjects {
    size: Size,
    /// The color the target clears to before its draws.
    clear: Rgba,
    /// Whether the target holds what the draws into it drew, as
    /// [`Target::holds`] says.
    holds: bool,
    /// Whether the frame drew into the target without failing.
    drawn: bool,
}

impl Target {
    /// See [`Resources::target`]: of the type the backend draws into for
    /// `kind` ([`Context::render_target_type`]).
    pub(crate) fn new(context: &mut Context, size: Size, kind: TextureChannelDataType, clear: Rgba) -> Target {
        let format = texture_format(TexturePixelType::Rgba, context.render_target_type(kind));
        Target::with_format(context, size, format, clear)
    }

    /// See [`Resources::target_with_format`].
    pub(crate) fn with_format(context: &mut Context, size: Size, format: TextureFormat, clear: Rgba) -> Target {
        let texture = context.add_texture_with(|texture| {
            texture.set_size(size);
            texture.set_format(format);
            texture.set_render_target();
            texture.set_sampler(SamplerState {
                filter: TextureFilterType::Linear,
                wrap_u: TextureWrapType::Clamp,
                wrap_v: TextureWrapType::Clamp,
                ..SamplerState::default()
            });
        });
        let key = context.add_target(TargetObjects { size, clear, holds: false, drawn: false });
        Target { key, texture }
    }

    pub(crate) fn key(&self) -> &Shared<TargetKey> {
        &self.key
    }

    /// The texture the target's draws draw into, which draws sample. It is
    /// the same through a change of the target's size.
    #[must_use]
    pub fn texture(&self) -> &Texture {
        &self.texture
    }

    /// Makes the target of `size` from now on: of another size, it then
    /// holds nothing.
    pub fn set_size(&self, res: &mut Resources<'_>, size: Size) {
        let context = &mut *res.context;
        let Some(objects) = context.target_mut(self).filter(|objects| objects.size != size) else {
            return;
        };
        *objects = TargetObjects { size, clear: objects.clear, holds: false, drawn: false };
        if let Some(mut texture) = context.texture_mut(&self.texture) {
            texture.set_size(size);
        }
    }

    /// The format of the target's texture, if it is still in the context's
    /// store.
    #[must_use]
    pub fn format(&self, res: &Resources<'_>) -> Option<TextureFormat> {
        res.context.texture(&self.texture).map(Texture2D::format)
    }

    /// Whether the target holds what draws drew into it: from the frame
    /// whose draws into it were written, until a frame fails to draw them,
    /// or the target changes size.
    #[must_use]
    pub fn holds(&self, res: &Resources<'_>) -> bool {
        res.context.target(self).is_some_and(|objects| objects.holds)
    }

    /// Clears the target to its clear color and its depth to 1, and runs
    /// `draw` with `parameters` into the target in the opaque pass and then
    /// the translucent one, each as the first layer of a frame of its own,
    /// outside any other pass, through `gpu`, the context's. `draw` returns
    /// whether its draws didn't fail. A target that draws without failing
    /// holds what it drew once the frame is done
    /// ([`Context::end_targets`]).
    pub(crate) fn render(
        &self,
        gpu: &mut dyn Gpu,
        parameters: &mut PaintParameters<'_>,
        mut draw: impl FnMut(&mut dyn Gpu, &mut PaintParameters<'_>) -> bool,
    ) {
        let pass = match self.pass(gpu, parameters.context) {
            Ok(pass) => pass,
            Err(error) => {
                parameters.context.fail(format!("Beginning a render target's pass failed: {error}"));
                return;
            }
        };
        let state = crate::render::paint_parameters::PassState::new(
            Pass::Opaque,
            crate::render::paint_parameters::LayerDepthLayout::for_groups(1, parameters.needs_horizon_depth_span()),
            Scissor::whole(pass.size),
        );
        let result = parameters.with_pass(gpu, pass, state, |gpu, parameters| {
            let mut drawn = true;
            for pass in [Pass::Opaque, Pass::Translucent] {
                parameters.pass_state.pass = pass;
                parameters.pass_state.current_layer = 0;
                drawn &= draw(gpu, parameters);
            }
            drawn
        });
        let drawn = match result {
            Ok(drawn) => drawn,
            Err(error) => {
                parameters.context.fail(format!("Rendering a render target's pass failed: {error}"));
                false
            }
        };
        if let Some(objects) = parameters.context.target_mut(self) {
            objects.drawn = drawn;
        }
    }

    /// The pass that clears the target to its clear color, making its texture
    /// through `gpu`, the context's.
    fn pass(&self, gpu: &mut dyn Gpu, context: &mut Context) -> Result<OpenPass, GpuError> {
        let (color, format, size) = self.color_attachment(gpu, context)?;
        Ok(OpenPass {
            label: "render target",
            color: Some(color),
            depth_stencil: None,
            size,
            targets: TargetFormats::single(Some(format), None),
        })
    }
}

impl Target {
    /// The target's texture as a pass's color attachment that clears it to
    /// its clear color, with its format and size, making the texture
    /// through `gpu`, the context's.
    pub(crate) fn color_attachment(
        &self,
        gpu: &mut dyn Gpu,
        context: &mut Context,
    ) -> Result<(ColorAttachment, TextureFormat, Size), GpuError> {
        let texture = context.create_texture(gpu, &self.texture)?;
        let format = context.texture(&self.texture).ok_or_else(|| GpuError::unknown_id("texture"))?.format();
        let objects = context.target(self).ok_or_else(|| GpuError::unknown_id("render target"))?;
        Ok((ColorAttachment::stored(texture, LoadOp::Clear(objects.clear)), format, objects.size))
    }
}

impl TargetObjects {
    /// Marks the target as holding what the frame's draws into it draw,
    /// until the frame ends without drawing them.
    pub(crate) fn declare(&mut self) {
        self.holds = true;
        self.drawn = false;
    }

    /// Ends the frame of the target: it holds what the frame drew into it
    /// if the frame drew it, and `submitted`, its work reached the GPU.
    pub(crate) fn end(&mut self, submitted: bool) {
        self.holds = self.drawn && submitted;
        self.drawn = false;
    }
}
