//! Standalone sprite preparation and renderer-owned draw callbacks.

use std::sync::Arc;

use mln_engine::draw::{Group, Resources};
use mln_engine::plugin::host::{SpriteProvider, SpriteRenderer, SpriteResult};
use mln_plugin::{PreparedSprite, SpriteRequest, StyleImageInfo};
use mln_plugin_abi::json::{SpriteInfoJson, SpriteRequestJson};
use mln_plugin_abi::{GuestOp, decode_json, encode_json, pod};
use mln_style::error::ErrorKind;

use super::resources::HostResources;
use super::{
    BorrowedEntry, CallScope, GuestTarget, HandleOwner, HostReply, abi_error, next_handle, parse_registration_target,
    with_registration,
};
use crate::error::Error;

pub(super) struct Plugin {
    name: String,
    registration: u64,
    target: Arc<GuestTarget>,
}

#[expect(clippy::needless_pass_by_value, reason = "map_err passes the error by value")]
fn native(e: Error) -> mln_plugin::Error {
    mln_plugin::Error::native(e.message())
}

impl SpriteProvider for Plugin {
    fn name(&self) -> &str {
        &self.name
    }
    fn prepare(&self, r: SpriteRequest<'_>) -> mln_plugin::Result<PreparedSprite> {
        let req = encode_json(&SpriteRequestJson {
            name: r.name.to_owned(),
            options: r.options.to_owned(),
            density: r.density,
            file: r.data.is_some(),
        })
        .map_err(abi_error)
        .map_err(native)?;
        self.target
            .invoke_isolated_with(
                GuestOp::SpritePrepare,
                self.registration,
                &req,
                r.data.unwrap_or_default(),
                |reply, data| {
                    let m: SpriteInfoJson = decode_json(reply).map_err(abi_error)?;
                    let info =
                        StyleImageInfo { width: m.width, height: m.height, pixel_ratio: m.pixel_ratio, sdf: m.sdf };
                    if data.len() > 64 * 1024 * 1024 {
                        return Err(Error::invalid_argument("sprite payload too large"));
                    }
                    Ok(if m.render {
                        PreparedSprite::Render { info, recipe: data.to_vec() }
                    } else {
                        PreparedSprite::Pixels { info, rgba: data.to_vec() }
                    })
                },
            )
            .map_err(native)
    }
    fn create(&self, info: StyleImageInfo, recipe: &[u8]) -> mln_plugin::Result<Box<dyn SpriteRenderer>> {
        let req = encode_json(&SpriteInfoJson {
            width: info.width,
            height: info.height,
            pixel_ratio: info.pixel_ratio,
            sdf: info.sdf,
            render: true,
        })
        .map_err(abi_error)
        .map_err(native)?;
        let id = self
            .target
            .invoke_isolated_with(GuestOp::SpriteCreateInstance, self.registration, &req, recipe, |reply, _| {
                pod::decode_u64(reply).map_err(abi_error)
            })
            .map_err(native)?;
        if id == 0 {
            return Err(mln_plugin::Error::invalid_argument("null sprite instance"));
        }
        Ok(Box::new(Instance {
            target: Arc::clone(&self.target),
            id,
            len: info.width as usize * info.height as usize * 4,
        }))
    }
}

struct Instance {
    target: Arc<GuestTarget>,
    id: u64,
    len: usize,
}
impl Drop for Instance {
    fn drop(&mut self) {
        if !crate::process_exit::exiting() {
            crate::export::catch_and_log(|| {
                let _ = self.target.invoke_isolated(GuestOp::SpriteDestroyInstance, self.id, &[], &[]);
            });
        }
    }
}
impl SpriteRenderer for Instance {
    fn render(
        &mut self,
        time_ns: Option<i64>,
        res: &mut Resources<'_>,
        group: &mut Group,
    ) -> mln_plugin::Result<SpriteResult> {
        let allocator = HostResources::from_sprite(res);
        let scope = CallScope::enter();
        let resources = scope.register(BorrowedEntry::Resources(core::ptr::from_ref(&allocator)));
        let draws = scope.register(BorrowedEntry::SpriteGroup(core::ptr::from_mut(group)));
        let req = pod::SpriteRenderReqPod { resources, draws, time_ns }.to_bytes();
        self.target
            .invoke_scoped_with(&scope, GuestOp::SpriteRender, self.id, &req, &[], |reply, data| {
                if !data.is_empty() && data.len() != self.len {
                    return Err(Error::invalid_argument("invalid sprite frame size"));
                }
                let delay = if reply.is_empty() { None } else { Some(pod::decode_u64(reply).map_err(abi_error)?) };
                Ok(SpriteResult { pixels: (!data.is_empty()).then(|| data.to_vec()), delay })
            })
            .map_err(native)
    }
}

pub(super) fn register(owner: HandleOwner, req: &[u8], payload: &[u8]) -> Result<HostReply, Error> {
    let name = std::str::from_utf8(req).map_err(|_| Error::invalid_argument("invalid sprite type"))?.to_owned();
    mln_engine::RegistryBuilder::validate_sprite_type(&name).map_err(super::plugin_error)?;
    let registration = next_handle();
    let target = parse_registration_target(owner, payload, registration, true)?;
    let check = |builder: &mln_engine::RegistryBuilder, staged: &super::StagedLoad, name: &str| {
        if builder.has_sprite_type(name) || staged.sprites.iter().any(|sprite| sprite.name == name) {
            return Err(Error::new(ErrorKind::AlreadyExists, format!("sprite type '{name}' already registered")));
        }
        Ok(())
    };
    with_registration(|builder, staged| check(builder, staged, &name))?;
    Ok(HostReply::reply(pod::encode_u64(registration).to_vec()).with_on_commit(move || {
        with_registration(|builder, staged| {
            check(builder, staged, &name)?;
            target.accept();
            staged.targets.push(Arc::clone(&target));
            staged.sprites.push(Plugin { name, registration, target });
            Ok(())
        })
    }))
}
