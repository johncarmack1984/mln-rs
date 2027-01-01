//! Standalone sprite registration, worker preparation and renderer callbacks.
use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};

use mln_plugin::{
    DrawGroup, Error, PreparedSprite, Resources, Result, SpriteInstance, SpritePlugin, SpriteRenderCx, SpriteRequest,
    StyleImageInfo,
};
use mln_plugin_abi::wire::{WireSpriteInfo, WireSpriteRequest};
use mln_plugin_abi::{GuestOp, HostOp, decode_wire, encode_wire, pod};

use crate::convert::abi_err;
use crate::layer::RenderThreadBox;
use crate::layer::context::{AbiDrawGroup, AbiResources};
use crate::transport::{GuestRegistration, GuestReply, HostClient, ReplyBytes, next_guest_handle};

type Slot = Arc<Mutex<RenderThreadBox<Box<dyn SpriteInstance>>>>;
struct Registration<P> {
    plugin: P,
    instances: Mutex<BTreeMap<u64, Slot>>,
}

impl<P: SpritePlugin> GuestRegistration for Registration<P> {
    fn invoke(&self, host: HostClient, op: GuestOp, handle: u64, request: &[u8], payload: &[u8]) -> Result<GuestReply> {
        let poisoned = || Error::invalid_state("sprite instance table poisoned");
        match op {
            GuestOp::SpritePrepare => {
                let r: WireSpriteRequest = decode_wire(request).map_err(abi_err)?;
                let prepared = self.plugin.prepare(SpriteRequest {
                    name: &r.name,
                    options: &r.options,
                    data: r.file.then_some(payload),
                    density: r.density,
                })?;
                let (info, render, bytes) = match prepared {
                    PreparedSprite::Pixels { info, rgba } => (info, false, rgba),
                    PreparedSprite::Render { info, recipe } => (info, true, recipe),
                };
                let meta = WireSpriteInfo {
                    width: info.width,
                    height: info.height,
                    pixel_ratio: info.pixel_ratio,
                    sdf: info.sdf,
                    render,
                };
                Ok(GuestReply {
                    reply: ReplyBytes::Owned(encode_wire(&meta).map_err(abi_err)?),
                    payload: ReplyBytes::Owned(bytes),
                })
            }
            GuestOp::SpriteCreateInstance => {
                let m: WireSpriteInfo = decode_wire(request).map_err(abi_err)?;
                let info = StyleImageInfo { width: m.width, height: m.height, pixel_ratio: m.pixel_ratio, sdf: m.sdf };
                let instance = self.plugin.create_instance(info, payload)?;
                let id = next_guest_handle();
                self.instances
                    .lock()
                    .map_err(|_| poisoned())?
                    .insert(id, Arc::new(Mutex::new(RenderThreadBox(instance))));
                Ok(GuestReply::inline(&pod::encode_u64(id)))
            }
            GuestOp::SpriteRender => {
                let req = pod::SpriteRenderReqPod::from_bytes(request).map_err(abi_err)?;
                let slot = self
                    .instances
                    .lock()
                    .map_err(|_| poisoned())?
                    .get(&handle)
                    .cloned()
                    .ok_or_else(|| Error::invalid_argument("unknown sprite instance"))?;
                let mut res = AbiResources { host, handle: req.resources };
                let mut group = AbiDrawGroup::sprite(host, req.draws);
                let mut cx = SpriteRenderCx::new(
                    req.time_ns,
                    Resources::from_backend(&mut res),
                    DrawGroup::from_backend(&mut group),
                );
                slot.lock().map_err(|_| poisoned())?.0.render(&mut cx)?;
                let (pixels, delay) = cx.finish()?;
                let mut reply = delay.map_or_else(GuestReply::empty, |ns| GuestReply::inline(&pod::encode_u64(ns)));
                if let Some(pixels) = pixels {
                    reply.payload = ReplyBytes::Owned(pixels);
                }
                Ok(reply)
            }
            GuestOp::SpriteDestroyInstance => {
                let slot = self.instances.lock().map_err(|_| poisoned())?.remove(&handle);
                drop(slot);
                Ok(GuestReply::empty())
            }
            _ => Err(Error::unsupported("unsupported sprite operation")),
        }
    }
}

pub(crate) fn register<P: SpritePlugin>(host: HostClient, plugin: P) -> Result<()> {
    let name = plugin.name().to_owned();
    host.register(
        HostOp::RegisterSprite,
        name.as_bytes(),
        Arc::new(Registration { plugin, instances: Mutex::default() }),
    )?;
    Ok(())
}
