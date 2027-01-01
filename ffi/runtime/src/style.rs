//! The map handle's style commands: sources and their data, images,
//! layers, the light, the global state and transitions.

use std::sync::Arc;

use mln_builtins::{BuiltinSourcesExt, GeoJsonBuildJob, GeoJsonBuilt, GeoJsonSubmission};
pub use mln_builtins::{ImageSourceContent, SourceOptions};
pub use mln_engine::map::LayerInfo;
use mln_style::error::Error;
use mln_style::geo::LatLng;
use mln_style::image::StyleImage;

use crate::completion::Reply;
use crate::map::{Applied, Map, MapEntry, MapId, apply_command, flush, missing_map};
use crate::runtime::{Background, Outbox, RuntimeCore, post};

/// Whether a video source's video plays or pauses.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VideoPlayback {
    Playing,
    Paused,
}

/// Changes to a video source for [`Map::update_video_source`].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct VideoSourceUpdate {
    pub coordinates: Option<[LatLng; 4]>,
    pub playback: Option<VideoPlayback>,
    pub position: Option<std::time::Duration>,
}

/// Cancels the GeoJSON data that waits for sources that left the style.
pub(crate) fn reconcile(entry: &mut MapEntry, outbox: &mut Outbox) {
    for resolver in entry.geojson_updates.reconcile(&entry.map) {
        outbox.resolve(resolver, Err(Error::cancelled("the source left the style before its data was ready")));
    }
}

/// Cancels the GeoJSON data that waits for a released map's sources, before
/// its release completes.
pub(crate) fn release(entry: &mut MapEntry, outbox: &mut Outbox) {
    for resolver in entry.geojson_updates.drain_all() {
        outbox.resolve(resolver, Err(Error::cancelled("the map was released before the data was ready")));
    }
}

impl Map {
    // MARK: - Global state

    /// Sets the value `name` that the style's `global-state` expressions
    /// read, from JSON. See `Style::set_global_state_property_json`.
    pub fn set_global_state_property(
        &self,
        name: impl Into<String>,
        input: impl Into<mln_wire::json::JsonInput>,
        reply: Reply<Applied>,
    ) -> Result<(), Error> {
        let (name, input) = (name.into(), input.into());
        self.command(reply, move |map| map.set_global_state_property(&name, &input))
    }

    /// The style's global state as a JSON object.
    pub fn global_state(&self, reply: Reply<String>) -> Result<(), Error> {
        self.query(reply, |map| Ok(map.style().global_state_json()))
    }

    /// Invalidates host-dependent (`Dependency::HOST`) expression functions so
    /// affected layers re-evaluate and affected sources re-lay out. An empty
    /// list invalidates all host-dependent functions.
    pub fn invalidate_expression_functions(&self, names: Vec<String>, reply: Reply<Applied>) -> Result<(), Error> {
        self.command(reply, move |map| {
            if names.is_empty() {
                map.invalidate_expression_functions(None);
            } else {
                let refs: Vec<&str> = names.iter().map(String::as_str).collect();
                map.invalidate_expression_functions(Some(&refs));
            }
            Ok(())
        })
    }

    /// Non-fatal warnings collected while parsing the currently loaded style
    /// document, serialized as a JSON array of strings.
    pub fn style_warnings_json(&self, reply: Reply<String>) -> Result<(), Error> {
        self.query(reply, |map| {
            let warnings = map.style().warnings();
            let mut out = String::from("[");
            for (index, warning) in warnings.iter().enumerate() {
                if index > 0 {
                    out.push(',');
                }
                mln_wire::json::write_string(&mut out, warning);
            }
            out.push(']');
            Ok(out)
        })
    }

    // MARK: - Sources

    /// A source of the style as a style JSON source object, or `None` when
    /// the style has no such source. See `Source::serialize`.
    pub fn style_source_json(&self, source_id: impl Into<String>, reply: Reply<Option<String>>) -> Result<(), Error> {
        let source_id = source_id.into();
        self.query(reply, move |map| Ok(map.source_json(&source_id)))
    }

    /// The style's sources as a JSON object of each source's style JSON by
    /// its ID, in style order.
    pub fn style_sources_json(&self, reply: Reply<String>) -> Result<(), Error> {
        self.query(reply, |map| Ok(map.sources_json()))
    }

    /// Changes the settings of a source that `options` sets. Completes with
    /// [`ErrorKind::InvalidArgument`](mln_style::error::ErrorKind), and changes
    /// nothing, when it sets synchronous tiling on a source that isn't a
    /// GeoJSON source.
    pub fn set_style_source_options(
        &self,
        source_id: impl Into<String>,
        options: SourceOptions,
        reply: Reply<Applied>,
    ) -> Result<(), Error> {
        let source_id = source_id.into();
        self.command(reply, move |map| map.set_style_source_options(&source_id, options))
    }

    /// Refreshes the selected tiles of an application-provided source.
    pub fn invalidate_source_tiles(
        &self,
        id: String,
        selection: mln_engine::source::TileSelection,
        reply: Reply<Applied>,
    ) -> Result<(), Error> {
        self.command(reply, move |map| map.invalidate_source_tiles(&id, selection))
    }

    // MARK: - GeoJSON sources

    /// Makes a GeoJSON source load its data from `url`. Data that a
    /// [`set_geojson_source_data`](Self::set_geojson_source_data) sent before
    /// and that isn't ready yet is cancelled.
    pub fn set_geojson_source_url(
        &self,
        source_id: impl Into<String>,
        url: impl Into<String>,
        reply: Reply<Applied>,
    ) -> Result<(), Error> {
        let (source_id, url) = (source_id.into(), url.into());
        self.send(
            reply,
            move |entry, outbox| {
                entry.map.set_geojson_source_url(&source_id, url)?;
                if let Some(resolver) = entry.geojson_updates.cancel_waiting(&source_id) {
                    outbox.resolve(resolver, Err(Error::cancelled("the source's URL replaced its data")));
                }
                Ok(())
            },
            |(), entry| entry.applied(),
        )
    }

    /// Replaces the data of a GeoJSON source with the GeoJSON text `json`, a
    /// feature collection, feature or geometry.
    ///
    /// The runtime's thread parses the data, and a background thread prepares
    /// it with the source's options; the command completes once the source
    /// holds it. Later commands don't wait for it. While the source is still
    /// preparing earlier data, only the newest data waits to follow it. With
    /// synchronous tiling on, the command prepares the data before later
    /// commands run.
    ///
    /// Completes with [`ErrorKind::NotFound`](mln_style::error::ErrorKind) when
    /// the style has no such source, with `InvalidArgument` when it isn't a
    /// GeoJSON source, when `json` isn't GeoJSON, or when the source clusters
    /// and the data isn't a feature collection of points, and with `Cancelled`
    /// when newer data replaces it while it waits, or when the source's URL,
    /// its removal, a style load or the map's release replaces the source's
    /// data before it is ready.
    pub fn set_geojson_source_data(
        &self,
        source_id: impl Into<String>,
        input: impl Into<mln_wire::json::JsonInput>,
        reply: Reply<Applied>,
    ) -> Result<(), Error> {
        let (source_id, input) = (source_id.into(), input.into());
        self.post(reply, move |core, outbox, id, sequence, resolver| {
            if !core.maps.contains_key(&id) {
                return outbox.resolve(resolver, Err(missing_map()));
            }
            let background = core.background();
            apply_command(
                core,
                id,
                sequence,
                outbox,
                move |entry, outbox| match entry.geojson_updates.submit(&mut entry.map, &source_id, &input, resolver) {
                    Ok(GeoJsonSubmission::Installed { callback, cancelled }) => {
                        for superseded in cancelled {
                            outbox.resolve(superseded, Err(Error::cancelled("newer data for the source replaced it")));
                        }
                        Some(callback)
                    }
                    Ok(GeoJsonSubmission::Start { job, cancelled }) => {
                        for stale in cancelled {
                            outbox.resolve(
                                stale,
                                Err(Error::cancelled("the source left the style before its data was ready")),
                            );
                        }
                        spawn_geojson_build(id, job, background);
                        None
                    }
                    Ok(GeoJsonSubmission::Queued { superseded }) => {
                        if let Some(replaced) = superseded {
                            outbox.resolve(replaced, Err(Error::cancelled("newer data for the source replaced it")));
                        }
                        None
                    }
                    Err((error, resolver)) => {
                        outbox.resolve(resolver, Err(error));
                        None
                    }
                },
                |_, installed, applied, outbox| {
                    if let Some(resolver) = installed {
                        outbox.resolve(resolver, Ok(applied));
                    }
                },
            );
        })
    }

    // MARK: - Images

    /// Adds `image` to the style, or replaces the image with its ID.
    pub fn set_style_image(&self, image: StyleImage, reply: Reply<Applied>) -> Result<(), Error> {
        self.command(reply, move |map| map.set_style_image(image))
    }

    /// Publishes a frame without replacing the style image.
    pub fn update_style_image(
        &self,
        id: String,
        frame: mln_engine::image::ImageFrame,
        reply: Reply<Applied>,
    ) -> Result<(), Error> {
        self.command(reply, move |map| map.update_style_image(&id, frame))
    }

    /// Publishes frames of several images together. A rejected call
    /// publishes none of them.
    pub fn update_style_images(
        &self,
        frames: Vec<(String, mln_engine::image::ImageFrame)>,
        reply: Reply<Applied>,
    ) -> Result<(), Error> {
        self.command(reply, move |map| map.update_style_images(frames))
    }

    /// Publishes frames for dynamic style images and empty image sources
    /// together in one atomic update. A rejected call publishes none of them.
    pub fn update_dynamic_frames(
        &self,
        frames: Vec<(mln_engine::image::DynamicImageTarget, mln_engine::image::ImageFrame)>,
        reply: Reply<Applied>,
    ) -> Result<(), Error> {
        self.command(reply, move |map| map.update_dynamic_frames(frames))
    }

    /// Like [`update_dynamic_frames`](Self::update_dynamic_frames), invoking
    /// `build` only once the map and runtime are verified live so the caller
    /// never transfers ownership on a synchronous failure.
    pub fn update_dynamic_frames_with(
        &self,
        reply: Reply<Applied>,
        build: impl FnOnce() -> Vec<(mln_engine::image::DynamicImageTarget, mln_engine::image::ImageFrame)>,
    ) -> Result<(), Error> {
        self.command_with(reply, move || {
            let frames = build();
            move |map: &mut mln_engine::Map| map.update_dynamic_frames(frames)
        })
    }

    /// Removes an image from the style. Completes with
    /// [`ErrorKind::NotFound`](mln_style::error::ErrorKind) when the style has no
    /// such image.
    pub fn remove_style_image(&self, image_id: impl Into<String>, reply: Reply<Applied>) -> Result<(), Error> {
        let image_id = image_id.into();
        self.command(reply, move |map| map.remove_style_image(&image_id))
    }

    /// An image of the style, or `None` when the style has no such image.
    pub fn style_image(&self, image_id: impl Into<String>, reply: Reply<Option<Arc<StyleImage>>>) -> Result<(), Error> {
        let image_id = image_id.into();
        self.query(reply, move |map| Ok(map.style().image(&image_id).cloned()))
    }

    // MARK: - Image sources

    /// Changes what `coordinates` and `content` give of an image source: its
    /// corners, clockwise from the top left, and its image. Completes with
    /// [`ErrorKind::InvalidArgument`](mln_style::error::ErrorKind), and
    /// changes nothing, when the source isn't an image source.
    pub fn update_image_source(
        &self,
        source_id: impl Into<String>,
        coordinates: Option<[LatLng; 4]>,
        content: Option<ImageSourceContent>,
        reply: Reply<Applied>,
    ) -> Result<(), Error> {
        let source_id = source_id.into();
        self.command(reply, move |map| map.update_image_source(&source_id, coordinates, content))
    }

    /// Changes what `update` sets of a video source: its corners, whether its
    /// video plays or pauses, and its playback position. Completes with
    /// [`ErrorKind::InvalidArgument`](mln_style::error::ErrorKind), and
    /// changes nothing, when the source isn't a video source.
    pub fn update_video_source(
        &self,
        source_id: impl Into<String>,
        update: VideoSourceUpdate,
        reply: Reply<Applied>,
    ) -> Result<(), Error> {
        let source_id = source_id.into();
        self.command(reply, move |map| {
            if !map.style_document_loaded() {
                return Err(Error::invalid_state("style is not loaded"));
            }
            let Some(source) = map.source(&source_id) else {
                return Err(Error::not_found(format!("source \"{source_id}\" does not exist")));
            };
            if mln_style::source::SourceData::<mln_style::sources::VideoSourceType>::recover(source).is_none() {
                return Err(Error::invalid_argument(format!("source \"{source_id}\" is not a video source")));
            }
            // Accept the whole command before issuing any controls. A decoder
            // failure during a seek belongs to playback and future commands.
            if update.playback.is_some() || update.position.is_some() {
                let player = map.video_player(&source_id)?;
                if update.playback == Some(VideoPlayback::Paused) {
                    player.pause();
                }
                if let Some(position) = update.position {
                    player.seek(position);
                }
                if update.playback == Some(VideoPlayback::Playing) {
                    player.play();
                }
            }
            if let Some(coordinates) = update.coordinates {
                map.edit_loaded_style(|style| {
                    style.apply(mln_style::sources::VideoSourceType::set_coordinates(source_id.clone(), coordinates))
                })?;
            }
            Ok(())
        })
    }

    // MARK: - Layers

    /// The style's layers, from bottom to top.
    pub fn style_layers(&self, reply: Reply<Vec<LayerInfo>>) -> Result<(), Error> {
        self.query(reply, |map| Ok(map.layer_infos()))
    }

    /// Moves a layer below `before_layer_id`, or above every layer. See
    /// `Style::move_layer` for the errors.
    pub fn move_style_layer(
        &self,
        layer_id: impl Into<String>,
        before_layer_id: Option<String>,
        reply: Reply<Applied>,
    ) -> Result<(), Error> {
        let layer_id = layer_id.into();
        self.command(reply, move |map| map.move_style_layer(&layer_id, before_layer_id.as_deref()))
    }
}

fn spawn_geojson_build(map_id: MapId, job: Box<GeoJsonBuildJob>, background: Background) {
    let next = background.clone();
    background.pool.spawn(move || {
        let built = job.build();
        post(&background.queue, move |core, outbox| {
            install_geojson(core, map_id, built, next, outbox);
        });
    });
}

fn install_geojson(
    core: &mut RuntimeCore,
    map_id: MapId,
    built: GeoJsonBuilt,
    background: Background,
    outbox: &mut Outbox,
) {
    flush(core, map_id, outbox);
    let Some(entry) = core.maps.get_mut(&map_id) else { return };
    let outcome = entry.geojson_updates.finish(&mut entry.map, built);
    if let Some(job) = outcome.next {
        spawn_geojson_build(map_id, job, background);
    }
    if let Some(cancelled) = outcome.cancelled_waiting {
        outbox.resolve(cancelled, Err(Error::cancelled("the source left the style")));
    }
    flush(core, map_id, outbox);
    let Some((resolver, installed)) = outcome.finished else { return };
    let Some(entry) = core.maps.get(&map_id) else { return };
    outbox.resolve(resolver, installed.map(|()| entry.applied()));
}
