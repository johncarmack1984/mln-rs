//! `style.h`: the sources, layers, images, light and global state of a map's
//! style.

use std::sync::Arc;

use ::mln_runtime::{Applied, ImageSourceContent, LayerInfo, SourceOptions};
use mln_style::bitmap::PremultipliedImage;
use mln_style::geo::{LatLng, LatLngBounds};
use mln_style::image::{ImageContent, StyleImage, StyleImageSource, TextFit};
use mln_style::size::Size;

use crate::buffer::LentText;
use crate::completion::{self, CompletionValue, PendingCompletion};
use crate::error::Error;
use crate::generated::abi::{
    KNOWN_IMAGE_SOURCE_OPTION_FIELDS, KNOWN_STYLE_IMAGE_OPTION_FIELDS, KNOWN_STYLE_SOURCE_OPTION_FIELDS,
};
use crate::generated::types::{
    MLN_IMAGE_SOURCE_OPTION_COORDINATES, MLN_IMAGE_SOURCE_OPTION_IMAGE, MLN_IMAGE_SOURCE_OPTION_URL,
    MLN_STYLE_IMAGE_INFO_CONTENT, MLN_STYLE_IMAGE_INFO_TEXT_FIT_HEIGHT, MLN_STYLE_IMAGE_INFO_TEXT_FIT_WIDTH,
    MLN_STYLE_IMAGE_OPTION_CONTENT, MLN_STYLE_IMAGE_OPTION_KEEP_UNUSED, MLN_STYLE_IMAGE_OPTION_PIXEL_RATIO,
    MLN_STYLE_IMAGE_OPTION_SDF, MLN_STYLE_IMAGE_OPTION_STRETCH_X, MLN_STYLE_IMAGE_OPTION_STRETCH_Y,
    MLN_STYLE_IMAGE_OPTION_TEXT_FIT_HEIGHT, MLN_STYLE_IMAGE_OPTION_TEXT_FIT_WIDTH,
    MLN_STYLE_IMAGE_TEXT_FIT_PROPORTIONAL, MLN_STYLE_IMAGE_TEXT_FIT_STRETCH_ONLY,
    MLN_STYLE_IMAGE_TEXT_FIT_STRETCH_OR_SHRINK, MLN_STYLE_LAYER_VISIBILITY_NONE, MLN_STYLE_LAYER_VISIBILITY_VISIBLE,
    MLN_STYLE_SOURCE_OPTION_SYNCHRONOUS_TILING, MLN_STYLE_SOURCE_OPTION_VOLATILE, mln_buffer_view, mln_completion,
    mln_diagnostic, mln_image_content, mln_image_source_options, mln_image_stretch, mln_json_document, mln_lat_lng,
    mln_lat_lng_bounds, mln_map, mln_premultiplied_rgba8_image, mln_status, mln_style_image_info,
    mln_style_image_options, mln_style_image_text_fit, mln_style_layer_info, mln_style_source_options,
};
use crate::map::{self, JsonDocument, command, query};
use crate::{abi, buffer, geo};

// MARK: - Inputs

/// The text of a view that must hold at least one byte, as IDs, URLs and
/// JSON must.
///
/// # Safety
///
/// As for [`buffer::text`].
pub(crate) unsafe fn required_text(view: mln_buffer_view, name: &str) -> Result<String, Error> {
    if view.size == 0 {
        return Err(Error::invalid_argument(format!("{name} must not be empty")));
    }
    // SAFETY: the caller's contract.
    unsafe { buffer::text(view, name) }.map(str::to_owned)
}

/// The text of a view that may be empty, as `None` when it is.
///
/// # Safety
///
/// As for [`buffer::text`].
pub(crate) unsafe fn optional_text(view: mln_buffer_view, name: &str) -> Result<Option<String>, Error> {
    // SAFETY: the caller's contract.
    let text = unsafe { buffer::text(view, name) }?;
    Ok(Some(text).filter(|text| !text.is_empty()).map(str::to_owned))
}

/// Fails a command in its place among the map's commands: the call
/// succeeds, and the completion reports `error` once the commands sent
/// before it have run. For inputs that the headers say a command, rather
/// than its call, refuses.
///
/// # Safety
///
/// `completion` is null or valid for the header's use of it.
pub(crate) unsafe fn fail_in_order(map: mln_map, completion: *const mln_completion, error: Error) -> Result<(), Error> {
    let object = map::resolve(map)?;
    // SAFETY: the caller's contract.
    let pending = unsafe { PendingCompletion::optional(completion) }?;
    let handle = object.map.clone();
    let reply = completion::reply(pending, move |_| (Err::<(), _>(error), map::snapshot_generations(&handle)));
    object.map.with_core(|_| (), reply)?;
    Ok(())
}

/// Runs a command with a value that was checked after the arguments, so a
/// failure in `checked` settles through the completion in command order.
///
/// # Safety
///
/// `completion` is null or points to a readable completion descriptor.
pub(crate) unsafe fn command_with<T>(
    map: mln_map,
    completion: *const mln_completion,
    checked: Result<T, Error>,
    send: impl FnOnce(&::mln_runtime::Map, T, ::mln_runtime::Reply<Applied>) -> Result<(), mln_style::error::Error>,
) -> Result<(), Error> {
    match checked {
        // SAFETY: the caller's contract.
        Ok(value) => unsafe { command(map, completion, |map, reply| send(map, value, reply)) },
        // SAFETY: the caller's contract.
        Err(error) => unsafe { fail_in_order(map, completion, error) },
    }
}

/// Bounds whose corners are on the globe, southwest of each other, checked
/// in the command.
pub(crate) fn bounds(bounds: mln_lat_lng_bounds) -> Result<LatLngBounds, Error> {
    let southwest = geo::lat_lng(bounds.southwest)?;
    let northeast = geo::lat_lng(bounds.northeast)?;
    if southwest.latitude() > northeast.latitude() || southwest.longitude() > northeast.longitude() {
        return Err(Error::invalid_argument("bounds southwest must be less than or equal to northeast"));
    }
    Ok(LatLngBounds::hull(southwest, northeast))
}

/// A copy of a caller's image, with its rows packed.
///
/// # Safety
///
/// `image` is null or points to a readable image of the size it declares,
/// whose `pixels` hold `byte_length` readable bytes.
unsafe fn image(image: *const mln_premultiplied_rgba8_image) -> Result<PremultipliedImage, Error> {
    if image.is_null() {
        return Err(Error::invalid_argument("image must not be null"));
    }
    // SAFETY: the caller's contract, for the struct and its pixels.
    unsafe { packed_image(abi::read_sized(image)?) }
}

/// A copy of `image`, a caller's image, with its rows packed.
///
/// # Safety
///
/// `image.pixels` is null or holds `byte_length` readable bytes.
unsafe fn packed_image(image: mln_premultiplied_rgba8_image) -> Result<PremultipliedImage, Error> {
    if image.width == 0 || image.height == 0 {
        return Err(Error::invalid_argument("image dimensions must be positive"));
    }
    let row = usize::try_from(image.width).ok().and_then(|width| width.checked_mul(4));
    let Some(row) = row.filter(|row| u32::try_from(*row).is_ok()) else {
        return Err(Error::invalid_argument("image row byte length overflows"));
    };
    let stride = image.stride as usize;
    if stride < row {
        return Err(Error::invalid_argument("image stride must be at least width * 4"));
    }
    if image.pixels.is_null() {
        return Err(Error::invalid_argument("image pixels must not be null"));
    }
    let required = (image.height as usize - 1).checked_mul(stride).and_then(|rows| rows.checked_add(row));
    if required.is_none_or(|required| image.byte_length < required) {
        return Err(Error::invalid_argument("image byte_length is too small"));
    }
    // SAFETY: non-null, and `byte_length` readable bytes by the caller's
    // contract.
    let pixels = unsafe { core::slice::from_raw_parts(image.pixels, image.byte_length) };
    let mut packed = Vec::with_capacity(row * image.height as usize);
    for line in pixels.chunks(stride).take(image.height as usize) {
        packed.extend_from_slice(&line[..row]);
    }
    Ok(PremultipliedImage::from_vec(Size::new(image.width, image.height), packed))
}

/// The four corners of an image source, clockwise from the top left.
///
/// # Safety
///
/// `coordinates` is null or points to `count` readable coordinates.
unsafe fn corners(coordinates: *const mln_lat_lng, count: usize) -> Result<[LatLng; 4], Error> {
    if count != 4 {
        return Err(Error::invalid_argument("image source coordinate_count must be 4"));
    }
    // SAFETY: the caller's contract.
    let corners = unsafe { geo::lat_lngs(coordinates, count) }?;
    corners.try_into().map_err(|_| Error::invalid_argument("image source coordinate_count must be 4"))
}

fn text_fit(value: mln_style_image_text_fit, name: &str) -> Result<TextFit, Error> {
    match value {
        MLN_STYLE_IMAGE_TEXT_FIT_STRETCH_OR_SHRINK => Ok(TextFit::StretchOrShrink),
        MLN_STYLE_IMAGE_TEXT_FIT_STRETCH_ONLY => Ok(TextFit::StretchOnly),
        MLN_STYLE_IMAGE_TEXT_FIT_PROPORTIONAL => Ok(TextFit::Proportional),
        _ => Err(Error::invalid_argument(format!("{name} is invalid"))),
    }
}

fn from_text_fit(value: Option<TextFit>) -> mln_style_image_text_fit {
    match value {
        None | Some(TextFit::StretchOrShrink) => MLN_STYLE_IMAGE_TEXT_FIT_STRETCH_OR_SHRINK,
        Some(TextFit::StretchOnly) => MLN_STYLE_IMAGE_TEXT_FIT_STRETCH_ONLY,
        Some(TextFit::Proportional) => MLN_STYLE_IMAGE_TEXT_FIT_PROPORTIONAL,
    }
}

/// The stretch intervals of one axis: finite, each wider than nothing, in
/// increasing order without overlap. The map divides by their summed width.
///
/// # Safety
///
/// `stretches` is null or points to `count` readable intervals.
unsafe fn stretches(stretches: *const mln_image_stretch, count: usize, name: &str) -> Result<Vec<(f32, f32)>, Error> {
    if count == 0 {
        return Ok(Vec::new());
    }
    if stretches.is_null() {
        return Err(Error::invalid_argument(format!("{name} must not be null when its count is non-zero")));
    }
    // SAFETY: non-null, and the caller's contract.
    let stretches = unsafe { core::slice::from_raw_parts(stretches, count) };
    let mut last = f32::NEG_INFINITY;
    stretches
        .iter()
        .map(|stretch| {
            if !stretch.from.is_finite() || !stretch.to.is_finite() {
                return Err(Error::invalid_argument(format!("{name} intervals must be finite")));
            }
            if stretch.from >= stretch.to {
                return Err(Error::invalid_argument(format!("{name} intervals must have a positive width")));
            }
            if stretch.from < last {
                return Err(Error::invalid_argument(format!("{name} intervals must increase and must not overlap")));
            }
            last = stretch.to;
            Ok((stretch.from, stretch.to))
        })
        .collect()
}

/// A style image named `id` from a caller's image and options.
///
/// # Safety
///
/// `options` is null or valid for the header’s use of it.
unsafe fn style_image(
    id: String,
    pixels: StyleImageSource,
    options: *const mln_style_image_options,
) -> Result<StyleImage, Error> {
    let options = if options.is_null() {
        None
    } else {
        // SAFETY: the caller's contract.
        Some(unsafe { abi::read_sized(options) }?)
    };
    let fields = abi::Fields::new(
        options.map_or(0, |options| options.fields),
        KNOWN_STYLE_IMAGE_OPTION_FIELDS,
        "mln_style_image_options.fields",
    )?;
    let Some(options) = options else {
        return StyleImage::new(id, pixels, 1.0, false, Vec::new(), Vec::new(), None, None, None).map_err(Error::from);
    };
    let pixel_ratio = fields.get(MLN_STYLE_IMAGE_OPTION_PIXEL_RATIO, options.pixel_ratio).unwrap_or(1.0);
    if !pixel_ratio.is_finite() || pixel_ratio <= 0.0 {
        return Err(Error::invalid_argument("pixel_ratio must be finite and positive"));
    }
    // SAFETY: the caller's contract, for the intervals the fields name.
    let (stretch_x, stretch_y) = unsafe {
        (
            match fields.get(MLN_STYLE_IMAGE_OPTION_STRETCH_X, ()) {
                Some(()) => stretches(options.stretch_x, options.stretch_x_count, "stretch_x")?,
                None => Vec::new(),
            },
            match fields.get(MLN_STYLE_IMAGE_OPTION_STRETCH_Y, ()) {
                Some(()) => stretches(options.stretch_y, options.stretch_y_count, "stretch_y")?,
                None => Vec::new(),
            },
        )
    };
    let content = match fields.get(MLN_STYLE_IMAGE_OPTION_CONTENT, options.content) {
        None => None,
        Some(content) => {
            let insets = [content.left, content.top, content.right, content.bottom];
            if !insets.iter().all(|inset| inset.is_finite()) {
                return Err(Error::invalid_argument("content insets must be finite"));
            }
            if content.left > content.right || content.top > content.bottom {
                return Err(Error::invalid_argument("content insets must not run backwards"));
            }
            Some(ImageContent { left: content.left, top: content.top, right: content.right, bottom: content.bottom })
        }
    };
    let text_fit_width = fields
        .get(MLN_STYLE_IMAGE_OPTION_TEXT_FIT_WIDTH, options.text_fit_width)
        .map(|fit| text_fit(fit, "text_fit_width"))
        .transpose()?;
    let text_fit_height = fields
        .get(MLN_STYLE_IMAGE_OPTION_TEXT_FIT_HEIGHT, options.text_fit_height)
        .map(|fit| text_fit(fit, "text_fit_height"))
        .transpose()?;
    let sdf = fields.get(MLN_STYLE_IMAGE_OPTION_SDF, options.sdf).unwrap_or(false);
    let mut image =
        StyleImage::new(id, pixels, pixel_ratio, sdf, stretch_x, stretch_y, content, text_fit_width, text_fit_height)?;
    image.keep_unused = fields.get(MLN_STYLE_IMAGE_OPTION_KEEP_UNUSED, options.keep_unused).unwrap_or(false);
    Ok(image)
}

/// The settings that a caller's source options set.
///
/// # Safety
///
/// `options` is null or points to a readable struct of the size it declares,
/// whose members that `fields` marks are initialized.
unsafe fn source_options(options: *const mln_style_source_options) -> Result<SourceOptions, Error> {
    // SAFETY: the caller's contract.
    let raw = unsafe { abi::read_sized_uninit(options) }?;
    let options = raw.as_ptr();
    // SAFETY: `size` and `fields` are initialized in every caller's struct,
    // and each member below is read only when its bit marks it initialized.
    unsafe {
        let fields = abi::Fields::new(
            (&raw const (*options).fields).read(),
            KNOWN_STYLE_SOURCE_OPTION_FIELDS,
            "mln_style_source_options.fields",
        )?;
        Ok(SourceOptions {
            volatile: fields.read(MLN_STYLE_SOURCE_OPTION_VOLATILE, &raw const (*options).is_volatile),
            synchronous_tiling: fields
                .read(MLN_STYLE_SOURCE_OPTION_SYNCHRONOUS_TILING, &raw const (*options).synchronous_tiling),
        })
    }
}

/// The corners and image that a caller's image source options set.
///
/// # Safety
///
/// `options` is null or points to a readable struct of the size it declares,
/// whose members that `fields` marks are initialized and valid for the
/// header's use of them.
unsafe fn image_source_options(
    options: *const mln_image_source_options,
) -> Result<(Option<[LatLng; 4]>, Option<ImageSourceContent>), Error> {
    // SAFETY: the caller's contract.
    let raw = unsafe { abi::read_sized_uninit(options) }?;
    let options = raw.as_ptr();
    // SAFETY: `size` and `fields` are initialized in every caller's struct,
    // and each member below is read only when its bit marks it initialized.
    let (coordinates, url, image) = unsafe {
        let fields = abi::Fields::new(
            (&raw const (*options).fields).read(),
            KNOWN_IMAGE_SOURCE_OPTION_FIELDS,
            "mln_image_source_options.fields",
        )?;
        let coordinates = fields
            .read(MLN_IMAGE_SOURCE_OPTION_COORDINATES, &raw const (*options).coordinates)
            .zip(fields.read(MLN_IMAGE_SOURCE_OPTION_COORDINATES, &raw const (*options).coordinate_count));
        let url = fields.read(MLN_IMAGE_SOURCE_OPTION_URL, &raw const (*options).url);
        let image = fields.read(MLN_IMAGE_SOURCE_OPTION_IMAGE, &raw const (*options).image);
        (coordinates, url, image)
    };
    let coordinates = match coordinates {
        // SAFETY: the caller's contract.
        Some((coordinates, count)) => Some(unsafe { corners(coordinates, count) }?),
        None => None,
    };
    let content = match (url, image) {
        (Some(_), Some(_)) => {
            return Err(Error::invalid_argument("image source options must not set both a url and an image"));
        }
        // SAFETY: the caller's contract.
        (Some(url), None) => Some(ImageSourceContent::Url(unsafe { required_text(url, "url") }?)),
        // SAFETY: the caller's contract.
        (None, Some(image)) => Some(ImageSourceContent::Image(unsafe { packed_image(image) }?)),
        (None, None) => None,
    };
    Ok((coordinates, content))
}

// MARK: - Results

/// A layer and the text its `mln_style_layer_info` lends.
struct LentLayer {
    info: LayerInfo,
    id: LentText,
    layer_type: LentText,
    source_id: LentText,
    source_layer: LentText,
}

impl LentLayer {
    fn new(info: LayerInfo) -> Self {
        Self {
            id: LentText::new(&info.id),
            layer_type: LentText::new(&info.layer_type),
            source_id: LentText::new(info.source_id.as_deref().unwrap_or_default()),
            source_layer: LentText::new(info.source_layer.as_deref().unwrap_or_default()),
            info,
        }
    }

    fn item(&self) -> mln_style_layer_info {
        mln_style_layer_info {
            id: self.id.view(),
            type_: self.layer_type.view(),
            source_id: self.source_id.view(),
            source_layer: self.source_layer.view(),
            min_zoom: self.info.min_zoom.unwrap_or(f64::NEG_INFINITY),
            max_zoom: self.info.max_zoom.unwrap_or(f64::INFINITY),
            visibility: if self.info.visible {
                MLN_STYLE_LAYER_VISIBILITY_VISIBLE
            } else {
                MLN_STYLE_LAYER_VISIBILITY_NONE
            },
        }
    }
}

struct LentLayers(Vec<LentLayer>);

impl CompletionValue for LentLayers {
    type Item = mln_style_layer_info;

    fn lend<R>(&self, f: impl FnOnce(&[mln_style_layer_info]) -> R) -> R {
        let items: Vec<_> = self.0.iter().map(LentLayer::item).collect();
        f(&items)
    }
}

/// A style image, whose pixels and intervals its `mln_style_image_info`
/// lends.
struct LentImage {
    image: Arc<StyleImage>,
    stretch_x: Vec<mln_image_stretch>,
    stretch_y: Vec<mln_image_stretch>,
}

fn lend_stretches(stretches: &[mln_image_stretch]) -> *const mln_image_stretch {
    if stretches.is_empty() { core::ptr::null() } else { stretches.as_ptr() }
}

impl LentImage {
    fn new(image: Arc<StyleImage>) -> Self {
        let intervals = |stretches: &[(f32, f32)]| {
            stretches.iter().map(|&(from, to)| mln_image_stretch { from, to }).collect::<Vec<_>>()
        };
        Self { stretch_x: intervals(&image.stretch_x), stretch_y: intervals(&image.stretch_y), image }
    }

    fn item(&self) -> mln_style_image_info {
        let image = &self.image;
        let fields = image.content.map_or(0, |_| MLN_STYLE_IMAGE_INFO_CONTENT)
            | image.text_fit_width.map_or(0, |_| MLN_STYLE_IMAGE_INFO_TEXT_FIT_WIDTH)
            | image.text_fit_height.map_or(0, |_| MLN_STYLE_IMAGE_INFO_TEXT_FIT_HEIGHT);
        let content = image.content.unwrap_or_default();
        let pixels = image.pixels().map_or(&[][..], |pixels| pixels.data.as_slice());
        mln_style_image_info {
            width: image.size().width,
            height: image.size().height,
            fields,
            pixels: mln_buffer_view {
                data: if pixels.is_empty() { core::ptr::null() } else { pixels.as_ptr().cast() },
                size: pixels.len(),
            },
            stretch_x: lend_stretches(&self.stretch_x),
            stretch_x_count: self.stretch_x.len(),
            stretch_y: lend_stretches(&self.stretch_y),
            stretch_y_count: self.stretch_y.len(),
            content: mln_image_content {
                left: content.left,
                top: content.top,
                right: content.right,
                bottom: content.bottom,
            },
            text_fit_width: from_text_fit(image.text_fit_width),
            text_fit_height: from_text_fit(image.text_fit_height),
            pixel_ratio: image.pixel_ratio,
            sdf: image.sdf,
            keep_unused: image.keep_unused,
            dynamic: image.is_dynamic(),
        }
    }
}

struct LentImages(Option<LentImage>);

impl CompletionValue for LentImages {
    type Item = mln_style_image_info;

    fn lend<R>(&self, f: impl FnOnce(&[mln_style_image_info]) -> R) -> R {
        let items: Vec<_> = self.0.iter().map(LentImage::item).collect();
        f(&items)
    }
}

/// Text that a query may have none of.
struct OptionalText(Option<LentText>);

impl CompletionValue for OptionalText {
    type Item = mln_buffer_view;

    fn lend<R>(&self, f: impl FnOnce(&[mln_buffer_view]) -> R) -> R {
        match &self.0 {
            Some(text) => f(&[text.view()]),
            None => f(&[]),
        }
    }
}

fn optional_text_value(text: Option<&str>) -> OptionalText {
    OptionalText(text.map(LentText::new))
}

// MARK: - Global state

/// `mln_map_set_global_state_property()`.
///
/// # Safety
///
/// Each pointer is null or valid for the header's use of it.
#[unsafe(no_mangle)]
pub(crate) unsafe extern "C" fn mln_map_set_global_state_property(
    map: mln_map,
    property_name: mln_buffer_view,
    value: mln_buffer_view,
    completion: *const mln_completion,
    out_diagnostic: *mut mln_diagnostic,
) -> mln_status {
    export!(out_diagnostic, {
        // SAFETY: the caller's contract, for each view.
        let (name, value) =
            unsafe { (buffer::text(property_name, "property_name")?.to_owned(), required_text(value, "value")?) };
        // SAFETY: the caller's contract.
        unsafe { command(map, completion, |map, reply| map.set_global_state_property(name, value, reply)) }
    })
}

/// `mln_map_get_global_state()`.
///
/// # Safety
///
/// Each pointer is null or valid for the header's use of it.
#[unsafe(no_mangle)]
pub(crate) unsafe extern "C" fn mln_map_get_global_state(
    map: mln_map,
    completion: *const mln_completion,
    out_diagnostic: *mut mln_diagnostic,
) -> mln_status {
    export!(out_diagnostic, {
        // SAFETY: the caller's contract.
        unsafe { query(map, completion, ::mln_runtime::Map::global_state, |json| LentText::new(&json)) }
    })
}

// MARK: - Sources

/// `mln_map_add_style_source_json()`.
///
/// # Safety
///
/// Each pointer is null or valid for the header's use of it.
#[unsafe(no_mangle)]
pub(crate) unsafe extern "C" fn mln_map_add_style_source_json(
    map: mln_map,
    source_id: mln_buffer_view,
    source_json: mln_buffer_view,
    completion: *const mln_completion,
    out_diagnostic: *mut mln_diagnostic,
) -> mln_status {
    export!(out_diagnostic, {
        // SAFETY: the caller's contract, for each view.
        let (id, json) =
            unsafe { (required_text(source_id, "source_id")?, required_text(source_json, "source_json")?) };
        // SAFETY: the caller's contract.
        unsafe { command(map, completion, |map, reply| map.add_style_source_json(id, json, reply)) }
    })
}

/// `mln_map_remove_style_source()`.
///
/// # Safety
///
/// Each pointer is null or valid for the header's use of it.
#[unsafe(no_mangle)]
pub(crate) unsafe extern "C" fn mln_map_remove_style_source(
    map: mln_map,
    source_id: mln_buffer_view,
    completion: *const mln_completion,
    out_diagnostic: *mut mln_diagnostic,
) -> mln_status {
    export!(out_diagnostic, {
        // SAFETY: the caller's contract.
        let id = unsafe { required_text(source_id, "source_id") }?;
        // SAFETY: the caller's contract.
        unsafe { command(map, completion, |map, reply| map.remove_style_source(id, reply)) }
    })
}

/// `mln_map_get_style_source_json()`.
///
/// # Safety
///
/// Each pointer is null or valid for the header's use of it.
#[unsafe(no_mangle)]
pub(crate) unsafe extern "C" fn mln_map_get_style_source_json(
    map: mln_map,
    source_id: mln_buffer_view,
    completion: *const mln_completion,
    out_diagnostic: *mut mln_diagnostic,
) -> mln_status {
    export!(out_diagnostic, {
        // SAFETY: the caller's contract.
        let id = unsafe { required_text(source_id, "source_id") }?;
        // SAFETY: the caller's contract.
        unsafe {
            query(
                map,
                completion,
                |map, reply| map.style_source_json(id, reply),
                |text| optional_text_value(text.as_deref()),
            )
        }
    })
}

/// `mln_map_list_style_sources()`.
///
/// # Safety
///
/// Each pointer is null or valid for the header's use of it.
#[unsafe(no_mangle)]
pub(crate) unsafe extern "C" fn mln_map_list_style_sources(
    map: mln_map,
    completion: *const mln_completion,
    out_diagnostic: *mut mln_diagnostic,
) -> mln_status {
    export!(out_diagnostic, {
        // SAFETY: the caller's contract.
        unsafe { query(map, completion, ::mln_runtime::Map::style_sources_json, |json| LentText::new(&json)) }
    })
}

/// `mln_map_set_style_source_options()`.
///
/// # Safety
///
/// Each pointer is null or valid for the header's use of it.
#[unsafe(no_mangle)]
pub(crate) unsafe extern "C" fn mln_map_set_style_source_options(
    map: mln_map,
    source_id: mln_buffer_view,
    options: *const mln_style_source_options,
    completion: *const mln_completion,
    out_diagnostic: *mut mln_diagnostic,
) -> mln_status {
    export!(out_diagnostic, {
        // SAFETY: the caller's contract, for each input.
        let (id, options) = unsafe { (required_text(source_id, "source_id")?, source_options(options)?) };
        // SAFETY: the caller's contract.
        unsafe { command(map, completion, |map, reply| map.set_style_source_options(id, options, reply)) }
    })
}

// MARK: - GeoJSON sources

/// `mln_map_set_geo_json_source_data()`.
///
/// # Safety
///
/// Each pointer is null or valid for the header's use of it.
#[unsafe(no_mangle)]
pub(crate) unsafe extern "C" fn mln_map_set_geo_json_source_data(
    map: mln_map,
    source_id: mln_buffer_view,
    data: *const mln_json_document,
    completion: *const mln_completion,
    out_diagnostic: *mut mln_diagnostic,
) -> mln_status {
    export!(out_diagnostic, {
        // SAFETY: the caller's contract, for each input.
        let (id, data) = unsafe { (required_text(source_id, "source_id")?, map::json_document(data, "data")?) };
        match data {
            // SAFETY: the caller's contract.
            JsonDocument::Url(url) => unsafe {
                command(map, completion, |map, reply| map.set_geojson_source_url(id, url, reply))
            },
            JsonDocument::Text(text) => {
                // SAFETY: the caller's contract.
                let bytes = unsafe { buffer::bytes(text, "data") }?;
                // Text that isn't UTF-8 isn't JSON, which the command reports.
                let checked = core::str::from_utf8(bytes)
                    .map(str::to_owned)
                    .map_err(|error| Error::invalid_argument(format!("GeoJSON data is not valid JSON: {error}")));
                // SAFETY: the caller's contract.
                unsafe {
                    command_with(map, completion, checked, |map, json, reply| {
                        map.set_geojson_source_data(id, json, reply)
                    })
                }
            }
        }
    })
}

// MARK: - Images

/// `mln_map_set_style_image()`.
///
/// # Safety
///
/// Each pointer is null or valid for the header's use of it.
#[unsafe(no_mangle)]
pub(crate) unsafe extern "C" fn mln_map_set_style_image(
    map: mln_map,
    image_id: mln_buffer_view,
    image: *const mln_premultiplied_rgba8_image,
    options: *const mln_style_image_options,
    completion: *const mln_completion,
    out_diagnostic: *mut mln_diagnostic,
) -> mln_status {
    export!(out_diagnostic, {
        // SAFETY: the caller's contract, for each input.
        let image = unsafe { style_image(required_text(image_id, "image_id")?, self::image(image)?.into(), options) }?;
        // SAFETY: the caller's contract.
        unsafe { command(map, completion, |map, reply| map.set_style_image(image, reply)) }
    })
}

/// # Safety
/// All views and pointers follow the contract of `mln_map_set_dynamic_style_image`.
#[unsafe(no_mangle)]
pub(crate) unsafe extern "C" fn mln_map_set_dynamic_style_image(
    map: mln_map,
    image_id: mln_buffer_view,
    width: u32,
    height: u32,
    options: *const mln_style_image_options,
    completion: *const mln_completion,
    out_diagnostic: *mut mln_diagnostic,
) -> mln_status {
    export!(out_diagnostic, {
        let source = StyleImageSource::Dynamic(Size::new(width, height));
        // SAFETY: the caller's contract.
        unsafe {
            let image = style_image(required_text(image_id, "image_id")?, source, options)?;
            command(map, completion, |map, reply| map.set_style_image(image, reply))
        }
    })
}

/// # Safety
/// All views and pointers follow the contract of `mln_map_update_style_image`.
#[unsafe(no_mangle)]
pub(crate) unsafe extern "C" fn mln_map_update_style_image(
    map: mln_map,
    image_id: mln_buffer_view,
    pixels: *const mln_premultiplied_rgba8_image,
    completion: *const mln_completion,
    out_diagnostic: *mut mln_diagnostic,
) -> mln_status {
    export!(out_diagnostic, {
        // SAFETY: the caller's contract.
        unsafe {
            let id = required_text(image_id, "image_id")?;
            let frame = mln_engine::image::ImageFrame::Pixels(image(pixels)?);
            command(map, completion, |map, reply| map.update_style_image(id, frame, reply))
        }
    })
}

/// Validates `regions` against a texture of `size` and checks for duplicate
/// image names.
///
/// # Safety
/// `regions` points to `region_count` readable regions with valid `image_id`
/// views when `region_count` is nonzero.
#[cfg(any(backend_metal, all(target_family = "wasm", feature = "gl")))]
unsafe fn image_regions(
    regions: *const crate::generated::types::mln_style_image_region,
    region_count: usize,
    size: mln_gfx::Size,
) -> Result<Vec<(String, mln_gfx::gpu::TextureRegion)>, Error> {
    use mln_gfx::gpu::{TextureFormat, TextureRegion};

    if region_count == 0 {
        return Err(Error::invalid_argument("regions must not be empty"));
    }
    if regions.is_null() {
        return Err(Error::invalid_argument("regions must not be null when region_count is nonzero"));
    }
    // SAFETY: caller's contract.
    let regions = unsafe { core::slice::from_raw_parts(regions, region_count) };
    let mut placed = Vec::with_capacity(regions.len());
    let mut ids = mln_style::hash::HashSet::default();
    for region in regions {
        // SAFETY: caller's contract on each region's `image_id`.
        let id = unsafe { required_text(region.image_id, "image_id") }?;
        if !ids.insert(id.clone()) {
            return Err(Error::invalid_argument(format!("regions name image {id} twice")));
        }
        let rect = TextureRegion { x: region.x, y: region.y, size: mln_gfx::Size::new(region.width, region.height) };
        rect.bytes_per_row(size, TextureFormat::Rgba8Unorm).map_err(|e| Error::invalid_argument(e.to_string()))?;
        placed.push((id, rect));
    }
    Ok(placed)
}

/// # Safety
/// All views, regions, and native handles follow the contract of
/// `mln_map_update_style_images`.
#[unsafe(no_mangle)]
pub(crate) unsafe extern "C" fn mln_map_update_style_images(
    map: mln_map,
    frame: *const crate::generated::types::mln_style_image_frame,
    regions: *const crate::generated::types::mln_style_image_region,
    region_count: usize,
    completion: *const mln_completion,
    out_diagnostic: *mut mln_diagnostic,
) -> mln_status {
    use crate::generated::types::{MLN_STYLE_IMAGE_FRAME_KIND_METAL, MLN_STYLE_IMAGE_FRAME_KIND_WEB_GL};

    export!(out_diagnostic, {
        // SAFETY: caller's contract on `frame`.
        let f = unsafe { abi::read_sized(frame) }?;
        match f.kind {
            MLN_STYLE_IMAGE_FRAME_KIND_METAL => {
                #[cfg(backend_metal)]
                {
                    use mln_engine::image::{GpuImage, ImageFrame};
                    use mln_mtl::objc2::runtime::ProtocolObject;
                    use mln_mtl::objc2_metal::{MTLEvent, MTLSharedEvent, MTLTexture};

                    // SAFETY: `f.kind == MLN_STYLE_IMAGE_FRAME_KIND_METAL`
                    // selects the `metal` union variant.
                    let metal = unsafe { f.data.metal };
                    // SAFETY: caller's contract on the Metal texture, optional
                    // events, regions, and completion.
                    unsafe {
                        let texture = metal
                            .texture
                            .cast::<ProtocolObject<dyn MTLTexture>>()
                            .as_ref()
                            .ok_or_else(|| Error::invalid_argument("missing Metal texture"))?;
                        let size = mln_gfx::Size::new(texture.width() as u32, texture.height() as u32);
                        let placed = image_regions(regions, region_count, size)?;
                        let mut source = mln_mtl::MetalImage::new(texture)?;
                        if let Some(event) = metal.ready_event.cast::<ProtocolObject<dyn MTLEvent>>().as_ref() {
                            source.wait_for(event, metal.ready_value);
                        }
                        let release = metal
                            .release_event
                            .cast::<ProtocolObject<dyn MTLSharedEvent>>()
                            .as_ref()
                            .map(|event| (event, metal.release_value));
                        // Arm the release event only when the command is
                        // accepted; cancel it if queuing fails synchronously.
                        command(map, completion, |map, reply| {
                            if let Some((event, value)) = release {
                                source.signal_release(event, value);
                            }
                            let source = GpuImage::new(source);
                            let frames = placed
                                .into_iter()
                                .map(|(id, region)| (id, ImageFrame::texture(source.clone(), region)))
                                .collect();
                            let result = map.update_style_images(frames, reply);
                            if result.is_err()
                                && let Some(metal) = source.downcast_ref::<mln_mtl::MetalImage>()
                            {
                                metal.cancel_release();
                            }
                            result
                        })
                    }
                }
                #[cfg(not(backend_metal))]
                {
                    let _ = (map, regions, region_count, completion);
                    Err(mln_gfx::Error::unsupported("Metal style images").into())
                }
            }
            MLN_STYLE_IMAGE_FRAME_KIND_WEB_GL => {
                #[cfg(all(target_family = "wasm", feature = "gl"))]
                {
                    use mln_engine::image::{GpuImage, ImageFrame};
                    use wasm_bindgen::JsCast;

                    // SAFETY: `f.kind == MLN_STYLE_IMAGE_FRAME_KIND_WEB_GL`
                    // selects the `web_gl` union variant.
                    let web_gl = unsafe { f.data.web_gl };
                    let size = mln_gfx::Size::new(web_gl.width, web_gl.height);
                    if size.is_empty() {
                        return Err(Error::invalid_argument("WebGL texture dimensions must be non-zero"));
                    }
                    // SAFETY: caller's contract on `regions`.
                    let placed = unsafe { image_regions(regions, region_count, size) }?;
                    let texture = crate::web::required(web_gl.texture, "texture")?
                        .dyn_into::<web_sys::WebGlTexture>()
                        .map_err(|_| Error::invalid_argument("expected a WebGLTexture"))?;
                    let source = GpuImage::new(mln_gl::GlImage::new(mln_gl::WebTexture::new(texture), size));
                    let frames = placed
                        .into_iter()
                        .map(|(id, region)| (id, ImageFrame::texture(source.clone(), region)))
                        .collect();
                    // SAFETY: caller's contract on `completion`.
                    unsafe { command(map, completion, |map, reply| map.update_style_images(frames, reply)) }
                }
                #[cfg(not(all(target_family = "wasm", feature = "gl")))]
                {
                    let _ = (map, regions, region_count, completion);
                    Err(mln_gfx::Error::unsupported("WebGL style images").into())
                }
            }
            _ => Err(Error::invalid_argument("unknown mln_style_image_frame.kind")),
        }
    })
}

/// `mln_map_remove_style_image()`.
///
/// # Safety
///
/// Each pointer is null or valid for the header's use of it.
#[unsafe(no_mangle)]
pub(crate) unsafe extern "C" fn mln_map_remove_style_image(
    map: mln_map,
    image_id: mln_buffer_view,
    completion: *const mln_completion,
    out_diagnostic: *mut mln_diagnostic,
) -> mln_status {
    export!(out_diagnostic, {
        // SAFETY: the caller's contract.
        let id = unsafe { required_text(image_id, "image_id") }?;
        // SAFETY: the caller's contract.
        unsafe { command(map, completion, |map, reply| map.remove_style_image(id, reply)) }
    })
}

/// `mln_map_get_style_image()`.
///
/// # Safety
///
/// Each pointer is null or valid for the header's use of it.
#[unsafe(no_mangle)]
pub(crate) unsafe extern "C" fn mln_map_get_style_image(
    map: mln_map,
    image_id: mln_buffer_view,
    completion: *const mln_completion,
    out_diagnostic: *mut mln_diagnostic,
) -> mln_status {
    export!(out_diagnostic, {
        // SAFETY: the caller's contract.
        let id = unsafe { required_text(image_id, "image_id") }?;
        // SAFETY: the caller's contract.
        unsafe {
            query(
                map,
                completion,
                |map, reply| map.style_image(id, reply),
                |image| LentImages(image.map(LentImage::new)),
            )
        }
    })
}

// MARK: - Image sources

/// `mln_map_update_image_source()`.
///
/// # Safety
///
/// Each pointer is null or valid for the header's use of it.
#[unsafe(no_mangle)]
pub(crate) unsafe extern "C" fn mln_map_update_image_source(
    map: mln_map,
    source_id: mln_buffer_view,
    options: *const mln_image_source_options,
    completion: *const mln_completion,
    out_diagnostic: *mut mln_diagnostic,
) -> mln_status {
    export!(out_diagnostic, {
        // SAFETY: the caller's contract, for each input.
        let (id, (coordinates, content)) =
            unsafe { (required_text(source_id, "source_id")?, image_source_options(options)?) };
        // SAFETY: the caller's contract.
        unsafe { command(map, completion, |map, reply| map.update_image_source(id, coordinates, content, reply)) }
    })
}

// MARK: - Layers

/// `mln_map_add_style_layer_json()`.
///
/// # Safety
///
/// Each pointer is null or valid for the header's use of it.
#[unsafe(no_mangle)]
pub(crate) unsafe extern "C" fn mln_map_add_style_layer_json(
    map: mln_map,
    layer_json: mln_buffer_view,
    before_layer_id: mln_buffer_view,
    completion: *const mln_completion,
    out_diagnostic: *mut mln_diagnostic,
) -> mln_status {
    export!(out_diagnostic, {
        // SAFETY: the caller's contract, for each view.
        let (json, before) =
            unsafe { (required_text(layer_json, "layer_json")?, optional_text(before_layer_id, "before_layer_id")?) };
        // SAFETY: the caller's contract.
        unsafe { command(map, completion, |map, reply| map.add_style_layer_json(json, before, reply)) }
    })
}

/// `mln_map_remove_style_layer()`.
///
/// # Safety
///
/// Each pointer is null or valid for the header's use of it.
#[unsafe(no_mangle)]
pub(crate) unsafe extern "C" fn mln_map_remove_style_layer(
    map: mln_map,
    layer_id: mln_buffer_view,
    completion: *const mln_completion,
    out_diagnostic: *mut mln_diagnostic,
) -> mln_status {
    export!(out_diagnostic, {
        // SAFETY: the caller's contract.
        let id = unsafe { required_text(layer_id, "layer_id") }?;
        // SAFETY: the caller's contract.
        unsafe { command(map, completion, |map, reply| map.remove_style_layer(id, reply)) }
    })
}

/// `mln_map_list_style_layers()`.
///
/// # Safety
///
/// Each pointer is null or valid for the header's use of it.
#[unsafe(no_mangle)]
pub(crate) unsafe extern "C" fn mln_map_list_style_layers(
    map: mln_map,
    completion: *const mln_completion,
    out_diagnostic: *mut mln_diagnostic,
) -> mln_status {
    export!(out_diagnostic, {
        // SAFETY: the caller's contract.
        unsafe {
            query(map, completion, ::mln_runtime::Map::style_layers, |layers| {
                LentLayers(layers.into_iter().map(LentLayer::new).collect())
            })
        }
    })
}

/// `mln_map_move_style_layer()`.
///
/// # Safety
///
/// Each pointer is null or valid for the header's use of it.
#[unsafe(no_mangle)]
pub(crate) unsafe extern "C" fn mln_map_move_style_layer(
    map: mln_map,
    layer_id: mln_buffer_view,
    before_layer_id: mln_buffer_view,
    completion: *const mln_completion,
    out_diagnostic: *mut mln_diagnostic,
) -> mln_status {
    export!(out_diagnostic, {
        // SAFETY: the caller's contract, for each view.
        let (id, before) =
            unsafe { (required_text(layer_id, "layer_id")?, optional_text(before_layer_id, "before_layer_id")?) };
        // SAFETY: the caller's contract.
        unsafe { command(map, completion, |map, reply| map.move_style_layer(id, before, reply)) }
    })
}

/// `mln_map_get_style_layer_json()`.
///
/// # Safety
///
/// Each pointer is null or valid for the header's use of it.
#[unsafe(no_mangle)]
pub(crate) unsafe extern "C" fn mln_map_get_style_layer_json(
    map: mln_map,
    layer_id: mln_buffer_view,
    completion: *const mln_completion,
    out_diagnostic: *mut mln_diagnostic,
) -> mln_status {
    export!(out_diagnostic, {
        // SAFETY: the caller's contract.
        let id = unsafe { required_text(layer_id, "layer_id") }?;
        // SAFETY: the caller's contract.
        unsafe {
            query(
                map,
                completion,
                |map, reply| map.style_layer_json(id, reply),
                |text| optional_text_value(text.as_deref()),
            )
        }
    })
}

/// `mln_map_set_style_layer_property()`.
///
/// # Safety
///
/// Each pointer is null or valid for the header's use of it.
#[unsafe(no_mangle)]
pub(crate) unsafe extern "C" fn mln_map_set_style_layer_property(
    map: mln_map,
    layer_id: mln_buffer_view,
    property_name: mln_buffer_view,
    value: mln_buffer_view,
    completion: *const mln_completion,
    out_diagnostic: *mut mln_diagnostic,
) -> mln_status {
    export!(out_diagnostic, {
        // SAFETY: the caller's contract, for each view.
        let (id, name, value) = unsafe {
            (
                required_text(layer_id, "layer_id")?,
                required_text(property_name, "property_name")?,
                required_text(value, "value")?,
            )
        };
        // SAFETY: the caller's contract.
        unsafe { command(map, completion, |map, reply| map.set_style_layer_property(id, name, value, reply)) }
    })
}

/// `mln_map_get_style_layer_property()`.
///
/// # Safety
///
/// Each pointer is null or valid for the header's use of it.
#[unsafe(no_mangle)]
pub(crate) unsafe extern "C" fn mln_map_get_style_layer_property(
    map: mln_map,
    layer_id: mln_buffer_view,
    property_name: mln_buffer_view,
    completion: *const mln_completion,
    out_diagnostic: *mut mln_diagnostic,
) -> mln_status {
    export!(out_diagnostic, {
        // SAFETY: the caller's contract, for each view.
        let (id, name) =
            unsafe { (required_text(layer_id, "layer_id")?, required_text(property_name, "property_name")?) };
        // SAFETY: the caller's contract.
        unsafe {
            query(
                map,
                completion,
                |map, reply| map.style_layer_property(id, name, reply),
                |text| optional_text_value(text.as_deref()),
            )
        }
    })
}

// MARK: - Root properties and the light

/// `mln_map_set_style_root_property()`.
///
/// # Safety
///
/// Each pointer is null or valid for the header's use of it.
#[unsafe(no_mangle)]
pub(crate) unsafe extern "C" fn mln_map_set_style_root_property(
    map: mln_map,
    property_name: mln_buffer_view,
    value: mln_buffer_view,
    completion: *const mln_completion,
    out_diagnostic: *mut mln_diagnostic,
) -> mln_status {
    export!(out_diagnostic, {
        // SAFETY: the caller's contract, for each view.
        let (name, value) = unsafe { (required_text(property_name, "property_name")?, required_text(value, "value")?) };
        // SAFETY: the caller's contract.
        unsafe { command(map, completion, |map, reply| map.set_style_root_property(name, value, reply)) }
    })
}

/// `mln_map_get_style_root_property()`.
///
/// # Safety
///
/// Each pointer is null or valid for the header's use of it.
#[unsafe(no_mangle)]
pub(crate) unsafe extern "C" fn mln_map_get_style_root_property(
    map: mln_map,
    property_name: mln_buffer_view,
    completion: *const mln_completion,
    out_diagnostic: *mut mln_diagnostic,
) -> mln_status {
    export!(out_diagnostic, {
        // SAFETY: the caller's contract.
        let name = unsafe { required_text(property_name, "property_name") }?;
        // SAFETY: the caller's contract.
        unsafe {
            query(
                map,
                completion,
                |map, reply| map.style_root_property(name, reply),
                |text| optional_text_value(text.as_deref()),
            )
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pixels(width: u32, height: u32, stride: u32, bytes: &[u8]) -> mln_premultiplied_rgba8_image {
        mln_premultiplied_rgba8_image {
            size: size_of::<mln_premultiplied_rgba8_image>() as u32,
            width,
            height,
            stride,
            pixels: bytes.as_ptr(),
            byte_length: bytes.len(),
        }
    }

    #[test]
    fn padded_rows_pack_and_short_buffers_fail() {
        let padded = [1, 2, 3, 4, 9, 9, 5, 6, 7, 8, 9, 9];
        // SAFETY: local images over `padded`.
        unsafe {
            let packed = image(&pixels(1, 2, 6, &padded)).unwrap();
            assert_eq!(packed.data, [1, 2, 3, 4, 5, 6, 7, 8]);
            // The last row needs no padding.
            assert!(image(&pixels(1, 2, 6, &padded[..10])).is_ok());
            assert_eq!(image(&pixels(1, 2, 6, &padded[..9])).unwrap_err().message(), "image byte_length is too small");
            assert!(image(&pixels(1, 2, 3, &padded)).unwrap_err().message().contains("stride"));
            assert!(image(&pixels(0, 2, 6, &padded)).unwrap_err().message().contains("dimensions"));
            let no_pixels = mln_premultiplied_rgba8_image { pixels: core::ptr::null(), ..pixels(1, 1, 4, &padded) };
            assert_eq!(image(&raw const no_pixels).unwrap_err().message(), "image pixels must not be null");
        }
    }

    #[test]
    fn stretches_widen_and_increase() {
        let check = |intervals: &[(f32, f32)]| {
            let intervals: Vec<_> = intervals.iter().map(|&(from, to)| mln_image_stretch { from, to }).collect();
            // SAFETY: a local array of the count passed.
            unsafe { stretches(intervals.as_ptr(), intervals.len(), "stretch_x") }
                .map_err(|error| error.message().to_owned())
        };
        assert_eq!(check(&[(0.0, 1.0), (1.0, 2.0)]).unwrap(), [(0.0, 1.0), (1.0, 2.0)]);
        assert_eq!(check(&[(2.0, 1.0)]).unwrap_err(), "stretch_x intervals must have a positive width");
        assert_eq!(
            check(&[(0.0, 2.0), (1.0, 3.0)]).unwrap_err(),
            "stretch_x intervals must increase and must not overlap"
        );
        assert_eq!(check(&[(0.0, f32::NAN)]).unwrap_err(), "stretch_x intervals must be finite");
    }

    #[test]
    fn bounds_stay_on_the_globe() {
        let point = |latitude, longitude| mln_lat_lng { latitude, longitude };
        assert!(bounds(mln_lat_lng_bounds { southwest: point(-1.0, -1.0), northeast: point(1.0, 1.0) }).is_ok());
        let inverted = bounds(mln_lat_lng_bounds { southwest: point(1.0, 1.0), northeast: point(-1.0, -1.0) });
        assert!(inverted.unwrap_err().message().contains("southwest must be less than or equal"));
    }

    #[cfg(backend_metal)]
    mod metal_images {
        use mln_mtl::objc2::rc::Retained;
        use mln_mtl::objc2::runtime::ProtocolObject;
        use mln_mtl::objc2_metal::{MTLCreateSystemDefaultDevice, MTLDevice, MTLSharedEvent};

        use super::super::*;
        use crate::generated::types::{
            MLN_STATUS_INVALID_ARGUMENT, MLN_STATUS_NOT_FOUND, MLN_STATUS_OK, MLN_STYLE_IMAGE_FRAME_KIND_METAL,
            mln_metal_style_image_frame, mln_style_image_frame, mln_style_image_frame_data, mln_style_image_region,
        };
        use crate::handles::NULL as MLN_HANDLE_NULL;
        use crate::map::mln_map_set_style;
        use crate::map::tests::{create_map, options, release_map, style_text, view};
        use crate::runtime::tests::{Waiter, create, release};

        const NO_DIAGNOSTIC: *mut mln_diagnostic = core::ptr::null_mut();
        const SIDE: u32 = 2;

        type Event = Retained<ProtocolObject<dyn MTLSharedEvent>>;

        struct Sheet {
            _image: mln_mtl::MetalImage,
            frame: mln_style_image_frame,
            released: Event,
        }

        /// A map whose style has the dynamic images `left` and `right`.
        fn map_with_images(runtime: crate::generated::types::mln_runtime) -> mln_map {
            let map = create_map(runtime, &options(1.0));
            let styled = Waiter::new();
            let style = style_text(r#"{"version":8,"sources":{},"layers":[]}"#);
            // SAFETY: local arguments.
            unsafe { mln_map_set_style(map, &raw const style, &raw const styled.descriptor, NO_DIAGNOSTIC) };
            assert_eq!(styled.status(), MLN_STATUS_OK);
            for id in ["left", "right"] {
                let registered = Waiter::new();
                // SAFETY: local arguments.
                unsafe {
                    mln_map_set_dynamic_style_image(
                        map,
                        view(id),
                        SIDE,
                        SIDE,
                        core::ptr::null(),
                        &raw const registered.descriptor,
                        NO_DIAGNOSTIC,
                    )
                };
                assert_eq!(registered.status(), MLN_STATUS_OK);
            }
            map
        }

        /// A texture two images wide, with the event that reports its release.
        fn sheet(device: &ProtocolObject<dyn MTLDevice>) -> Sheet {
            let image = mln_mtl::MetalImage::allocate(device, mln_gfx::Size::new(2 * SIDE, SIDE)).unwrap();
            let released = device.newSharedEvent().expect("a shared event");
            let frame = mln_style_image_frame {
                size: size_of::<mln_style_image_frame>() as u32,
                kind: MLN_STYLE_IMAGE_FRAME_KIND_METAL,
                data: mln_style_image_frame_data {
                    metal: mln_metal_style_image_frame {
                        texture: core::ptr::from_ref(image.texture()).cast_mut().cast(),
                        ready_event: core::ptr::null_mut(),
                        ready_value: 0,
                        release_event: Retained::as_ptr(&released).cast_mut().cast(),
                        release_value: 1,
                    },
                },
            };
            Sheet { _image: image, frame, released }
        }

        fn region(image_id: &str, x: u32) -> mln_style_image_region {
            mln_style_image_region { image_id: view(image_id), x, y: 0, width: SIDE, height: SIDE }
        }

        /// Publishes `regions` of `sheet`. Returns the call's status, or the
        /// completion's when the call was accepted.
        fn publish(map: mln_map, sheet: &Sheet, regions: &[mln_style_image_region]) -> mln_status {
            let published = Waiter::new();
            // SAFETY: local arguments, and `sheet` keeps the Metal objects alive.
            let status = unsafe {
                mln_map_update_style_images(
                    map,
                    &raw const sheet.frame,
                    regions.as_ptr(),
                    regions.len(),
                    &raw const published.descriptor,
                    NO_DIAGNOSTIC,
                )
            };
            if status != MLN_STATUS_OK {
                published.unused();
                return status;
            }
            published.status()
        }

        fn released(event: &Event) -> bool {
            event.waitUntilSignaledValue_timeoutMS(1, 10_000)
        }

        #[test]
        fn a_texture_is_released_once_each_of_its_images_has_a_newer_frame() {
            let device = MTLCreateSystemDefaultDevice().expect("a Metal device");
            let runtime = create();
            let map = map_with_images(runtime);
            let first = sheet(&device);
            let second = sheet(&device);
            let third = sheet(&device);

            assert_eq!(publish(map, &first, &[region("left", 0), region("right", SIDE)]), MLN_STATUS_OK);
            assert_eq!(publish(map, &second, &[region("left", 0)]), MLN_STATUS_OK);
            // `right` still shows the first texture.
            assert_eq!(first.released.signaledValue(), 0);
            assert_eq!(publish(map, &third, &[region("right", SIDE)]), MLN_STATUS_OK);
            assert!(released(&first.released));
            assert_eq!(second.released.signaledValue(), 0);

            release_map(map);
            release(runtime);
            assert!(released(&second.released));
            assert!(released(&third.released));
        }

        #[test]
        fn a_rejected_frame_publishes_none_of_its_regions_and_releases_its_texture() {
            let device = MTLCreateSystemDefaultDevice().expect("a Metal device");
            let runtime = create();
            let map = map_with_images(runtime);

            // Rejected synchronously: the library never held the texture and
            // must not signal the release event.
            let first = sheet(&device);
            let past_the_edge = [region("left", 0), region("right", SIDE + 1)];
            assert_eq!(publish(map, &first, &[]), MLN_STATUS_INVALID_ARGUMENT);
            assert_eq!(publish(map, &first, &past_the_edge), MLN_STATUS_INVALID_ARGUMENT);
            assert_eq!(publish(map, &first, &[region("left", 0), region("left", SIDE)]), MLN_STATUS_INVALID_ARGUMENT);
            assert_eq!(publish(MLN_HANDLE_NULL, &first, &[region("left", 0)]), MLN_STATUS_INVALID_ARGUMENT);
            assert_eq!(first.released.signaledValue(), 0);

            // Rejected asynchronously by the map: `left` keeps the previous
            // frame and the rejected texture's release event still signals.
            assert_eq!(publish(map, &first, &[region("left", 0)]), MLN_STATUS_OK);
            let next = sheet(&device);
            assert_eq!(publish(map, &next, &[region("left", 0), region("missing", SIDE)]), MLN_STATUS_NOT_FOUND);
            assert!(released(&next.released));
            assert_eq!(first.released.signaledValue(), 0);

            release_map(map);
            release(runtime);
            assert!(released(&first.released));
        }
    }
}
