use std::sync::Arc;

use mln_style::bitmap::{AlphaImage, PremultipliedImage};
use mln_style::hash::HashSet;
use mln_style::image::StyleImage;
use mln_style::size::Size;

use super::{DynamicTextureAtlas, GlyphPage, ImagePage};
use crate::draw::dynamic_texture::{QueuedPixels, TextureHandle};
use crate::image::image_store::{ImageMap, ImageType};
use crate::text::atlas::ImagePosition;
use crate::text::glyph::{Glyph, GlyphID, GlyphMap, GlyphMetrics, GlyphPaint, Glyphs};

fn glyph(code: char) -> Arc<Glyph> {
    Arc::new(Glyph {
        id: GlyphID::from_char(code).unwrap(),
        bitmap: crate::text::glyph::GlyphBitmap::Alpha(AlphaImage::new(Size::new(8, 8))),
        metrics: GlyphMetrics { width: 8, height: 8, ..Default::default() },
    })
}

fn font(glyph: &Arc<Glyph>) -> Glyphs {
    Glyphs::from([(glyph.id, Some(Arc::clone(glyph)))])
}

/// An image named `id`, each of whose revisions is another.
fn image(id: &str, sdf: bool, size: Size) -> Arc<StyleImage> {
    let image =
        StyleImage::new(id.to_owned(), PremultipliedImage::new(size), 1.0, sdf, vec![], vec![], None, None, None);
    Arc::new(image.expect("an image"))
}

fn image_16(id: &str) -> Arc<StyleImage> {
    image(id, false, Size::new(16, 16))
}

/// A 16×16 image named `id` whose pixel (x, y) is `[x, y, 0, 255]`.
fn gradient(id: &str) -> Arc<StyleImage> {
    let mut pixels = PremultipliedImage::new(Size::new(16, 16));
    for (i, pixel) in pixels.data.as_chunks_mut::<4>().0.iter_mut().enumerate() {
        *pixel = [(i % 16) as u8, (i / 16) as u8, 0, 255];
    }
    Arc::new(StyleImage::new(id.to_owned(), pixels, 1.0, false, vec![], vec![], None, None, None).expect("an image"))
}

fn map(image: &Arc<StyleImage>) -> ImageMap {
    ImageMap::from([(image.id.clone(), Arc::clone(image))])
}

/// An atlas, and the pages it packed, which keep their bins as the layouts
/// that use them would.
struct Pages {
    atlas: DynamicTextureAtlas,
    images: Vec<ImagePage>,
    glyphs: Vec<GlyphPage>,
}

impl Pages {
    fn new() -> Self {
        Pages { atlas: DynamicTextureAtlas::default(), images: Vec::new(), glyphs: Vec::new() }
    }

    fn glyphs(&mut self, glyphs: &GlyphMap) -> &GlyphPage {
        let empty = ImageMap::new();
        let (page, _) = self.atlas.pack_tile(glyphs, &crate::text::glyph::ColorGlyphMap::new(), &empty, &empty);
        self.glyphs.push(page);
        self.glyphs.last().unwrap()
    }

    fn images(&mut self, icons: &ImageMap, patterns: &ImageMap) -> &ImagePage {
        let page = self.atlas.pack_images(icons, patterns);
        self.images.push(page);
        self.images.last().unwrap()
    }

    /// Packs `image` as `usage` alone; its bin's handle.
    fn image(&mut self, image: &Arc<StyleImage>, usage: ImageType) -> TextureHandle {
        let page = match usage {
            ImageType::Icon => self.images(&map(image), &ImageMap::new()),
            ImageType::Pattern => self.images(&ImageMap::new(), &map(image)),
        };
        handle(page)
    }
}

fn handle(page: &ImagePage) -> TextureHandle {
    page.lease.texture_handles()[0]
}

/// A revision of an image shares its bin wherever it is packed, as an icon
/// or as a pattern. Every live revision has a bin of its own, though its
/// pixels and size are another's, so that a tile still drawing an older
/// layout draws the image it laid out with.
#[test]
fn each_live_image_revision_has_its_own_bin() {
    for usage in [ImageType::Icon, ImageType::Pattern] {
        let mut pages = Pages::new();
        let original = image_16("image");
        let first = pages.image(&original, usage);
        let shared = pages.image(&original, usage);
        assert_eq!((first.id(), first.rectangle()), (shared.id(), shared.rectangle()), "{usage:?}");

        let sdf = pages.image(&image("image", true, Size::new(16, 16)), usage);
        let same_again = pages.image(&image_16("image"), usage);
        assert_ne!(first.rectangle(), sdf.rectangle(), "{usage:?}");
        assert_ne!(first.rectangle(), same_again.rectangle(), "{usage:?}");
        assert_ne!(sdf.rectangle(), same_again.rectangle(), "{usage:?}");

        let ids: HashSet<_> = (0..64).map(|_| pages.image(&image_16("image"), usage).id()).collect();
        assert_eq!(ids.len(), 64, "{usage:?}");
    }
}

#[test]
fn an_image_used_as_icon_and_pattern_has_two_bins() {
    let mut pages = Pages::new();
    let image = image_16("image");
    let handles = pages.images(&map(&image), &map(&image)).lease.texture_handles();
    assert_eq!(2, handles.len());
    assert_ne!(handles[0].rectangle(), handles[1].rectangle());
}

#[test]
fn a_resized_image_of_the_same_area_gets_its_own_shape() {
    let mut pages = Pages::new();
    let tall = image("image", false, Size::new(10, 20));
    let wide = image("image", false, Size::new(20, 10));

    // The tall image's page still holds its bin while the wide one packs.
    pages.images(&map(&tall), &ImageMap::new());
    let position = &pages.images(&map(&wide), &ImageMap::new()).icons["image"];

    let padding = 2 * ImagePosition::PADDING;
    assert_eq!(u32::from(position.padded_rect.w - padding), wide.size().width);
    assert_eq!(u32::from(position.padded_rect.h - padding), wide.size().height);
}

/// A pack that fits no page takes a new one, as large as it needs.
#[test]
fn a_pack_that_fits_no_page_takes_a_new_one_as_large_as_it_needs() {
    let mut pages = Pages::new();
    let size = Size::new(600, 600);
    let first = pages.images(&map(&image("first", false, size)), &ImageMap::new()).lease.page();
    let page = pages.images(&map(&image("second", false, size)), &ImageMap::new());

    assert_ne!(page.lease.page(), first, "the first page holds the first image");
    let padding = 2 * ImagePosition::PADDING;
    let rect = page.icons["second"].padded_rect;
    assert_eq!((u32::from(rect.w - padding), u32::from(rect.h - padding)), (600, 600));
    assert_eq!(pages.atlas.page_count(), 2);
}

/// An image too large for the largest page gets no position, like a missing
/// image, and the images packed with it still get theirs.
#[test]
fn an_image_larger_than_the_largest_page_is_left_out() {
    let mut pages = Pages::new();
    let padding = 2 * u32::from(super::PADDING);
    let widest = super::MAX_SIDE - padding;
    let icons = ImageMap::from_iter(
        [
            image("widest", false, Size::new(widest, 1)),
            image("too wide", false, Size::new(widest + 1, 1)),
            image("far too wide", false, Size::new(70_000, 1)),
            image_16("small"),
        ]
        .map(|image| (image.id.clone(), image)),
    );
    let page = pages.images(&icons, &ImageMap::new());
    let mut packed: Vec<&str> = page.icons.keys().map(String::as_str).collect();
    packed.sort_unstable();
    assert_eq!(packed, ["small", "widest"]);
}

#[rstest::rstest]
#[case::below_start_size(256)]
#[case::between_powers_of_two(768)]
fn an_oversized_icon_leaves_the_rest_on_a_page_the_device_can_make(#[case] limit: u32) {
    let mut atlas = DynamicTextureAtlas::new(limit);
    let icons = ImageMap::from_iter(
        [
            image("fits", false, Size::new(limit - 2 * u32::from(super::PADDING), 8)),
            image("too tall with padding", false, Size::new(8, limit)),
        ]
        .map(|image| (image.id.clone(), image)),
    );
    let page = atlas.pack_images(&icons, &ImageMap::new());
    assert!(page.icons.contains_key("fits"));
    assert!(!page.icons.contains_key("too tall with padding"));
    assert_eq!(atlas.page_size(page.lease.page()), Some(Size::new(limit, limit)));
}

#[test]
fn a_layout_that_exceeds_the_device_limit_leaves_no_oversized_page() {
    let mut atlas = DynamicTextureAtlas::new(512);
    let icons = ImageMap::from_iter(["a", "b"].map(|id| (id.to_owned(), image(id, false, Size::new(300, 300)))));
    let page = atlas.pack_images(&icons, &ImageMap::new());
    assert!(page.icons.is_empty());
    assert_eq!(atlas.page_size(page.lease.page()), Some(super::DUMMY_SIZE));
    assert_eq!(atlas.page_count(), 0);
}

/// A revision is forgotten with its last lease, so packing it again packs
/// and uploads it under a new bin.
#[test]
fn a_released_revision_is_packed_again_into_a_new_bin() {
    let mut pages = Pages::new();
    // Keeps the page.
    pages.image(&image_16("other"), ImageType::Icon);
    let image = image_16("pattern");
    let released = pages.atlas.pack_images(&ImageMap::new(), &map(&image));
    let released_id = handle(&released).id();
    drop(released);

    assert_ne!(released_id, pages.image(&image, ImageType::Pattern).id());
}

#[test]
fn a_glyph_that_fits_no_page_resolves_as_missing() {
    let mut atlas = DynamicTextureAtlas::new(8);
    let a = glyph('A');
    let empty = ImageMap::new();
    let (page, _) =
        atlas.pack_tile(&GlyphMap::from([(0, font(&a))]), &crate::text::glyph::ColorGlyphMap::new(), &empty, &empty);
    assert!(page.positions.glyphs[&0][&a.id].is_none());
    assert_eq!(atlas.page_size(page.lease.page()), Some(super::DUMMY_SIZE));
}

/// Two font stacks' glyphs get bins of their own, whatever their font
/// stacks' hashes and code points, and share one for the same glyph.
#[test]
fn glyphs_share_a_bin_only_when_they_are_the_same_glyph() {
    let mut pages = Pages::new();
    let (b, a) = (glyph('B'), glyph('A'));
    let page = pages.glyphs(&GlyphMap::from([(0, font(&b)), (4, font(&a))]));
    let handles = page.lease.texture_handles();
    assert_eq!(handles.len(), 2);
    assert_ne!(handles[0].rectangle(), handles[1].rectangle());
    assert_ne!(page.positions.glyphs[&0][&b.id].unwrap().rect, page.positions.glyphs[&4][&a.id].unwrap().rect);

    let page = pages.glyphs(&GlyphMap::from([(1, font(&a)), (2, font(&a))]));
    let handles = page.lease.texture_handles();
    assert_eq!(handles.len(), 2);
    assert_eq!(handles[0].id(), handles[1].id());
}

/// A glyph no font has stays missing, and one without a bitmap has its
/// metrics and no bin.
#[test]
fn missing_and_blank_glyphs_take_no_bin() {
    let mut pages = Pages::new();
    let drawn = glyph('A');
    let blank = Arc::new(Glyph {
        id: GlyphID::from_char(' ').unwrap(),
        bitmap: crate::text::glyph::GlyphBitmap::default(),
        metrics: GlyphMetrics { advance: 6, ..Default::default() },
    });
    let mut glyphs = font(&drawn);
    glyphs.insert(blank.id, Some(Arc::clone(&blank)));
    glyphs.insert(GlyphID::from_char('B').unwrap(), None);
    let page = pages.glyphs(&GlyphMap::from([(1, glyphs)]));

    assert_eq!(page.lease.texture_handles().len(), 1);
    let positions = &page.positions.glyphs[&1];
    assert!(positions[&GlyphID::from_char('B').unwrap()].is_none());
    let blank_position = positions[&blank.id].unwrap();
    assert_eq!((blank_position.rect.w, blank_position.metrics.advance), (0, 6));
    assert_ne!(positions[&drawn.id].unwrap().rect.w, 0);
}

/// Dropping the last lease on a page's bins frees them, and the page with
/// them, the next time the atlas packs or uploads.
#[test]
fn dropped_leases_free_their_bins_and_empty_pages() {
    let mut atlas = DynamicTextureAtlas::default();
    let image = image_16("icon");
    let first = atlas.pack_images(&map(&image), &ImageMap::new());
    let second = atlas.pack_images(&map(&image), &ImageMap::new());
    assert_eq!(first.lease.page(), second.lease.page());
    assert_eq!(atlas.page_count(), 1);

    drop(first);
    atlas.free_released();
    assert_eq!(atlas.page_count(), 1, "the second lease still holds the bin");
    drop(second);
    atlas.free_released();
    assert_eq!(atlas.page_count(), 0);

    // An empty pack takes the bin of a 1×1 page, which isn't packed into,
    // and goes with its last lease.
    let empty = atlas.pack_images(&ImageMap::new(), &ImageMap::new());
    assert_eq!(empty.lease.texture_handles().len(), 1);
    let second = atlas.pack_images(&ImageMap::new(), &ImageMap::new());
    assert_eq!(second.lease.page(), empty.lease.page());
    assert_eq!(atlas.page_count(), 0);
    let page = empty.lease.page();
    drop((empty, second));
    atlas.free_released();
    assert_ne!(atlas.pack_images(&ImageMap::new(), &ImageMap::new()).lease.page(), page);
}

/// A same-size image update copies the new pixels into the bins of the
/// revisions that layouts hold, with a pattern's wrapped edges; an update of
/// another size or another image queues nothing.
#[test]
fn a_patched_pattern_is_queued_for_its_bin() {
    let mut pages = Pages::new();
    let tex_handle = pages.image(&image_16("pattern"), ImageType::Pattern);
    let page = pages.images[0].lease.page();
    let queued = |pages: &Pages| pages.atlas.queued_uploads(page).unwrap()[&tex_handle.id()].clone();
    let original = queued(&pages);

    pages.atlas.patch_image(&image("pattern", false, Size::new(8, 8)));
    pages.atlas.patch_image(&gradient("other"));
    assert_eq!(queued(&pages), original);

    pages.atlas.patch_image(&gradient("pattern"));
    let (rect, QueuedPixels::Bytes(data)) = queued(&pages) else {
        panic!("a patch queues the bin's pixels");
    };
    assert_eq!(&rect, tex_handle.rectangle());

    // The image starts two pixels in: one of padding, one of wrapped edge.
    let pixel = |x: usize, y: usize| {
        let i = (y * usize::from(rect.w) + x) * 4;
        &data[i..i + 4]
    };
    assert_eq!(pixel(2 + 3, 2 + 5), [3, 5, 0, 255]);
    assert_eq!(pixel(1, 2 + 5), [15, 5, 0, 255]);
    assert_eq!(pixel(2 + 3, 2 + 16), [3, 0, 0, 255]);
}

#[test]
fn pack_patterns_leases_single_page_and_releases_on_drop() {
    let mut atlas = DynamicTextureAtlas::default();
    assert!(atlas.pack_patterns(&[]).is_none());

    let a = Arc::new(image_16("a"));
    let b = Arc::new(image_16("b"));
    let lease = atlas.pack_patterns(&[Arc::clone(&a), Arc::clone(&b)]).expect("patterns fit");
    assert_eq!(atlas.page_count(), 1);
    assert_eq!(lease.pixel_size(), super::START_SIZE);
    assert!(lease.position("a").is_some());
    assert!(lease.position("b").is_some());

    // Duplicate IDs collapse onto one bin.
    let same = atlas.pack_patterns(&[Arc::clone(&a), Arc::clone(&a)]).expect("duplicate fits");
    assert_eq!(same.page(), lease.page());
    assert!(same.position("a").is_some());

    drop((lease, same));
    atlas.free_released();
    assert_eq!(atlas.page_count(), 0);
}

#[test]
fn dynamic_images_seed_new_bins_while_paused_and_only_patterns_invalidate_drapes() {
    use mln_style::image::StyleImageSource;

    use crate::image::{ImageFrame, ImageFrames};
    let mut pages = Pages::new();
    let image = Arc::new(
        StyleImage::new(
            "live".into(),
            StyleImageSource::Dynamic(Size::new(16, 16)),
            1.0,
            false,
            vec![],
            vec![],
            None,
            None,
            None,
        )
        .unwrap(),
    );
    let next = || {
        Arc::new(ImageFrames::from_iter([(
            "live".to_owned(),
            Arc::new(ImageFrame::Pixels(gradient("live").pixels().unwrap().clone())),
        )]))
    };
    let icon = pages.image(&image, ImageType::Icon);
    let frames = next();
    assert!(!pages.atlas.set_frames(&frames));
    let pattern = pages.image(&image, ImageType::Pattern);
    let queued = pages.atlas.queued_uploads(pages.images[0].lease.page()).unwrap();
    let pixel = |handle: TextureHandle, x: usize, y: usize| {
        let (rect, QueuedPixels::Bytes(bytes)) = &queued[&handle.id()] else { panic!() };
        let i = (y * usize::from(rect.w) + x) * 4;
        &bytes[i..i + 4]
    };
    assert_eq!(pixel(icon, 5, 7), [3, 5, 0, 255]);
    assert_eq!(pixel(icon, 1, 7), [0; 4]);
    assert_eq!(pixel(pattern, 1, 7), [15, 5, 0, 255]);
    assert_eq!(pixel(pattern, 5, 18), [3, 0, 0, 255]);
    assert!(!pages.atlas.set_frames(&frames));
    assert!(pages.atlas.set_frames(&next()));
}

#[test]
fn a_gpu_region_updates_every_live_page_and_wraps_only_pattern_edges() {
    use mln_gfx::gpu::TextureRegion;
    use mln_style::image::StyleImageSource;

    use crate::image::{ImageFrame, ImageFrames};

    struct StubImage;
    impl mln_gfx::gpu::GpuImageSource for StubImage {}

    let mut atlas = DynamicTextureAtlas::new(512);
    let badge = Arc::new(
        StyleImage::new(
            "badge".into(),
            StyleImageSource::Dynamic(Size::new(16, 16)),
            1.0,
            false,
            vec![],
            vec![],
            None,
            None,
            None,
        )
        .unwrap(),
    );
    let pack = |other: &str| {
        ImageMap::from([
            ("badge".into(), Arc::clone(&badge)),
            (other.to_owned(), image(other, false, Size::new(490, 320))),
        ])
    };
    let a = atlas.pack_images(&pack("first"), &ImageMap::new());
    let b = atlas.pack_images(&pack("second"), &ImageMap::new());
    assert_ne!(a.lease.page(), b.lease.page());
    let pattern = atlas.pack_images(&ImageMap::new(), &map(&badge));

    let region = TextureRegion { x: 9, y: 13, size: mln_gfx::Size::new(16, 16) };
    let publish =
        || Arc::new(ImageFrames::from_iter([("badge".into(), Arc::new(ImageFrame::texture(StubImage, region)))]));
    let old = publish();
    assert!(atlas.set_frames(&old));
    let superseded = Arc::downgrade(&old["badge"]);
    drop(old);
    assert!(atlas.set_frames(&publish()));
    assert!(superseded.upgrade().is_none());
    for page in [&a, &b, &pattern] {
        let texture = &atlas.pages.iter().find(|p| p.id == page.lease.page()).unwrap().texture;
        let copies = texture.queued_copies(handle(page).id()).unwrap();
        let bin = handle(page);
        let rect = bin.rectangle();
        let at = |x: u16, y: u16| {
            let x = u32::from(rect.x + x);
            let y = u32::from(rect.y + y);
            copies.iter().find_map(|copy| {
                let dx = x.checked_sub(copy.x)?;
                let dy = y.checked_sub(copy.y)?;
                let src = copy.source;
                (dx < src.size.width && dy < src.size.height).then_some((src.x + dx, src.y + dy))
            })
        };
        assert_eq!(at(2, 2), Some((9, 13)));
        assert_eq!(at(17, 17), Some((24, 28)));
        assert_eq!(at(0, 5), None);
        assert_eq!(at(1, 1), None);
        let wraps = !page.patterns.is_empty();
        assert_eq!(at(1, 5), wraps.then_some((24, 16)));
        assert_eq!(at(18, 5), wraps.then_some((9, 16)));
        assert_eq!(at(5, 1), wraps.then_some((12, 28)));
        assert_eq!(at(5, 18), wraps.then_some((12, 13)));
    }
}

/// Color glyphs pack onto the tile's RGBA image page alongside icons while
/// monochrome SDF glyphs stay on the alpha page, and `retain` keeps or drops
/// color-glyph bins on the RGBA lease.
#[test]
fn color_glyphs_pack_onto_the_rgba_image_page_and_retain_independently() {
    use crate::text::glyph::{ColorGlyphMap, ColorGlyphs};

    let mut atlas = DynamicTextureAtlas::default();
    let alpha_id = GlyphID::new(u16::from(b'a'));
    let color_id = GlyphID::new(u16::from(b'b'));
    let alpha_glyph = glyph('a');
    let color_2x = Arc::new(Glyph {
        id: color_id,
        bitmap: crate::text::glyph::GlyphBitmap::Color(PremultipliedImage::from_vec(
            Size::new(12, 12),
            [255, 0, 0, 255].repeat(12 * 12),
        )),
        metrics: GlyphMetrics {
            width: 6,
            height: 6,
            texture_scale: [2.0, 2.0],
            paint: GlyphPaint::FIXED,
            ..Default::default()
        },
    });
    let color_4x = Arc::new(Glyph {
        id: color_id,
        bitmap: crate::text::glyph::GlyphBitmap::Color(PremultipliedImage::from_vec(
            Size::new(24, 24),
            [0, 0, 255, 255].repeat(24 * 24),
        )),
        metrics: GlyphMetrics {
            width: 6,
            height: 6,
            texture_scale: [4.0, 4.0],
            paint: GlyphPaint::FIXED,
            ..Default::default()
        },
    });
    let icon = image("pin", false, Size::new(10, 10));
    let glyphs = GlyphMap::from([(0, Glyphs::from([(alpha_id, Some(alpha_glyph))]))]);
    let color_glyphs =
        ColorGlyphMap::from([(0, ColorGlyphs::from([((color_id, 2), color_2x), ((color_id, 4), color_4x)]))]);
    let icons = ImageMap::from([("pin".to_owned(), icon)]);

    let (glyph_page, image_page) = atlas.pack_tile(&glyphs, &color_glyphs, &icons, &ImageMap::new());
    assert_ne!(glyph_page.lease.page(), image_page.lease.page());
    assert_eq!(glyph_page.lease.texture_handles().len(), 1, "only alpha glyph on alpha page");
    assert_eq!(image_page.lease.texture_handles().len(), 3, "icon + both color scales share the RGBA page");
    assert!(glyph_page.positions.glyphs[&0][&alpha_id].is_some_and(|p| p.rect.w == 10 && !p.metrics.paint.is_color()));
    let pos_2x = glyph_page.positions.color[&0][&(color_id, 2)].expect("2x color glyph packed");
    let pos_4x = glyph_page.positions.color[&0][&(color_id, 4)].expect("4x color glyph packed");
    assert_eq!(pos_2x.rect.w, 14);
    assert_eq!(pos_4x.rect.w, 26);
    assert_ne!(pos_2x.rect, pos_4x.rect);

    // Retaining only one color scale drops the icon and the other scale.
    let kept = atlas.retain(&image_page.lease, |bin| matches!(bin, super::BinUse::Glyph(0, id, 4) if *id == color_id));
    assert_eq!(kept.texture_handles().len(), 1);
    drop(image_page);
    atlas.free_released();
    assert!(atlas.page_count() >= 1);
    drop(kept);
    drop(glyph_page);
    atlas.free_released();
    assert_eq!(atlas.page_count(), 0);
}

#[test]
fn oversized_color_glyph_records_explicit_missing_position() {
    use crate::text::glyph::{ColorGlyphMap, ColorGlyphs};

    let mut atlas = DynamicTextureAtlas::default();
    let color_id = GlyphID::new(u16::from(b'x'));
    let too_wide = atlas.max_side + 1;
    let oversized = Arc::new(Glyph {
        id: color_id,
        bitmap: crate::text::glyph::GlyphBitmap::Color(PremultipliedImage::from_vec(
            Size::new(too_wide, 4),
            [255, 0, 0, 255].repeat((too_wide * 4) as usize),
        )),
        metrics: GlyphMetrics {
            width: too_wide,
            height: 4,
            texture_scale: [1.0, 1.0],
            paint: GlyphPaint::FIXED,
            ..Default::default()
        },
    });
    let color_glyphs = ColorGlyphMap::from([(0, ColorGlyphs::from([((color_id, 2), oversized)]))]);

    let (glyph_page, _) = atlas.pack_tile(&GlyphMap::new(), &color_glyphs, &ImageMap::new(), &ImageMap::new());
    assert_eq!(glyph_page.positions.color[&0].get(&(color_id, 2)), Some(&None));
    assert!(glyph_page.positions.for_stack(0).has_glyph(color_id, 2));
    assert_eq!(glyph_page.positions.for_stack(0).lookup(color_id, 2), None);
    assert!(!glyph_page.overflowed, "an individually oversized glyph never fits even alone");
}

#[test]
fn collective_rgba_overflow_sets_overflowed_flag_and_shrunk_set_succeeds() {
    use crate::text::glyph::{ColorGlyphMap, ColorGlyphs};

    let mut atlas = DynamicTextureAtlas::new(16);
    let make_color = |code: u16| {
        Arc::new(Glyph {
            id: GlyphID::new(code),
            // 12x12 + 2px padding = 14x14: one fits in 16x16, two do not.
            bitmap: crate::text::glyph::GlyphBitmap::Color(PremultipliedImage::from_vec(
                Size::new(12, 12),
                [255, 0, 0, 255].repeat(12 * 12),
            )),
            metrics: GlyphMetrics {
                width: 12,
                height: 12,
                texture_scale: [1.0, 1.0],
                paint: GlyphPaint::FIXED,
                ..Default::default()
            },
        })
    };
    let g1 = make_color(u16::from(b'a'));
    let g2 = make_color(u16::from(b'b'));
    let both = ColorGlyphMap::from([(0, ColorGlyphs::from([((g1.id, 1), Arc::clone(&g1)), ((g2.id, 1), g2)]))]);

    let icons = map(&image("pin", false, Size::new(8, 8)));
    let (overflow_page, image_page) = atlas.pack_tile(&GlyphMap::new(), &both, &icons, &ImageMap::new());
    assert!(image_page.icons.contains_key("pin"));
    assert!(overflow_page.overflowed, "collective RGBA overflow must set overflowed");
    assert_eq!(overflow_page.positions.color[&0].get(&(g1.id, 1)), Some(&None));

    // A shrunk dependency set containing only g1 fits cleanly without reusing
    // the overflowed miss.
    let single = ColorGlyphMap::from([(0, ColorGlyphs::from([((g1.id, 1), Arc::clone(&g1))]))]);
    let (shrunk_page, _) = atlas.pack_tile(&GlyphMap::new(), &single, &ImageMap::new(), &ImageMap::new());
    assert!(!shrunk_page.overflowed);
    assert!(shrunk_page.positions.for_stack(0).lookup(g1.id, 1).is_some());
}

#[test]
fn legacy_shaper_color_glyph_in_monochrome_map_packs_onto_rgba_page() {
    use crate::text::glyph::{ColorGlyphMap, DEFAULT_COLOR_SCALE};

    let mut atlas = DynamicTextureAtlas::default();
    let color_id = GlyphID::new(u16::from(b'c'));
    let legacy_color = Arc::new(Glyph {
        id: color_id,
        bitmap: crate::text::glyph::GlyphBitmap::Color(PremultipliedImage::from_vec(
            Size::new(8, 8),
            [0, 255, 0, 255].repeat(64),
        )),
        metrics: GlyphMetrics {
            width: 8,
            height: 8,
            texture_scale: [1.0, 1.0],
            paint: GlyphPaint::FIXED,
            ..Default::default()
        },
    });
    let glyphs = GlyphMap::from([(0, Glyphs::from([(color_id, Some(legacy_color))]))]);

    let (glyph_page, image_page) = atlas.pack_tile(&glyphs, &ColorGlyphMap::new(), &ImageMap::new(), &ImageMap::new());
    assert!(!glyph_page.overflowed);
    assert_eq!(image_page.lease.texture_handles().len(), 1, "legacy RGBA glyph packs onto RGBA page");
    let pos =
        glyph_page.positions.for_stack(0).lookup(color_id, DEFAULT_COLOR_SCALE).expect("legacy RGBA glyph position");
    assert!(pos.metrics.paint.is_color());
    assert_eq!(pos.rect.w, 10);
    assert_eq!(pos.rect.h, 10);

    let kept = atlas.retain(&image_page.lease, |bin| matches!(bin, super::BinUse::Glyph(0, id, 0) if *id == color_id));
    assert_eq!(kept.texture_handles().len(), 1);
}

#[cfg(all(feature = "webgpu", not(target_family = "wasm")))]
#[test]
fn gpu_sub_rect_frames_copy_icons_and_wrapped_patterns_into_the_atlas() {
    use mln_gfx::gpu::{
        BindGroupEntry, BindingsDesc, BufferDesc, BufferUsage, ColorAttachment, DepthState, Draw, DynamicState,
        FixedState, GeometryDesc, Gpu as _, LoadOp, PassDesc, PipelineDesc, Scissor, StencilState, TargetFormats,
        TextureDesc, TextureFormat, TextureRegion, TextureUsage, Wait,
    };
    use mln_gfx::projection_variant::ProjectionVariant;
    use mln_gfx::shaders::program::{Program, ProgramTexture, Projection, Stages};
    use mln_gfx::shaders::source::{Sources, WgslSource};
    use mln_gfx::texture2d::SamplerState;
    use mln_gfx::{ColorMode, CullFaceMode, DepthMode, DrawModeType, Rgba, StencilMode};
    use mln_style::image::StyleImageSource;

    use crate::draw::context::Context;
    use crate::image::{GpuImage, ImageFrame, ImageFrames};

    const BLIT_WGSL: WgslSource = WgslSource {
        vertex: Some(
            r"
@vertex
fn main(@builtin(vertex_index) id: u32) -> @builtin(position) vec4<f32> {
    let x = f32((id << 1u) & 2u) * 2.0 - 1.0;
    let y = f32(id & 2u) * 2.0 - 1.0;
    return vec4<f32>(x, -y, 0.0, 1.0);
}
",
        ),
        fragment: Some(
            r"
@fragment
fn main(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    return textureLoad(atlas, vec2<i32>(pos.xy), 0);
}
",
        ),
        prelude: None,
    };

    static ATLAS_BLIT: Program = Program {
        name: "AtlasBlitTestShader",
        buffers: &[],
        paint_params: None,
        projection: Projection::None,
        clip_layer_depth: false,
        attributes: &[],
        instance_attributes: &[],
        textures: &[ProgramTexture::texels("atlas", Stages::Fragment)],
        properties: &[],
        defines: &[],
        sources: Sources::NONE.wgsl(&BLIT_WGSL),
    };

    let Ok(device) = mln_wgpu::Device::new(None) else { return };
    let mut gpu = mln_wgpu::WebGpu::new(&device);
    let mut context = Context::new(*gpu.caps());

    // 16x16 sheet split into four 8x8 quadrants; every texel encodes its
    // quadrant index plus local (x, y) so sub-rect offsets and wrapped pattern
    // borders are verified pixel-for-pixel.
    let quadrant_pixel =
        |quad: u8, x: u32, y: u32| -> [u8; 4] { [quad * 50 + 20, (x as u8) * 24 + 10, (y as u8) * 24 + 10, 255] };
    let make_sheet = |quads: [u8; 4]| -> GpuImage {
        let sheet_size = mln_gfx::Size::new(16, 16);
        let mut pixels = vec![0u8; 16 * 16 * 4];
        for y in 0..16u32 {
            for x in 0..16u32 {
                let q = ((y / 8) * 2 + (x / 8)) as usize;
                let i = ((y * 16 + x) * 4) as usize;
                pixels[i..i + 4].copy_from_slice(&quadrant_pixel(quads[q], x % 8, y % 8));
            }
        }
        let img = mln_wgpu::WebGpuImage::allocate(&device, sheet_size).unwrap();
        device.queue().write_texture(
            img.texture().as_image_copy(),
            &pixels,
            wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(16 * 4), rows_per_image: Some(16) },
            img.texture().size(),
        );
        GpuImage::new(img)
    };

    let dynamic = |id: &str| {
        Arc::new(
            StyleImage::new(
                id.to_owned(),
                StyleImageSource::Dynamic(Size::new(8, 8)),
                1.0,
                false,
                vec![],
                vec![],
                None,
                None,
                None,
            )
            .unwrap(),
        )
    };
    let icon = dynamic("badge");
    let pattern = dynamic("tile");

    let mut atlas = DynamicTextureAtlas::new(64);
    let page = atlas.pack_images(&map(&icon), &map(&pattern));
    let icon_rect = *page.lease.texture_handles()[0].rectangle();
    let pattern_rect = *page.lease.texture_handles()[1].rectangle();

    let shader = gpu.create_shader(&ATLAS_BLIT.variant_key([], ProjectionVariant::Mercator)).unwrap();
    let unblended = ColorMode::unblended();
    let pipeline = gpu
        .create_pipeline(&PipelineDesc {
            shader,
            vertex_buffers: &[],
            state: FixedState {
                primitive: DrawModeType::Triangles,
                cull: CullFaceMode::disabled(),
                blend: unblended.blend_function,
                color_mask: unblended.mask,
                depth: DepthState::from(&DepthMode::disabled()),
                stencil: StencilState::from(&StencilMode::disabled()),
            },
            targets: TargetFormats::single(Some(TextureFormat::Rgba8Unorm), None),
        })
        .unwrap();
    let index_bytes: [u8; 8] = [0, 0, 1, 0, 2, 0, 0, 0];
    let index_buffer = gpu
        .create_buffer(&BufferDesc {
            label: "atlas-blit-idx",
            usage: BufferUsage::Index,
            size: index_bytes.len() as u64,
        })
        .unwrap();
    gpu.write_buffer(index_buffer, 0, &index_bytes).unwrap();
    let geometry = gpu.create_geometry(&GeometryDesc { shader, vertex_buffers: &[], index_buffer }).unwrap();
    let sampler = gpu.create_sampler(SamplerState::default()).unwrap();
    let atlas_slot = ATLAS_BLIT.texture_slot("atlas");

    let read_atlas =
        |atlas: &mut DynamicTextureAtlas, gpu: &mut mln_wgpu::WebGpu, context: &mut Context| -> (Size, Vec<u8>) {
            atlas.upload(gpu, context);
            assert!(!context.device().failed());
            let page_entry = atlas.pages.iter().find(|p| p.id == page.lease.page()).unwrap();
            let page_size = page_entry.texture.size();
            let atlas_tex = context
                .gpu_texture(page_entry.texture.texture().expect("uploaded atlas texture"))
                .expect("gpu texture")
                .id();
            let target_size = mln_gfx::Size::new(page_size.width, page_size.height);
            let dst = gpu
                .create_texture(&TextureDesc {
                    label: "atlas-readback",
                    size: target_size,
                    format: TextureFormat::Rgba8Unorm,
                    usage: TextureUsage { render_target: true, copy_src: true, ..Default::default() },
                    mipmapped: false,
                    sample_count: 1,
                })
                .unwrap();
            let bindings = gpu
                .create_bindings(&BindingsDesc {
                    label: "atlas-blit",
                    shader,
                    entries: &[BindGroupEntry::Texture { slot: atlas_slot, texture: atlas_tex, sampler }],
                })
                .unwrap();
            gpu.begin_pass(&PassDesc {
                label: "atlas-blit",
                color: Some(ColorAttachment::stored(dst, LoadOp::Clear(Rgba::TRANSPARENT))),
                depth_stencil: None,
            })
            .unwrap();
            gpu.draw(&Draw {
                pipeline,
                bindings,
                geometry,
                first_index: 0,
                index_count: 3,
                base_vertex: 0,
                first_instance: 0,
                instance_count: 1,
                global_index: 0,
                dynamic: DynamicState {
                    depth_range: (0.0, 1.0),
                    scissor: Scissor::whole(target_size),
                    stencil_reference: 0,
                    blend_constant: Rgba::TRANSPARENT,
                    line_width: 1.0,
                },
            })
            .unwrap();
            gpu.end_pass().unwrap();
            let read = gpu.read_texture(dst, TextureRegion::whole(target_size)).unwrap();
            let pixels = gpu.take_readback(read, Wait::UntilDone).unwrap().unwrap();
            gpu.destroy(bindings.into()).unwrap();
            gpu.destroy(dst.into()).unwrap();
            (page_size, pixels)
        };

    let check = |page_size: Size, pixels: &[u8], icon_quad: u8, pattern_quad: u8| {
        let px = |x: u16, y: u16| -> [u8; 4] {
            let i = (usize::from(y) * page_size.width as usize + usize::from(x)) * 4;
            pixels[i..i + 4].try_into().unwrap()
        };
        // Icon bin: interior matches sub-rect, 2px padding stays transparent.
        for y in 0..8u32 {
            for x in 0..8u32 {
                assert_eq!(
                    px(icon_rect.x + 2 + x as u16, icon_rect.y + 2 + y as u16),
                    quadrant_pixel(icon_quad, x, y),
                    "icon texel ({x},{y})"
                );
            }
        }
        assert_eq!(px(icon_rect.x + 1, icon_rect.y + 5), [0, 0, 0, 0], "icon border must not wrap");
        assert_eq!(px(icon_rect.x + 10, icon_rect.y + 5), [0, 0, 0, 0], "icon border must not wrap");

        // Pattern bin: interior matches sub-rect, 1px inner border wraps opposite edges + corners, outer border transparent.
        for y in 0..8u32 {
            for x in 0..8u32 {
                assert_eq!(
                    px(pattern_rect.x + 2 + x as u16, pattern_rect.y + 2 + y as u16),
                    quadrant_pixel(pattern_quad, x, y),
                    "pattern texel ({x},{y})"
                );
            }
        }
        assert_eq!(px(pattern_rect.x + 1, pattern_rect.y + 2), quadrant_pixel(pattern_quad, 7, 0), "left wrap");
        assert_eq!(px(pattern_rect.x + 10, pattern_rect.y + 2), quadrant_pixel(pattern_quad, 0, 0), "right wrap");
        assert_eq!(px(pattern_rect.x + 2, pattern_rect.y + 1), quadrant_pixel(pattern_quad, 0, 7), "top wrap");
        assert_eq!(px(pattern_rect.x + 2, pattern_rect.y + 10), quadrant_pixel(pattern_quad, 0, 0), "bottom wrap");
        assert_eq!(px(pattern_rect.x + 1, pattern_rect.y + 1), [0, 0, 0, 0], "padding corner stays transparent");
        assert_eq!(px(pattern_rect.x, pattern_rect.y + 5), [0, 0, 0, 0], "outer padding stays transparent");
    };

    let region_tl = TextureRegion { x: 0, y: 0, size: mln_gfx::Size::new(8, 8) };
    let region_br = TextureRegion { x: 8, y: 8, size: mln_gfx::Size::new(8, 8) };

    // Frame 1: icon from top-left (quad 0), pattern from bottom-right (quad 3).
    let sheet1 = make_sheet([0, 1, 2, 3]);
    let frames1 = Arc::new(ImageFrames::from_iter([
        ("badge".into(), Arc::new(ImageFrame::texture(sheet1.clone(), region_tl))),
        ("tile".into(), Arc::new(ImageFrame::texture(sheet1, region_br))),
    ]));
    assert!(atlas.set_frames(&frames1));
    let (page_size, pixels1) = read_atlas(&mut atlas, &mut gpu, &mut context);
    check(page_size, &pixels1, 0, 3);

    // Frame 2: updated sheet replaces both sub-rects in place.
    let sheet2 = make_sheet([2, 3, 0, 1]);
    let frames2 = Arc::new(ImageFrames::from_iter([
        ("badge".into(), Arc::new(ImageFrame::texture(sheet2.clone(), region_tl))),
        ("tile".into(), Arc::new(ImageFrame::texture(sheet2, region_br))),
    ]));
    assert!(atlas.set_frames(&frames2));
    let (page_size, pixels2) = read_atlas(&mut atlas, &mut gpu, &mut context);
    check(page_size, &pixels2, 2, 1);

    atlas.clear_frames();
    drop(page);
    gpu.destroy(sampler.into()).unwrap();
    gpu.destroy(geometry.into()).unwrap();
    gpu.destroy(index_buffer.into()).unwrap();
    gpu.destroy(pipeline.into()).unwrap();
    gpu.destroy(shader.into()).unwrap();
    context.tear_down(&mut gpu);
}
