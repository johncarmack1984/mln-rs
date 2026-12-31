#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = ["fonttools[woff]", "picosvg", "pillow"]
# ///
"""Compile OpenStreetMap Americana's highway shields into one COLR/GSUB/GPOS WOFF2 font.

Takes Americana's `shields.json`, its SVG sprite directory, geometric shapes
pre-rendered by `render_shapes.mjs` (`@americana/maplibre-shield-generator`),
and Noto Sans variable TTF, and emits `americana-shields.woff2`.
"""

from __future__ import annotations

import argparse
import collections
import copy
import glob
import json
import re
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

from fontTools.feaLib.builder import addOpenTypeFeaturesFromString
from fontTools.fontBuilder import FontBuilder
from fontTools.pens.cu2quPen import Cu2QuPen
from fontTools.pens.recordingPen import DecomposingRecordingPen
from fontTools.pens.transformPen import TransformPen
from fontTools.pens.ttGlyphPen import TTGlyphPen
from fontTools.ttLib import TTFont, newTable
from fontTools.ttLib.tables.C_O_L_R_ import LayerRecord
from fontTools.ttLib.tables.C_P_A_L_ import Color as CpalColor
from fontTools.varLib.instancer import instantiateVariableFont
from picosvg.svg import SVG
from picosvg.svg_types import SVGPath
from PIL import ImageColor

UPM, PX_TO_UPM, ASCENT, DESCENT = 1000, 50.0, 850, -150
MID_Y = (ASCENT + DESCENT) / 2.0  # 350.0
ADV_NORMAL, ADV_NARROW, ROUTE_SEP_ADV = 280, 220, 420
CAP_NORMAL, CAP_NARROW = 450.0, 385.0
ROUTE_SEP_CHAR, FIELD_SEP_CHAR = "\uE000", "\uE001"
POI_PX_TO_UPM = UPM / 24.0

# Bounded POI and airport foreground colors from Americana's `src/constants/color.js`.
POI_COLOR_SPECS: tuple[str, ...] = (
    "#003f87",
    "#006747",
    "#693f23",
    "#a20067",
    "#bf5700",
    "hsl(273, 100%, 28%)",
)
POI_DEFAULT_COLOR: tuple[int, int, int, int] = (0, 0, 0, 255)

# Recreational networks excluded by Americana's networkPredicate (/^[lrni][chimpw]n$/).
RECREATIONAL_NETWORKS = [f"{a}{b}n" for a in "lrni" for b in "chimpw"]

REF_CHARS = (
    " 0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz-/.+&'()#"
    "ÄÖÜÉÈÊÁÀÂÍÓÚÑÇŁŚŻŹĆŃŠČŽŘĚŮĄĘÅÆØÎÏÔÒÙÛäöüéèêáàâíóúñçłśżźćńščžřěůąęåæøîïôòùû"
    "ΑΒΓΔΕΖΗΘΙΚΛΜΝΞΟΠΡΣΤΥΦΧΨΩАБВГДЕЖЗИЙКЛМНОПРСТУФХЦЧШЩЭЮЯ"
)


def parse_color(spec: str | None, default: tuple[int, int, int, int] = (0, 0, 0, 255)) -> tuple[int, int, int, int]:
    if not spec:
        return default
    s = spec.strip().lower()
    if s in ("none", "transparent"):
        return (0, 0, 0, 0)
    # PIL handles CSS named colors, #rgb/#rgba/#rrggbb/#rrggbbaa, rgb(), hsl(), hsla().
    m = re.match(r"hsla\(\s*([^,]+),([^,]+),([^,]+),([^)]+)\)", s)
    if m:
        r, g, b = ImageColor.getrgb(f"hsl({m.group(1)},{m.group(2)},{m.group(3)})")
        return (r, g, b, max(0, min(255, int(round(float(m.group(4)) * 255)))))
    m = re.match(r"rgba\(\s*([^,]+),([^,]+),([^,]+),([^)]+)\)", s)
    if m:
        return (
            int(round(float(m.group(1)))),
            int(round(float(m.group(2)))),
            int(round(float(m.group(3)))),
            max(0, min(255, int(round(float(m.group(4)) * 255)))),
        )
    try:
        rgba = ImageColor.getrgb(s)
        return (rgba[0], rgba[1], rgba[2], rgba[3] if len(rgba) == 4 else 255)
    except ValueError:
        return default


def recolor_rgba(rgba: tuple[int, int, int, int], lighten: tuple[int, int, int, int] | None, darken: tuple[int, int, int, int] | None) -> tuple[int, int, int, int]:
    if lighten is None and darken is None:
        return rgba
    lo, hi = lighten or (0, 0, 0, 255), darken or (255, 255, 255, 255)
    return tuple(max(0, min(255, int(round(255 - (rgba[i] / 255) * (255 - hi[i]) - (1 - rgba[i] / 255) * (255 - lo[i]))))) for i in range(3)) + (rgba[3],)  # type: ignore[return-value]


SVG_NS = "http://www.w3.org/2000/svg"
ET.register_namespace("", SVG_NS)
ET.register_namespace("xlink", "http://www.w3.org/1999/xlink")
SHAPE_TAGS = {"path", "rect", "circle", "ellipse", "polygon", "polyline", "line"}


def _parse_style(style: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for part in style.split(";"):
        if ":" in part:
            k, v = part.split(":", 1)
            out[k.strip().lower()] = v.strip()
    return out


def _format_style(props: dict[str, str]) -> str:
    return ";".join(f"{k}:{v}" for k, v in props.items())


def _stroke_before_fill(po: str) -> bool:
    tokens = po.split()
    for default_tok in ("fill", "stroke", "markers"):
        if default_tok not in tokens:
            tokens.append(default_tok)
    return tokens.index("stroke") < tokens.index("fill")


def _split_paint_order(elem: ET.Element, inherited_stroke_first: bool = False) -> None:
    """Split elements with `paint-order` painting stroke before fill into siblings for picosvg."""
    i = 0
    while i < len(elem):
        child = elem[i]
        style = _parse_style(child.attrib.get("style", ""))
        po = style.get("paint-order", child.attrib.get("paint-order", "")).strip().lower()
        stroke_first = _stroke_before_fill(po) if po else inherited_stroke_first
        tag = child.tag.split("}")[-1]
        if tag in SHAPE_TAGS and stroke_first:
            stroke_el, fill_el = copy.deepcopy(child), copy.deepcopy(child)
            stroke_el.attrib.pop("id", None)
            for clone, mode in ((stroke_el, "stroke"), (fill_el, "fill")):
                clone.attrib.pop("paint-order", None)
                st = _parse_style(clone.attrib.get("style", ""))
                st.pop("paint-order", None)
                if mode == "stroke":
                    st["fill"] = "none"
                    clone.attrib.pop("fill", None)
                else:
                    for k in ("stroke", "stroke-width", "stroke-opacity", "stroke-dasharray"):
                        st.pop(k, None)
                        clone.attrib.pop(k, None)
                    st["stroke"] = "none"
                clone.attrib["style"] = _format_style(st)
            elem.remove(child)
            elem.insert(i, stroke_el)
            elem.insert(i + 1, fill_el)
            i += 2
        else:
            _split_paint_order(child, stroke_first)
            i += 1


def preprocess_svg(raw: str) -> str:
    if "<svg:svg" in raw:
        raw = raw.replace("<svg:", "<").replace("</svg:", "</")
        raw = re.sub(r'\s+xmlns:svg="[^"]*"', ' xmlns="http://www.w3.org/2000/svg"', raw)
    for pat in (r"<script\b[^>]*/>", r"<script\b[^>]*>.*?</script>", r"<style\b[^>]*>.*?</style>", r"<mask\b[^>]*>.*?</mask>"):
        raw = re.sub(pat, "", raw, flags=re.S)
    raw = re.sub(r'\s+mask="[^"]*"', "", raw)
    raw = re.sub(r"stroke-linejoin\s*:\s*square", "stroke-linejoin:miter", raw).replace('stroke-linejoin="square"', 'stroke-linejoin="miter"')
    raw = re.sub(r'stroke-width(\s*[:=]\s*"?)([0-9.]+)px', r"stroke-width\1\2", raw)
    ids = set(re.findall(r'\bid="([^"]+)"', raw))
    raw = re.sub(r'<use\b[^>]*?(?:xlink:)?href="#([^"]+)"[^>]*/>', lambda m: m.group(0) if m.group(1) in ids else "", raw)
    raw = re.sub(r'\s+clip-path="url\(#([^)]+)\)"', lambda m: m.group(0) if m.group(1) in ids else "", raw)
    if "paint-order" in raw:
        root = ET.fromstring(raw)
        _split_paint_order(root)
        raw = ET.tostring(root, encoding="unicode")
    return raw


def svg_display_size(svg_str: str, fallback_w: float, fallback_h: float) -> tuple[float, float]:
    root = ET.fromstring(preprocess_svg(svg_str))
    w_raw, h_raw = root.attrib.get("width"), root.attrib.get("height")
    dw = float(re.sub(r"[a-zA-Z]+$", "", w_raw)) if w_raw else fallback_w
    dh = float(re.sub(r"[a-zA-Z]+$", "", h_raw)) if h_raw else fallback_h
    return dw, dh


def svg_to_layers(svg_str: str) -> tuple[list[tuple[tuple[int, int, int, int], list[tuple[str, tuple[float, ...]]]]], float, float, float, float]:
    root = SVG.fromstring(preprocess_svg(svg_str)).topicosvg().svg_root
    vb = root.attrib.get("viewBox")
    vx, vy, vw, vh = [float(x) for x in re.split(r"[\s,]+", vb.strip())] if vb else (
        0.0, 0.0, float(re.sub(r"[a-zA-Z]+$", "", root.attrib.get("width", "20"))), float(re.sub(r"[a-zA-Z]+$", "", root.attrib.get("height", "20")))
    )
    layers = []
    for elem in root.iter():
        if elem.tag.split("}")[-1] != "path" or not elem.attrib.get("d", "").strip():
            continue
        fill = elem.attrib.get("fill", "#000000")
        if fill.strip().lower() == "none" or fill.startswith("url("):
            continue
        rgba = parse_color(fill)
        op = float(elem.attrib.get("opacity", "1")) * float(elem.attrib.get("fill-opacity", "1"))
        rgba = (rgba[0], rgba[1], rgba[2], int(round(rgba[3] * max(0.0, min(1.0, op)))))
        if rgba[3] > 0:
            layers.append((rgba, list(SVGPath(d=elem.attrib["d"]).as_cmd_seq())))
    return layers, vx, vy, vw, vh


def cmds_to_ttglyph(cmds: list[tuple[str, tuple[float, ...]]], sx: float, sy: float, ox: float, oy: float, flip_y: bool, vh: float, vy: float) -> Any:
    pen = TTGlyphPen(None)
    cu2qu = Cu2QuPen(pen, max_err=1.5, reverse_direction=False)
    pt = lambda x, y: (ox + x * sx, oy - ((2 * vy + vh - y) if flip_y else y) * sy)
    open_path = False
    for cmd, a in cmds:
        if cmd == "M":
            if open_path:
                cu2qu.closePath()
            cu2qu.moveTo(pt(a[0], a[1]))
            open_path = True
        elif cmd == "L":
            cu2qu.lineTo(pt(a[0], a[1]))
        elif cmd == "C":
            cu2qu.curveTo(pt(a[0], a[1]), pt(a[2], a[3]), pt(a[4], a[5]))
        elif cmd == "Q":
            cu2qu.qCurveTo(pt(a[0], a[1]), pt(a[2], a[3]))
        elif cmd == "Z" and open_path:
            cu2qu.closePath()
            open_path = False
    if open_path:
        cu2qu.closePath()
    return pen.glyph()


def extract_char(font: TTFont, ch: str) -> tuple[DecomposingRecordingPen | None, float]:
    gname = font.getBestCmap().get(ord(ch))
    if not gname:
        return None, 0.0
    gs = font.getGlyphSet()
    rec = DecomposingRecordingPen(gs)
    gs[gname].draw(rec)
    return rec, float(font["hmtx"][gname][0])


def compile_font(shields_path: Path, shapes_path: Path, icons_dir: Path, font_path: Path, output_path: Path) -> None:
    data = json.loads(shields_path.read_text(encoding="utf-8"))
    raw_networks, options = data["networks"], data.get("options", {})
    default_banner_color = parse_color(options.get("bannerTextColor", "black"))
    default_banner_halo = parse_color(options.get("bannerTextHaloColor", "hsl(30, 44%, 96%)"))

    base_var = TTFont(str(font_path))
    noto_norm = instantiateVariableFont(base_var, {"wght": 700, "wdth": 75.0}, inplace=False)
    noto_nar = instantiateVariableFont(base_var, {"wght": 700, "wdth": 62.5}, inplace=False)
    noto_ban = instantiateVariableFont(base_var, {"wght": 800, "wdth": 72.0}, inplace=False)

    svg_cache = {Path(p).stem: svg_to_layers(Path(p).read_text(encoding="utf-8")) for p in sorted(glob.glob(str(icons_dir / "shield*.svg")))}
    poi_svg_cache = {}
    for p in sorted(glob.glob(str(icons_dir / "poi_*.svg"))):
        raw_svg = Path(p).read_text(encoding="utf-8")
        layers, vx, vy, vw, vh = svg_to_layers(raw_svg)
        dw, dh = svg_display_size(raw_svg, vw, vh)
        poi_svg_cache[Path(p).stem] = (layers, vx, vy, vw, vh, dw, dh)
    shape_svgs = json.loads(shapes_path.read_text(encoding="utf-8"))
    shape_cache = {k: (svg_to_layers(v["svg"]), float(v["width"]), float(v["height"])) for k, v in shape_svgs.items()}

    # Expand bannerMap, noref, and overrideByRef entries from shields.json.
    expanded: dict[str, dict[str, Any]] = {}
    overrides: list[tuple[str, str, dict[str, Any]]] = []
    norefs: list[tuple[str, dict[str, Any]]] = []
    for k, spec in raw_networks.items():
        if k == "default" or not isinstance(spec, dict):
            continue
        expanded[k] = spec
        for bk, blist in spec.get("bannerMap", {}).items():
            expanded[bk] = {**{kk: vv for kk, vv in spec.items() if kk != "bannerMap"}, "banners": list(blist)}
    for k, spec in list(expanded.items()):
        if isinstance(spec.get("noref"), dict):
            norefs.append((k, {**spec, **spec["noref"], "notext": True}))
        for ref_val, ov in (spec.get("overrideByRef") or {}).items():
            overrides.append((k, ref_val, {**spec, **ov}))

    palette_colors: list[tuple[int, int, int, int]] = []
    palette_idx: dict[tuple[int, int, int, int], int] = {}
    pidx = lambda c: palette_idx.setdefault(c, len(palette_colors)) if c in palette_idx else (palette_colors.append(c) or palette_idx.setdefault(c, len(palette_colors) - 1))

    poi_color_glyphs = [f"pcol_{cid}" for cid in range(len(POI_COLOR_SPECS))]
    glyph_order = [".notdef", "route_sep", "field_sep", "eat_dead", "eat_trail", "eat_net", "pfx_poi", "start_s", "start_p", *poi_color_glyphs]
    glyphs: dict[str, Any] = {g: TTGlyphPen(None).glyph() for g in glyph_order}
    hmtx: dict[str, tuple[int, int]] = {g: (ROUTE_SEP_ADV if g == "route_sep" else 0, 0) for g in glyph_order}
    colr_layers: dict[str, list[LayerRecord]] = {}

    # Build cmap for all characters in network keys, POI names/colors, overrides, refs, and delimiters.
    all_chars = (
        set(REF_CHARS)
        | set("shield| poi=spritecolor")
        | {c for k in expanded for c in k}
        | {c for k in RECREATIONAL_NETWORKS for c in k}
        | {c for k in poi_svg_cache for c in k}
        | {c for k in POI_COLOR_SPECS for c in k}
        | {c for k, r, _ in overrides for c in k + r}
    )
    cmap = {ord(ROUTE_SEP_CHAR): "route_sep", ord(FIELD_SEP_CHAR): "field_sep", ord("|"): "field_sep"}
    c2g = {ROUTE_SEP_CHAR: "route_sep", FIELD_SEP_CHAR: "field_sep", "|": "field_sep"}
    for ch in sorted(all_chars - {"|"}):
        g = f"u{ord(ch):04X}"
        cmap[ord(ch)], c2g[ch] = g, g
        glyph_order.append(g)
        glyphs[g], hmtx[g] = TTGlyphPen(None).glyph(), (0, 0)

    first_chars = sorted({k[0] for k in [*expanded, *RECREATIONAL_NETWORKS] if k})
    pfx = {ch: f"pfx_{ord(ch):04X}" for ch in first_chars}
    for g in pfx.values():
        glyph_order.append(g)
        glyphs[g], hmtx[g] = TTGlyphPen(None).glyph(), (0, 0)

    layer_cache: dict[bytes, str] = {}

    def intern_layer(ttg: Any, advance: int) -> str:
        key = b"empty" if not ttg.numberOfContours else bytes(ttg.flags) + repr((list(ttg.coordinates), list(ttg.endPtsOfContours))).encode()
        if key in layer_cache:
            return layer_cache[key]
        g = f"ly{len(layer_cache) + 1}"
        layer_cache[key] = g
        glyph_order.append(g)
        glyphs[g] = ttg
        if ttg.numberOfContours:
            ttg.recalcBounds(None)
            hmtx[g] = (advance, int(ttg.xMin))
        else:
            hmtx[g] = (advance, 0)
        return g

    # Build deduplicated colored ref glyphs (normal for 1-2 chars, narrow for 3-5 chars).
    text_colors = sorted({parse_color(s.get("textColor", "black")) for s in [*expanded.values(), *(x[2] for x in overrides)]})
    c2cid = {c: i for i, c in enumerate(text_colors)}
    ref_in = [c2g[c] for c in REF_CHARS]
    ref_out: dict[tuple[str, int], list[str]] = {}
    all_ref_out: list[str] = []

    for mode, nfont, cap_h, adv in [("norm", noto_norm, CAP_NORMAL, ADV_NORMAL), ("nar", noto_nar, CAP_NARROW, ADV_NARROW)]:
        scale = cap_h / 714.0
        outlines = []
        for ch in REF_CHARS:
            rec, s_adv = extract_char(nfont, ch)
            if rec is None:
                rec, s_adv = extract_char(nfont, ch.upper())
            if rec is None:
                ttg = TTGlyphPen(None).glyph()
            else:
                cs = scale * min(1.0, (adv * 0.96) / max(1.0, s_adv * scale))
                pen = TTGlyphPen(None)
                rec.replay(TransformPen(Cu2QuPen(pen, max_err=1.5, reverse_direction=False), (cs, 0, 0, cs, (adv - s_adv * cs) / 2, MID_Y - 714 * cs / 2)))
                ttg = pen.glyph()
            outlines.append(intern_layer(ttg, adv))
        for cid, rgba in enumerate(text_colors):
            pi = pidx(rgba)
            outs = []
            for idx, ch in enumerate(REF_CHARS):
                g = f"r_{mode}_{cid}_{ord(ch):04X}"
                glyph_order.append(g)
                glyphs[g], hmtx[g] = TTGlyphPen(None).glyph(), (adv, 0)
                colr_layers[g] = [LayerRecord(outlines[idx], pi)]
                outs.append(g)
                all_ref_out.append(g)
            ref_out[(mode, cid)] = outs

    def bake_text(text: str, nfont: TTFont, cap_h: float, max_w: float, cx: float, y_mid: float, rgba: tuple[int, int, int, int], w_upm: int) -> tuple[LayerRecord, float, float]:
        scale = cap_h / 714.0
        chars = [(rec, adv * scale) for ch in text for rec, adv in [extract_char(nfont, ch)]]
        total_w = sum(a if r else 120.0 for r, a in chars)
        fit = min(1.0, max_w / max(1.0, total_w))
        pen = TTGlyphPen(None)
        cu2qu = Cu2QuPen(pen, max_err=1.5, reverse_direction=False)
        x = cx - (total_w * fit) / 2
        y = y_mid - (cap_h * fit) / 2
        for rec, a in chars:
            if rec:
                rec.replay(TransformPen(cu2qu, (scale * fit, 0, 0, scale * fit, x, y)))
                x += a * fit
            else:
                x += 120.0 * fit
        return LayerRecord(intern_layer(pen.glyph(), w_upm), pidx(rgba)), total_w * fit, cap_h * fit

    shield_cache: dict[str, tuple[str, int, int, int]] = {}

    def compile_shield(spec: dict[str, Any], wb: int, baked_ref: str | None = None) -> tuple[str, int, int, int] | None:
        sb, sp = spec.get("shapeBlank"), spec.get("spriteBlank")
        if sb is None and sp is None:
            return None
        lighten = parse_color(spec["colorLighten"]) if spec.get("colorLighten") else None
        darken = parse_color(spec["colorDarken"]) if spec.get("colorDarken") else None
        v_ref = bool(spec.get("verticalReflect", False))
        banners = list(spec.get("banners") or [])
        b_col = parse_color(spec.get("bannerTextColor")) if spec.get("bannerTextColor") else default_banner_color
        t_col = parse_color(spec.get("textColor", "black"))
        cid = c2cid[t_col]
        pad = spec.get("padding") or {}
        dy = int(round((((float(pad.get("bottom", 2)) - float(pad.get("top", 2))) / 2) * PX_TO_UPM) / 25) * 25)

        sp_name = (sp if isinstance(sp, str) else sp[min(len(sp) - 1, max(0, wb - 2))]) if sp else None
        if sp_name is not None and sp_name not in svg_cache:
            return None
        sb_json = None if sp_name else json.dumps(sb, sort_keys=True, separators=(",", ":"))
        sb_key = None if sb_json is None else f"{wb}:{sb_json}"
        if sb_key is not None and sb_key not in shape_cache:
            sb_key = f"2:{sb_json}"
            if sb_key not in shape_cache:
                return None

        rkey = json.dumps([sb_key, sp_name, lighten, darken, v_ref, banners, b_col if banners else None, cid, dy, baked_ref])
        if rkey in shield_cache:
            return shield_cache[rkey]

        if sp_name:
            raw_layers, vx, vy, vw, vh = svg_cache[sp_name]
            tw, th = 20.0 * (vw / max(1e-6, vh)), 20.0
        else:
            (raw_layers, vx, vy, vw, vh), tw, th = shape_cache[sb_key]  # type: ignore[index]
        w_upm = max(900, int(round((tw * PX_TO_UPM) / 50) * 50))
        sx, sy = (tw * PX_TO_UPM) / max(1e-6, vw), (th * PX_TO_UPM) / max(1e-6, vh)
        ox, oy = (w_upm - tw * PX_TO_UPM) / 2 - vx * sx, MID_Y + (th * PX_TO_UPM) / 2 + vy * sy

        recs = [
            LayerRecord(intern_layer(cmds_to_ttglyph(cmds, sx, sy, ox, oy, v_ref, vh, vy), w_upm), pidx(c))
            for rgba, cmds in raw_layers
            for c in [recolor_rgba(rgba, lighten, darken) if sp_name else rgba]
            if c[3] > 0
        ]
        halo_rgba = (*default_banner_halo[:3], 235)
        for idx, btext in enumerate(reversed(banners)):
            ymid = ASCENT + 155.0 + idx * 260.0
            trec, ew, eh = bake_text(btext, noto_ban, 205.0, max(w_upm + 220.0, 950.0), w_upm / 2, ymid, b_col, w_upm)
            pw, ph = ew + 130.0, eh + 84.0
            p_layers, _, _, _, _ = svg_to_layers(f'<svg xmlns="http://www.w3.org/2000/svg" width="{pw:.1f}" height="{ph:.1f}" viewBox="0 0 {pw:.1f} {ph:.1f}"><rect width="{pw:.1f}" height="{ph:.1f}" rx="65" fill="#fff"/></svg>')
            for _, pcmds in p_layers:
                recs.append(LayerRecord(intern_layer(cmds_to_ttglyph(pcmds, 1, 1, w_upm / 2 - pw / 2, ymid + ph / 2, False, ph, 0), w_upm), pidx(halo_rgba)))
            recs.append(trec)
        if baked_ref:
            avail = max(300.0, w_upm - (float(pad.get("left", 3)) + float(pad.get("right", 3))) * PX_TO_UPM)
            trec, _, _ = bake_text(baked_ref, noto_norm if len(baked_ref) <= 2 else noto_nar, CAP_NORMAL if len(baked_ref) <= 2 else CAP_NARROW, avail, w_upm / 2, MID_Y + dy, t_col, w_upm)
            recs.append(trec)
        if not recs:
            return None

        g = f"sh{len(shield_cache) + 1}"
        glyph_order.append(g)
        glyphs[g], hmtx[g], colr_layers[g] = TTGlyphPen(None).glyph(), (w_upm, 0), recs
        return shield_cache.setdefault(rkey, (g, w_upm, dy, cid))

    # Compile shields for all networks and collect ligatures & metadata.
    ligs: list[tuple[list[str], str]] = []
    w2_w3, w2_w4, notext_sh, needs_ref_sh = {}, {}, set(), set()
    all_sh: dict[str, tuple[int, int, int]] = {}

    def reg(info: tuple[str, int, int, int], is_notext: bool) -> str:
        all_sh[info[0]] = info[1:]
        (notext_sh if is_notext else needs_ref_sh).add(info[0])
        return info[0]

    net_comps = lambda k: [pfx[k[0]], *(c2g[c] for c in k[1:]), "field_sep"] if k and k[0] in pfx else None

    # Default fallback shield (matches Americana's `shields["default"]` cream halo + black text).
    default_halo_rgba = parse_color(raw_networks.get("default", {}).get("textHaloColor", "hsl(30, 44%, 96%)"))
    default_black_cid = c2cid[parse_color("black")]
    def_glyphs = []
    for wb, w_upm in [(2, 750), (3, 950), (4, 1300)]:
        h_upm = 620.0
        p_layers, _, _, _, _ = svg_to_layers(
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{w_upm}" height="{h_upm:.0f}" viewBox="0 0 {w_upm} {h_upm:.0f}">'
            f'<rect width="{w_upm}" height="{h_upm:.0f}" rx="180" fill="#fff"/></svg>'
        )
        recs = [
            LayerRecord(intern_layer(cmds_to_ttglyph(pcmds, 1, 1, 0, MID_Y + h_upm / 2, False, h_upm, 0), w_upm), pidx((*default_halo_rgba[:3], 225)))
            for _, pcmds in p_layers
        ]
        g = f"sh_def{wb}"
        glyph_order.append(g)
        glyphs[g], hmtx[g], colr_layers[g] = TTGlyphPen(None).glyph(), (w_upm, 0), recs
        def_glyphs.append(reg((g, w_upm, 0, default_black_cid), False))
    w2_w3[def_glyphs[0]] = def_glyphs[1]
    w2_w4[def_glyphs[0]] = def_glyphs[2]

    # Exclude recreational networks (matching Americana's networkPredicate).
    for rnet in RECREATIONAL_NETWORKS:
        if bc := net_comps(rnet):
            ligs.append((bc, "eat_dead"))

    # Compile all POI & airport icons into COLR glyphs with baked foreground colors
    # (default fallback + each Americana POI/airport palette color) while sharing
    # interned outline glyphs across colors.
    poi_default_pidx = pidx(POI_DEFAULT_COLOR)
    poi_color_pidxs = [pidx(parse_color(spec)) for spec in POI_COLOR_SPECS]
    poi_def_glyphs: list[str] = []
    poi_color_out: list[list[str]] = [[] for _ in POI_COLOR_SPECS]
    for poi_name, (raw_layers, vx, vy, vw, vh, dw, dh) in sorted(poi_svg_cache.items()):
        w_upm = max(250, int(round((dw * POI_PX_TO_UPM) / 25) * 25))
        sx, sy = (dw * POI_PX_TO_UPM) / max(1e-6, vw), (dh * POI_PX_TO_UPM) / max(1e-6, vh)
        ox, oy = (w_upm - dw * POI_PX_TO_UPM) / 2 - vx * sx, MID_Y + (dh * POI_PX_TO_UPM) / 2 + vy * sy
        layer_specs: list[tuple[str, int | None]] = []
        for rgba, cmds in raw_layers:
            if rgba[3] == 0:
                continue
            is_light = rgba[0] > 200 and rgba[1] > 200 and rgba[2] > 200
            ly = intern_layer(cmds_to_ttglyph(cmds, sx, sy, ox, oy, False, vh, vy), w_upm)
            layer_specs.append((ly, pidx(rgba) if is_light else None))
        if not layer_specs:
            continue
        g_def = f"ic_{poi_name}"
        glyph_order.append(g_def)
        glyphs[g_def], hmtx[g_def] = TTGlyphPen(None).glyph(), (w_upm, 0)
        colr_layers[g_def] = [LayerRecord(ly, pi if pi is not None else poi_default_pidx) for ly, pi in layer_specs]
        reg((g_def, w_upm, 0, default_black_cid), is_notext=True)
        poi_def_glyphs.append(g_def)
        ligs.append((["pfx_poi", *(c2g[c] for c in poi_name), "field_sep"], g_def))
        for cid, tint_pi in enumerate(poi_color_pidxs):
            g_col = f"ic_{poi_name}_c{cid}"
            glyph_order.append(g_col)
            glyphs[g_col], hmtx[g_col] = TTGlyphPen(None).glyph(), (w_upm, 0)
            colr_layers[g_col] = [LayerRecord(ly, pi if pi is not None else tint_pi) for ly, pi in layer_specs]
            reg((g_col, w_upm, 0, default_black_cid), is_notext=True)
            poi_color_out[cid].append(g_col)

    for k, rval, spec in overrides:
        if (bc := net_comps(k)) and all(c in c2g for c in rval):
            if info := compile_shield(spec, max(2, min(4, len(rval))), None if spec.get("notext") else rval):
                ligs.append((bc + [c2g[c] for c in rval] + ["field_sep"], reg(info, True)))
    for k, spec in norefs:
        if (bc := net_comps(k)) and (info := compile_shield(spec, 2)):
            ligs.append((bc + ["field_sep"], reg(info, True)))
    for k, spec in expanded.items():
        if not (bc := net_comps(k)):
            continue
        is_nt = bool(spec.get("notext", False))
        if not (i2 := compile_shield(spec, 2)):
            continue
        g2 = reg(i2, is_nt)
        ligs.append((bc, g2))
        if not is_nt:
            if (i3 := compile_shield(spec, 3)) and i3[0] != g2:
                w2_w3[g2] = reg(i3, False)
            if (i4 := compile_shield(spec, 4)) and i4[0] != g2:
                w2_w4[g2] = reg(i4, False)

    # Generate declarative OpenType feature file (.fea) compiled by fontTools.feaLib.
    non_sep = sorted({g for g in c2g.values() if g != "route_sep"} | {".notdef"} | set(poi_color_glyphs))
    net_chars = sorted({g for g in non_sep if g != "field_sep"})
    non_ref = sorted(set(net_chars) - set(ref_in))
    cls = lambda name, items: f"@{name} = [{' '.join(items)}];"
    fea = ["languagesystem DFLT dflt;", "languagesystem latn dflt;"]
    fea += [
        cls("REF", ref_in),
        cls("REF_ALL", all_ref_out),
        cls("NON_SEP", non_sep),
        cls("NET_CHAR", net_chars),
        cls("NON_REF", non_ref),
        cls("DEAD_CASCADE", non_sep + ["route_sep", "eat_trail"]),
        cls("ALL_SH", sorted(all_sh)),
        cls("NOTEXT", sorted(notext_sh)),
        cls("NEEDS_REF", sorted(needs_ref_sh)),
        cls("POI_DEF", poi_def_glyphs) if poi_def_glyphs else "",
    ]
    sh_bar = " ".join(["start_s", *(c2g[c] for c in "hield|")])
    poi_sprite_bar = " ".join(["start_p", *(c2g[c] for c in "oi|sprite=")])
    poi_bar = " ".join(["start_p", *(c2g[c] for c in "oi|")])
    fea += [
        f"lookup to_start_s {{ sub {c2g['s']} by start_s; }} to_start_s;",
        f"lookup to_start_p {{ sub {c2g['p']} by start_p; }} to_start_p;",
        "lookup mark_start {",
        f"  ignore sub @NON_SEP {c2g['s']}';",
        f"  ignore sub @NON_SEP {c2g['p']}';",
        f"  sub {c2g['s']}' lookup to_start_s;",
        f"  sub {c2g['p']}' lookup to_start_p;",
        "} mark_start;",
    ]
    fea += (
        ["lookup pfx_split {"]
        + [f"  sub {sh_bar} {c2g[c]} by {pfx[c]};" for c in first_chars]
        + [f"  sub {sh_bar} by eat_net;", f"  sub {poi_sprite_bar} by pfx_poi;", f"  sub {poi_bar} by eat_dead;", "} pfx_split;"]
    )

    # Partition network and POI ligatures longest-first; feaLib automatically uses Extension lookups.
    seen_ligs: set[tuple[str, ...]] = set()
    fea.append("lookup net_ligs useExtension {")
    for comps, target in sorted(ligs, key=lambda x: (-len(x[0]), x[0])):
        if (tk := tuple(comps)) not in seen_ligs:
            seen_ligs.add(tk)
            fea.append(f"  sub {' '.join(comps)} by {target};")
    fea.append("} net_ligs;")

    # Unmatched shield prefixes become `eat_net` so unknown networks fall back to `sh_def2` for their ref;
    # unmatched `pfx_poi` and non-prefix leading `s`/`p` become `eat_dead`.
    fea += ["lookup cleanup_pfx {"] + [f"  sub {g} by eat_net;" for g in pfx.values()] + ["  sub pfx_poi by eat_dead;", "  sub start_s by eat_dead;", "  sub start_p by eat_dead;", "} cleanup_pfx;"]
    fea += [
        "lookup to_eat_net { sub @NET_CHAR by eat_net; } to_eat_net;",
        f"lookup to_sh_def2 {{ sub field_sep by {def_glyphs[0]}; }} to_sh_def2;",
        "lookup net_fallback useExtension {",
        "  sub eat_net @NET_CHAR' lookup to_eat_net;",
        "  sub eat_net field_sep' lookup to_sh_def2;",
        "} net_fallback;",
    ]
    # Recolor default POI icons when followed by a recognized `color=<spec>|` parameter.
    poi_color_lig_rules = [
        f"  sub {' '.join(c2g[c] for c in f'color={spec}|')} by {poi_color_glyphs[cid]};"
        for cid, spec in sorted(enumerate(POI_COLOR_SPECS), key=lambda x: (-len(x[1]), x[1]))
    ]
    fea += ["lookup poi_color_ligs {", *poi_color_lig_rules, "} poi_color_ligs;"]
    for cid, outs in enumerate(poi_color_out):
        if poi_def_glyphs:
            fea.append(f"lookup to_poi_c{cid} {{ sub @POI_DEF by [{' '.join(outs)}]; }} to_poi_c{cid};")
    fea += [
        "lookup poi_recolor useExtension {",
        *(f"  sub @POI_DEF' lookup to_poi_c{cid} {poi_color_glyphs[cid]};" for cid in range(len(POI_COLOR_SPECS)) if poi_def_glyphs),
        "} poi_recolor;",
        "lookup cleanup_sep { sub field_sep by eat_trail; } cleanup_sep;",
    ]
    fea += [
        f"lookup to_eat_dead {{ sub [{' '.join(sorted(set(non_sep) | {'route_sep', 'eat_trail'} | needs_ref_sh))}] by eat_dead; }} to_eat_dead;",
        "lookup to_eat_trail { sub @NON_SEP by eat_trail; } to_eat_trail;",
        "lookup suppress useExtension {",
        "  sub @NEEDS_REF' lookup to_eat_dead eat_trail;" if needs_ref_sh else "",
        "  sub @NEEDS_REF' lookup to_eat_dead @NON_REF;" if needs_ref_sh else "",
        "  sub @NEEDS_REF' lookup to_eat_dead u0020 eat_trail;" if needs_ref_sh else "",
        "  sub @NOTEXT @NON_SEP' lookup to_eat_trail;" if notext_sh else "",
        "  sub @REF @NON_REF' lookup to_eat_trail;",
        "  sub @ALL_SH @REF @REF @REF @REF @REF @REF @NON_SEP' lookup to_eat_trail;",
        "  sub eat_trail @NON_SEP' lookup to_eat_trail;",
        "  sub eat_dead @DEAD_CASCADE' lookup to_eat_dead;",
        "} suppress;",
    ]
    fea += ["lookup to_w4 {"] + [f"  sub {a} by {b};" for a, b in w2_w4.items()] + ["} to_w4;"]
    fea += ["lookup to_w3 {"] + [f"  sub {a} by {b};" for a, b in w2_w3.items()] + ["} to_w3;"]
    fea += [
        "lookup adapt_width useExtension {",
        f"  sub [{' '.join(sorted(w2_w4))}]' lookup to_w4 @REF @REF @REF @REF;" if w2_w4 else "",
        f"  sub [{' '.join(sorted(w2_w3))}]' lookup to_w3 @REF @REF @REF;" if w2_w3 else "",
        "} adapt_width;",
    ]
    sh_by_cid = collections.defaultdict(list)
    for g, (_, _, cid) in all_sh.items():
        if g not in notext_sh:
            sh_by_cid[cid].append(g)
    color_rules = []
    for cid, slist in sorted(sh_by_cid.items()):
        fea.append(f"lookup ref_nar_{cid} {{ sub @REF by [{' '.join(ref_out[('nar', cid)])}]; }} ref_nar_{cid};")
        fea.append(f"lookup ref_norm_{cid} {{ sub @REF by [{' '.join(ref_out[('norm', cid)])}]; }} ref_norm_{cid};")
        fea.append(cls(f"SH_C{cid}", sorted(slist)))
        fea.append(cls(f"RNAR_{cid}", ref_out[("nar", cid)]))
        fea.append(cls(f"RNORM_{cid}", ref_out[("norm", cid)]))
        color_rules += [
            f"  sub @SH_C{cid} @REF' lookup ref_nar_{cid} @REF @REF;",
            f"  sub @SH_C{cid} @REF' lookup ref_norm_{cid};",
            f"  sub @RNAR_{cid} @REF' lookup ref_nar_{cid};",
            f"  sub @RNORM_{cid} @REF' lookup ref_norm_{cid};",
        ]
    fea += ["lookup ref_color useExtension {", *color_rules, "} ref_color;"]
    # A ligature spans the shield and its closing delimiter, skipping the
    # reference glyphs so they keep their outlines and positions in the same
    # cluster. Leave a delimiter for the length-dependent GPOS lookups.
    fea += [
        "table GDEF { GlyphClassDef @REF_ALL, @ALL_SH, , ; } GDEF;",
        "lookup split_end { sub eat_trail by field_sep eat_trail; } split_end;",
        "lookup mark_end { sub @REF_ALL eat_trail' lookup split_end; } mark_end;",
        "lookup close_shield {",
        "  lookupflag IgnoreBaseGlyphs;",
        *(f"  sub {g} field_sep by {g};" for g in sorted(needs_ref_sh)),
        "} close_shield;",
    ]
    fea += ["feature rlig { lookup mark_start; lookup pfx_split; lookup net_ligs; lookup cleanup_pfx; lookup net_fallback; lookup poi_color_ligs; lookup poi_recolor; lookup cleanup_sep; lookup suppress; lookup adapt_width; lookup ref_color; lookup mark_end; lookup close_shield; } rlig;"]

    # GPOS: vertical padding centering + exact horizontal centering per (width, ref length).
    sh_by_dy, sh_by_w = collections.defaultdict(list), collections.defaultdict(list)
    for g, (w, dy, _) in all_sh.items():
        if g not in notext_sh:
            if dy:
                sh_by_dy[dy].append(g)
            sh_by_w[w].append(g)

    dy_rules = []
    for dy, slist in sorted(sh_by_dy.items()):
        cname = f"SH_DY_{'m' if dy < 0 else 'p'}{abs(dy)}"
        fea.append(cls(cname, sorted(slist)))
        for p in range(6):
            dy_rules.append(f"  pos @{cname} {' '.join(['@REF_ALL'] * p)} @REF_ALL' <0 {dy} 0 0>;")
    fea += ["lookup pos_dy useExtension {", *dy_rules, "} pos_dy;"]

    h_rules = []
    for w, slist in sorted(sh_by_w.items()):
        cname = f"SH_W{w}"
        fea.append(cls(cname, sorted(slist)))
        for n in (1, 2, 3, 4, 5, 6):
            adv = ADV_NORMAL if n <= 2 else ADV_NARROW
            x0 = int(round((w - n * adv) / 2))
            d_sh, d_last = -(w - x0), w - x0 - n * adv
            refs_n = " ".join(["@REF_ALL"] * n)
            refs_prev = " ".join(["@REF_ALL"] * (n - 1))
            if d_sh:
                h_rules.append(f"  pos @{cname}' <0 0 {d_sh} 0> {refs_n} eat_trail;")
            if d_last:
                h_rules.append(f"  pos @{cname} {refs_prev} @REF_ALL' <0 0 {d_last} 0> eat_trail;")
    fea += ["lookup pos_horiz useExtension {", *h_rules, "} pos_horiz;"]
    fea += ["feature kern { lookup pos_dy; lookup pos_horiz; } kern;"]

    # Assemble TrueType + COLR/CPAL + GSUB/GPOS and write WOFF2.
    fb = FontBuilder(UPM, isTTF=True)
    fb.setupGlyphOrder(glyph_order)
    fb.setupCharacterMap(cmap)
    fb.setupGlyf(glyphs)
    fb.setupHorizontalMetrics(hmtx)
    fb.setupHorizontalHeader(ascent=ASCENT, descent=DESCENT)
    fb.setupNameTable({"familyName": "Americana Shields", "styleName": "Regular"})
    fb.setupOS2(sTypoAscender=ASCENT, sTypoDescender=DESCENT, usWinAscent=ASCENT + 350, usWinDescent=abs(DESCENT))
    fb.setupPost()

    tt = fb.font
    cpal = newTable("CPAL")
    cpal.version, cpal.numPaletteEntries = 0, len(palette_colors)
    cpal.palettes = [[CpalColor(b, g, r, a) for r, g, b, a in palette_colors]]
    tt["CPAL"] = cpal
    colr = newTable("COLR")
    colr.version, colr.ColorLayers = 0, colr_layers
    tt["COLR"] = colr
    addOpenTypeFeaturesFromString(tt, "\n".join(line for line in fea if line))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    tt.flavor = "woff2" if output_path.suffix.lower() == ".woff2" else None
    tt.save(str(output_path))
    print(f"Wrote {output_path} ({output_path.stat().st_size / 1024:.1f} KiB, {len(all_sh)} shields, {len(glyph_order)} glyphs)")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--shields-json", required=True)
    p.add_argument("--shapes-json", required=True)
    p.add_argument("--icons-dir", required=True)
    p.add_argument("--font", required=True)
    p.add_argument("--output", default=str(Path(__file__).with_name("americana-shields.woff2")))
    a = p.parse_args()
    compile_font(Path(a.shields_json), Path(a.shapes_json), Path(a.icons_dir), Path(a.font), Path(a.output))


if __name__ == "__main__":
    main()
