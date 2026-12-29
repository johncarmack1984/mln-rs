// Commands refer to WebGL2 objects by integer slot. Slot 0 is null (default
// framebuffer, unbound target, or a failed creation on context loss). Nothing
// here retains a view into Wasm memory.
const objects = [null];
const vacant = [];
const programUniforms = new Map();

const WANTED_EXTS = new Set([
  "EXT_color_buffer_float",
  "EXT_color_buffer_half_float",
  "EXT_texture_filter_anisotropic",
  "WEBKIT_EXT_texture_filter_anisotropic",
  "MOZ_EXT_texture_filter_anisotropic",
  "KHR_parallel_shader_compile",
  "EXT_disjoint_timer_query_webgl2",
]);

function store(value) {
  if (!value) return 0;
  const slot = vacant.pop() ?? objects.length;
  objects[slot] = value;
  return slot;
}

export function register_context(gl) {
  return store(gl);
}
export function get_handle(slot) {
  return objects[slot];
}
export function free(slot) {
  if (slot === 0) return;
  objects[slot] = null;
  vacant.push(slot);
}

export function init_extensions(ctx) {
  const gl = objects[ctx];
  const enabled = [];
  for (const ext of gl.getSupportedExtensions() ?? []) {
    if (!WANTED_EXTS.has(ext) || !gl.getExtension(ext)) continue;
    if (ext.endsWith("EXT_texture_filter_anisotropic")) {
      enabled.push("EXT_texture_filter_anisotropic");
    } else if (ext === "EXT_disjoint_timer_query_webgl2") {
      enabled.push("EXT_disjoint_timer_query");
    } else {
      enabled.push(ext);
    }
  }
  return enabled.join(" ");
}

export function exec_cmds(ctx, w, data) {
  const gl = objects[ctx];
  let floats = null;
  const f32 = () =>
    (floats ??= new Float32Array(w.buffer, w.byteOffset, w.length));
  for (let i = 0; i < w.length;) {
    switch (w[i++]) {
      case 0:
        gl.useProgram(objects[w[i++]]);
        break;
      case 1:
        gl.bindVertexArray(objects[w[i++]]);
        break;
      case 2:
        gl.bindBuffer(w[i++], objects[w[i++]]);
        break;
      case 3:
        gl.bindBufferRange(
          w[i++],
          w[i++],
          objects[w[i++]],
          w[i++] | 0,
          w[i++] | 0,
        );
        break;
      case 4:
        gl.uniform1i(objects[w[i++]], w[i++] | 0);
        break;
      case 5:
        gl.activeTexture(w[i++]);
        break;
      case 6:
        gl.bindTexture(w[i++], objects[w[i++]]);
        break;
      case 7:
        gl.activeTexture(w[i++]);
        gl.bindTexture(0x0de1, objects[w[i++]]);
        break;
      case 8:
        gl.bindSampler(w[i++], objects[w[i++]]);
        break;
      case 9:
        gl.drawElements(w[i++], w[i++] | 0, w[i++], w[i++] | 0);
        break;
      case 10:
        gl.drawElementsInstanced(
          w[i++],
          w[i++] | 0,
          w[i++],
          w[i++] | 0,
          w[i++] | 0,
        );
        break;
      case 11:
        gl.enable(w[i++]);
        break;
      case 12:
        gl.disable(w[i++]);
        break;
      case 13:
        gl.depthFunc(w[i++]);
        break;
      case 14:
        gl.depthMask(w[i++] !== 0);
        break;
      case 15: {
        const f = f32();
        gl.depthRange(f[i++], f[i++]);
        break;
      }
      case 16:
        gl.stencilFunc(w[i++], w[i++] | 0, w[i++]);
        break;
      case 17:
        gl.stencilOp(w[i++], w[i++], w[i++]);
        break;
      case 18:
        gl.stencilMask(w[i++]);
        break;
      case 19: {
        const f = f32();
        gl.blendColor(f[i++], f[i++], f[i++], f[i++]);
        break;
      }
      case 20:
        gl.blendEquation(w[i++]);
        break;
      case 21:
        gl.blendFunc(w[i++], w[i++]);
        break;
      case 22: {
        const m = w[i++];
        gl.colorMask(
          (m & 1) !== 0,
          (m & 2) !== 0,
          (m & 4) !== 0,
          (m & 8) !== 0,
        );
        break;
      }
      case 23:
        gl.cullFace(w[i++]);
        break;
      case 24:
        gl.frontFace(w[i++]);
        break;
      case 25:
        gl.lineWidth(f32()[i++]);
        break;
      case 26:
        gl.viewport(w[i++] | 0, w[i++] | 0, w[i++] | 0, w[i++] | 0);
        break;
      case 27:
        gl.scissor(w[i++] | 0, w[i++] | 0, w[i++] | 0, w[i++] | 0);
        break;
      case 28:
        gl.bindFramebuffer(w[i++], objects[w[i++]]);
        break;
      case 29: {
        const f = f32();
        gl.clearColor(f[i++], f[i++], f[i++], f[i++]);
        break;
      }
      case 30:
        gl.clearDepth(f32()[i++]);
        break;
      case 31:
        gl.clearStencil(w[i++] | 0);
        break;
      case 32:
        gl.clear(w[i++]);
        break;
      case 33:
        gl.bufferData(w[i++], w[i++] | 0, w[i++]);
        break;
      case 34:
        gl.bufferSubData(w[i++], w[i++] | 0, data, w[i++], w[i++]);
        break;
      case 35: {
        const target = w[i++];
        const n = w[i++];
        const att = [];
        for (let j = 0; j < n; j++) att.push(w[i++]);
        gl.invalidateFramebuffer(target, att);
        break;
      }
      case 36:
        gl.blitFramebuffer(
          w[i++] | 0,
          w[i++] | 0,
          w[i++] | 0,
          w[i++] | 0,
          w[i++] | 0,
          w[i++] | 0,
          w[i++] | 0,
          w[i++] | 0,
          w[i++],
          w[i++],
        );
        break;
      case 37:
        gl.enableVertexAttribArray(w[i++]);
        break;
      case 38:
        gl.vertexAttribPointer(
          w[i++],
          w[i++] | 0,
          w[i++],
          w[i++] !== 0,
          w[i++] | 0,
          w[i++] | 0,
        );
        break;
      case 39:
        gl.vertexAttribDivisor(w[i++], w[i++]);
        break;
      case 40:
        gl.uniform1ui(objects[w[i++]], w[i++]);
        break;
      case 41:
        gl.uniform1f(objects[w[i++]], f32()[i++]);
        break;
      case 42: {
        const loc = objects[w[i++]];
        const f = f32();
        gl.uniform2f(loc, f[i++], f[i++]);
        break;
      }
      case 43: {
        const loc = objects[w[i++]];
        const f = f32();
        gl.uniform3f(loc, f[i++], f[i++], f[i++]);
        break;
      }
      case 44: {
        const loc = objects[w[i++]];
        const n = w[i++];
        gl.uniform4fv(loc, f32(), i, n);
        i += n;
        break;
      }
      case 45: {
        const loc = objects[w[i++]];
        const n = w[i++];
        gl.uniform4uiv(loc, w, i, n);
        i += n;
        break;
      }
      case 46: {
        const loc = objects[w[i++]];
        gl.uniformMatrix4fv(loc, false, f32(), i, 16);
        i += 16;
        break;
      }
      case 47:
        gl.bufferData(w[i++], data, w[i++], w[i++], w[i++]);
        break;
    }
  }
}

export const create_buffer = (c) => store(objects[c].createBuffer());
export const create_vertex_array = (c) => store(objects[c].createVertexArray());
export const create_texture = (c) => store(objects[c].createTexture());
export const create_sampler = (c) => store(objects[c].createSampler());
export const create_framebuffer = (c) => store(objects[c].createFramebuffer());
export const create_renderbuffer = (c) =>
  store(objects[c].createRenderbuffer());
export const create_shader = (c, k) => store(objects[c].createShader(k));
export const create_program = (c) => store(objects[c].createProgram());

export const delete_buffer = (c, s) => {
  objects[c].deleteBuffer(objects[s]);
  free(s);
};
export const delete_vertex_array = (c, s) => {
  objects[c].deleteVertexArray(objects[s]);
  free(s);
};
export const delete_texture = (c, s) => {
  objects[c].deleteTexture(objects[s]);
  free(s);
};
export const delete_sampler = (c, s) => {
  objects[c].deleteSampler(objects[s]);
  free(s);
};
export const delete_framebuffer = (c, s) => {
  objects[c].deleteFramebuffer(objects[s]);
  free(s);
};
export const delete_renderbuffer = (c, s) => {
  objects[c].deleteRenderbuffer(objects[s]);
  free(s);
};
export const delete_shader = (c, s) => {
  objects[c].deleteShader(objects[s]);
  free(s);
};
export function delete_program(c, s) {
  objects[c].deleteProgram(objects[s]);
  const locs = programUniforms.get(s);
  if (locs) {
    for (const loc of locs) free(loc);
    programUniforms.delete(s);
  }
  free(s);
}

export const shader_source = (c, s, src) =>
  objects[c].shaderSource(objects[s], src);
export const compile_shader = (c, s) => objects[c].compileShader(objects[s]);
export const attach_shader = (c, p, s) =>
  objects[c].attachShader(objects[p], objects[s]);
export const link_program = (c, p) => objects[c].linkProgram(objects[p]);
export const get_program_link_status = (c, p) =>
  Boolean(objects[c].getProgramParameter(objects[p], 0x8b82));
export const get_shader_compile_status = (c, s) =>
  Boolean(objects[c].getShaderParameter(objects[s], 0x8b81));
export const get_shader_info_log = (c, s) =>
  objects[c].getShaderInfoLog(objects[s]) ?? "";
export const get_program_info_log = (c, p) =>
  objects[c].getProgramInfoLog(objects[p]) ?? "";
export const get_program_parameter_i32 = (c, p, k) =>
  objects[c].getProgramParameter(objects[p], k) | 0;
export const get_active_uniform_block_name = (c, p, i) =>
  objects[c].getActiveUniformBlockName(objects[p], i) ?? "";
export const get_active_uniform_block_parameter_i32 = (c, p, i, k) =>
  objects[c].getActiveUniformBlockParameter(objects[p], i, k) | 0;
export const uniform_block_binding = (c, p, i, b) =>
  objects[c].uniformBlockBinding(objects[p], i, b);
export function get_uniform_location(c, p, name) {
  const slot = store(objects[c].getUniformLocation(objects[p], name));
  if (slot !== 0) {
    let locs = programUniforms.get(p);
    if (!locs) programUniforms.set(p, (locs = []));
    locs.push(slot);
  }
  return slot;
}
export const get_attrib_location = (c, p, name) =>
  objects[c].getAttribLocation(objects[p], name);

function typedView(Ctor, shift, bytes) {
  return (bytes.byteOffset & ((1 << shift) - 1)) === 0
    ? new Ctor(bytes.buffer, bytes.byteOffset, bytes.byteLength >>> shift)
    : new Ctor(bytes.slice().buffer);
}

export const tex_image_2d_null = (c, t, l, ifmt, w, h, b, fmt, ty) =>
  objects[c].texImage2D(t, l, ifmt, w, h, b, fmt, ty, null);
export const pixel_store_i32 = (c, k, v) => objects[c].pixelStorei(k, v);
export function tex_sub_image_2d(c, x, y, w, h, fmt, ty, bytes) {
  let px = bytes;
  switch (ty) {
    case 0x1403:
    case 0x8363:
    case 0x8034:
    case 0x8033:
    case 0x140b:
      px = typedView(Uint16Array, 1, bytes);
      break;
    case 0x1405:
    case 0x8c3e:
    case 0x8368:
    case 0x8c3b:
    case 0x84fa:
      px = typedView(Uint32Array, 2, bytes);
      break;
    case 0x1406:
      px = typedView(Float32Array, 2, bytes);
      break;
  }
  objects[c].texSubImage2D(0x0de1, 0, x, y, w, h, fmt, ty, px);
}
export const tex_parameter_i32 = (c, t, k, v) =>
  objects[c].texParameteri(t, k, v);
export const generate_mipmap = (c, t) => objects[c].generateMipmap(t);
export const copy_tex_sub_image_2d = (c, t, l, xo, yo, x, y, w, h) =>
  objects[c].copyTexSubImage2D(t, l, xo, yo, x, y, w, h);
export const bind_renderbuffer = (c, t, rb) =>
  objects[c].bindRenderbuffer(t, objects[rb]);
export const renderbuffer_storage = (c, t, ifmt, w, h) =>
  objects[c].renderbufferStorage(t, ifmt, w, h);
export const renderbuffer_storage_multisample = (c, t, s, ifmt, w, h) =>
  objects[c].renderbufferStorageMultisample(t, s, ifmt, w, h);
export const framebuffer_texture_2d = (c, t, att, tt, tex, l) =>
  objects[c].framebufferTexture2D(t, att, tt, objects[tex], l);
export const framebuffer_renderbuffer = (c, t, att, rbt, rb) =>
  objects[c].framebufferRenderbuffer(t, att, rbt, objects[rb]);
export const draw_buffers = (c, bufs) =>
  objects[c].drawBuffers(Array.from(bufs));
export const read_buffer = (c, src) => objects[c].readBuffer(src);
export const check_framebuffer_status = (c, t) =>
  objects[c].checkFramebufferStatus(t);
export const sampler_parameter_i32 = (c, s, k, v) =>
  objects[c].samplerParameteri(objects[s], k, v);
export const sampler_parameter_f32 = (c, s, k, v) =>
  objects[c].samplerParameterf(objects[s], k, v);
export const buffer_data = (c, t, bytes, usage) =>
  objects[c].bufferData(t, bytes, usage);
export const buffer_sub_data = (c, t, off, bytes) =>
  objects[c].bufferSubData(t, off, bytes);
export const read_pixels = (c, x, y, w, h, dst) =>
  objects[c].readPixels(x, y, w, h, 0x1908, 0x1401, dst);

export const get_error = (c) => objects[c].getError();
export const finish = (c) => objects[c].finish();
export const flush = (c) => objects[c].flush();
export const get_parameter_i32 = (c, k) => objects[c].getParameter(k) | 0;
export const get_parameter_f32 = (c, k) =>
  Number(objects[c].getParameter(k)) || 0;
export function get_parameter_f32_slice(c, k, out) {
  const v = objects[c].getParameter(k);
  if (v && v.length) {
    const n = Math.min(v.length, out.length);
    for (let i = 0; i < n; i++) out[i] = v[i];
  }
}
export const get_parameter_string = (c, k) => objects[c].getParameter(k) ?? "";

export const create_query = (c) => store(objects[c].createQuery());
export const begin_query = (c, t, q) => objects[c].beginQuery(t, objects[q]);
export const end_query = (c, t) => objects[c].endQuery(t);
export const get_query_parameter_u32 = (c, q, k) =>
  objects[c].getQueryParameter(objects[q], k) >>> 0;
export const get_query_parameter_u64 = (c, q, k) =>
  Number(objects[c].getQueryParameter(objects[q], k)) || 0;
export const delete_query = (c, s) => {
  objects[c].deleteQuery(objects[s]);
  free(s);
};
