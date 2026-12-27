// Commands refer to WebGPU objects by slot. Slot zero denotes an absent
// attachment or layout. Nothing here retains a view into Wasm memory.
const objects = [null];
const vacant = [];
export function store(value) {
  const slot = vacant.pop() ?? objects.length;
  objects[slot] = value;
  return slot;
}
export function get_handle(slot) {
  return objects[slot];
}
export function free(slot) {
  if (slot === 0) return;
  objects[slot] = null;
  vacant.push(slot);
}
export function destroy_free(slot) {
  objects[slot].destroy();
  free(slot);
}
export function retire(slots) {
  for (let i = 0; i < slots.length; i++) destroy_free(slots[i]);
}

export function release_device(deviceSlot, stateSlot) {
  const device = objects[deviceSlot];
  const state = objects[stateSlot];
  if (device && state?.onError) {
    device.removeEventListener("uncapturederror", state.onError);
  }
  free(stateSlot);
  free(deviceSlot);
}

function pack_device(device, isFallback) {
  const state = {};
  device.lost.then((info) => {
    state.lost =
      "the WebGPU device was lost (" + info.reason + "): " + info.message;
  });
  // Report submission failures through the same listener as resource errors,
  // avoiding three async scopes per frame.
  state.onError = (event) => {
    state.error ??= event.error.message;
  };
  device.addEventListener("uncapturederror", state.onError);
  const limits = device.limits;
  const depth = device.features.has("depth32float-stencil8");
  return new Uint32Array([
    store(device),
    store(device.queue),
    store(state),
    depth,
    limits.minUniformBufferOffsetAlignment,
    limits.minStorageBufferOffsetAlignment,
    limits.maxTextureDimension2D,
    limits.maxStorageBuffersPerShaderStage,
    limits.maxStorageTexturesPerShaderStage,
    limits.maxComputeWorkgroupSizeX,
    limits.maxComputeWorkgroupSizeY,
    limits.maxComputeInvocationsPerWorkgroup,
    isFallback,
    Math.min(limits.maxBufferSize, 0xffffffff),
    limits.maxImmediateSize >= 4 &&
      typeof globalThis.GPURenderPassEncoder?.prototype.setImmediates ===
        "function" &&
      typeof globalThis.GPURenderBundleEncoder?.prototype.setImmediates ===
        "function",
    globalThis.GPUTextureUsage?.TRANSIENT_ATTACHMENT,
  ]);
}

export function wrap_device(device) {
  if (!device || !device.queue || !device.limits || !device.features) {
    return null;
  }
  return pack_device(device, false);
}

export async function request_device(preference) {
  const gpu = globalThis.navigator?.gpu;
  if (!gpu) return null;
  const adapter = await gpu.requestAdapter({
    powerPreference: [undefined, "low-power", "high-performance"][preference],
  });
  if (!adapter) return null;
  const depth = adapter.features.has("depth32float-stencil8");
  const device = await adapter.requestDevice({
    requiredFeatures: depth ? ["depth32float-stencil8"] : [],
    requiredLimits: {
      maxTextureDimension2D: adapter.limits.maxTextureDimension2D,
    },
  });
  return pack_device(
    device,
    adapter.info?.isFallbackAdapter ?? adapter.isFallbackAdapter,
  );
}
export function device_lost(slot) {
  return objects[slot].lost;
}
export function take_device_error(slot) {
  const state = objects[slot];
  const error = state.error;
  state.error = undefined;
  return error;
}

// In TextureFormat order.
const formats = [
  "r8unorm",
  "r16float",
  "r32float",
  "rgba8unorm",
  "rgba8unorm-srgb",
  "bgra8unorm",
  "bgra8unorm-srgb",
  "rgb10a2unorm",
  "rgba16float",
  "rgba32float",
  "depth16unorm",
  "depth32float",
  "depth24plus-stencil8",
  "depth32float-stencil8",
  "rg8unorm",
];
export function preferred_canvas_format() {
  return formats.indexOf(navigator.gpu.getPreferredCanvasFormat());
}
export function get_canvas_context(canvas) {
  const context = canvas.getContext("webgpu");
  return context ? store(context) : 0;
}
export function configure_context(slot, device, format, usage, width, height) {
  const context = objects[slot];
  const canvas = context.canvas;
  if (canvas.width !== width) canvas.width = width;
  if (canvas.height !== height) canvas.height = height;
  context.configure({
    device: objects[device],
    format: formats[format],
    usage,
    alphaMode: "premultiplied",
  });
}
export function unconfigure_context(slot) {
  objects[slot].unconfigure();
  free(slot);
}
export function current_texture(slot, size) {
  try {
    const texture = objects[slot].getCurrentTexture();
    size[0] = texture.width;
    size[1] = texture.height;
    return store(texture);
  } catch {
    return 0;
  }
}
export function texture_info(texture, info) {
  if (
    !globalThis.GPUTexture ||
    !(texture instanceof GPUTexture) ||
    texture.dimension !== "2d" ||
    texture.mipLevelCount !== 1 ||
    texture.depthOrArrayLayers !== 1 ||
    texture.sampleCount !== 1 ||
    !(texture.usage & GPUTextureUsage.RENDER_ATTACHMENT)
  )
    return false;
  info.set([
    texture.width,
    texture.height,
    formats.indexOf(texture.format),
    texture.usage,
  ]);
  return true;
}
export function copy_texture_info(texture, info) {
  if (
    !globalThis.GPUTexture ||
    !(texture instanceof GPUTexture) ||
    texture.dimension !== "2d" ||
    texture.sampleCount !== 1 ||
    texture.format !== "rgba8unorm" ||
    !(texture.usage & GPUTextureUsage.COPY_SRC)
  )
    return false;
  info.set([texture.width, texture.height]);
  return true;
}
export function same_object(a, b) {
  return objects[a] === objects[b];
}
export function copy_texture_regions(encoder, src, dst, regions) {
  const enc = objects[encoder],
    from = objects[src],
    to = objects[dst];
  for (let i = 0; i < regions.length; i += 6) {
    enc.copyTextureToTexture(
      { texture: from, origin: [regions[i], regions[i + 1]] },
      { texture: to, origin: [regions[i + 2], regions[i + 3]] },
      [regions[i + 4], regions[i + 5]],
    );
  }
}
export function create_texture(
  device,
  width,
  height,
  mipLevelCount,
  sampleCount,
  format,
  usage,
) {
  return store(
    objects[device].createTexture({
      size: [width, height],
      mipLevelCount,
      sampleCount,
      format: formats[format],
      usage,
    }),
  );
}
export function create_texture_view(texture, baseMipLevel, mipLevelCount) {
  return store(
    objects[texture].createView(
      mipLevelCount ? { baseMipLevel, mipLevelCount } : undefined,
    ),
  );
}
export function write_texture(
  queue,
  texture,
  x,
  y,
  width,
  height,
  bytesPerRow,
  data,
) {
  objects[queue].writeTexture(
    { texture: objects[texture], origin: [x, y] },
    data,
    { bytesPerRow },
    [width, height],
  );
}
export function copy_external_image(
  queue,
  texture,
  x,
  y,
  width,
  height,
  source,
) {
  objects[queue].copyExternalImageToTexture(
    { source },
    { texture: objects[texture], origin: [x, y], premultipliedAlpha: true },
    [width, height],
  );
}
export function create_buffer(device, size, usage) {
  return store(objects[device].createBuffer({ size, usage }));
}
export function write_buffer(queue, buffer, offset, data) {
  objects[queue].writeBuffer(objects[buffer], offset, data);
}
export function write_buffer_host(queue, buffer, offset, data, length) {
  objects[queue].writeBuffer(objects[buffer], offset, data, 0, length);
}
export function copy_buffers(encoder, staging, copies) {
  const target = objects[encoder],
    source = objects[staging];
  for (let i = 0; i < copies.length; i += 4) {
    target.copyBufferToBuffer(
      source,
      copies[i],
      objects[copies[i + 1]],
      copies[i + 2],
      copies[i + 3],
    );
  }
}
export function copy_texture_to_buffer(
  encoder,
  texture,
  x,
  y,
  width,
  height,
  buffer,
  bytesPerRow,
) {
  objects[encoder].copyTextureToBuffer(
    { texture: objects[texture], origin: [x, y] },
    { buffer: objects[buffer], bytesPerRow },
    [width, height],
  );
}
export function start_readback(buffer) {
  const state = { status: 0 };
  objects[buffer].mapAsync(GPUMapMode.READ).then(
    () => {
      state.status = 1;
    },
    () => {
      state.status = 2;
    },
  );
  return store(state);
}
export function poll_readback(slot) {
  return objects[slot].status;
}
export function finish_readback(buffer, state, stride, rowSize, rows, output) {
  free(state);
  const source = objects[buffer];
  const bytes = new Uint8Array(source.getMappedRange());
  if (stride === rowSize) output.set(bytes);
  else
    for (let row = 0; row < rows; row++)
      output.set(
        bytes.subarray(row * stride, row * stride + rowSize),
        row * rowSize,
      );
  source.unmap();
}

const compare = [
  "never",
  "less",
  "equal",
  "less-equal",
  "greater",
  "not-equal",
  "greater-equal",
  "always",
];
export function create_sampler(device, flags, maxAnisotropy, comparison) {
  const filter = flags & 1 ? "linear" : "nearest";
  const mips = !!(flags & 8);
  return store(
    objects[device].createSampler({
      addressModeU: flags & 2 ? "repeat" : "clamp-to-edge",
      addressModeV: flags & 4 ? "repeat" : "clamp-to-edge",
      magFilter: filter,
      minFilter: filter,
      mipmapFilter: mips ? "linear" : "nearest",
      lodMaxClamp: mips ? 32 : 0,
      maxAnisotropy,
      compare: compare[comparison],
    }),
  );
}
export function create_shader_module(device, code) {
  return store(objects[device].createShaderModule({ code }));
}
const bindingKinds = [
  { buffer: { type: "uniform" } },
  { buffer: { type: "read-only-storage" } },
  { buffer: { type: "uniform", hasDynamicOffset: true, minBindingSize: 32 } },
  { sampler: { type: "filtering" } },
  { sampler: { type: "non-filtering" } },
  { texture: { sampleType: "float" } },
  { texture: { sampleType: "unfilterable-float" } },
  { sampler: { type: "comparison" } },
  { texture: { sampleType: "depth" } },
];
export function create_bind_group_layout(device, data) {
  const entries = [];
  for (let i = 0; i < data.length; i += 3) {
    entries.push({
      binding: data[i],
      visibility: data[i + 1],
      ...bindingKinds[data[i + 2]],
    });
  }
  return store(objects[device].createBindGroupLayout({ entries }));
}
export function create_pipeline_layout(device, layouts, immediateSize) {
  return store(
    objects[device].createPipelineLayout({
      bindGroupLayouts: Array.from(layouts, get_handle),
      immediateSize,
    }),
  );
}
export function create_bind_group(device, layout, data) {
  const entries = [];
  for (let i = 0; i < data.length; i += 5) {
    const value = objects[data[i + 2]];
    const resource = data[i + 1]
      ? value
      : { buffer: value, offset: data[i + 3], size: data[i + 4] };
    entries.push({ binding: data[i], resource });
  }
  return store(
    objects[device].createBindGroup({ layout: objects[layout], entries }),
  );
}

const vertexFormats = [
  "sint8",
  "sint8x2",
  "sint8x4",
  "uint8",
  "uint8x2",
  "uint8x4",
  "unorm8x4",
  "sint16",
  "sint16x2",
  "sint16x4",
  "uint16",
  "uint16x2",
  "uint16x4",
  "sint32",
  "sint32x2",
  "sint32x3",
  "sint32x4",
  "uint32",
  "uint32x2",
  "uint32x3",
  "uint32x4",
  "float32",
  "float32x2",
  "float32x3",
  "float32x4",
];
const stencilOps = [
  "zero",
  "keep",
  "replace",
  "increment-clamp",
  "decrement-clamp",
  "invert",
  "increment-wrap",
  "decrement-wrap",
];
const blendOps = ["add", "subtract", "reverse-subtract", "max"];
const factors = [
  "zero",
  "one",
  "src",
  "one-minus-src",
  "src-alpha",
  "one-minus-src-alpha",
  "dst-alpha",
  "one-minus-dst-alpha",
  "dst",
  "one-minus-dst",
  "src-alpha-saturated",
  "constant",
  "one-minus-constant",
  "constant",
  "one-minus-constant",
];
const topologies = [
  "point-list",
  "line-list",
  "line-strip",
  "triangle-strip",
  "triangle-list",
];
const cullModes = ["none", "front", "back"];

// The fixed fields precede the variable-length vertex layouts.
export function create_render_pipeline(device, layout, vertex, fragment, data) {
  const [
    color,
    depth,
    sampleCount,
    writeMask,
    blend,
    operation,
    src,
    dst,
    topology,
    clockwise,
    cull,
    depthWrite,
    depthTest,
    stencil,
    stencilTest,
    fail,
    depthFail,
    pass,
    readMask,
    stencilMask,
    count,
  ] = data;
  const buffers = [];
  let i = 21;
  for (let slot = 0; slot < count; slot++) {
    const arrayStride = data[i++],
      stepMode = data[i++] ? "instance" : "vertex",
      n = data[i++];
    const attributes = [];
    for (let j = 0; j < n; j++)
      attributes.push({
        format: vertexFormats[data[i++]],
        offset: data[i++],
        shaderLocation: data[i++],
      });
    buffers.push({ arrayStride, stepMode, attributes });
  }
  const targets = [];
  if (formats[color]) {
    const target = { format: formats[color], writeMask };
    if (blend) {
      const component = {
        operation: blendOps[operation],
        srcFactor: factors[src],
        dstFactor: factors[dst],
      };
      target.blend = { color: component, alpha: component };
    }
    targets.push(target);
  }
  const primitive = {
    topology: topologies[topology],
    frontFace: clockwise ? "cw" : "ccw",
    cullMode: cullModes[cull],
  };
  if (primitive.topology.endsWith("-strip"))
    primitive.stripIndexFormat = "uint16";
  const descriptor = {
    layout: objects[layout],
    primitive,
    multisample: { count: sampleCount },
    vertex: { module: objects[vertex], entryPoint: "main", buffers },
    fragment: { module: objects[fragment], entryPoint: "main", targets },
  };
  if (formats[depth]) {
    const ds = {
      format: formats[depth],
      depthWriteEnabled: !!depthWrite,
      depthCompare: compare[depthTest],
    };
    if (stencil) {
      const face = {
        compare: compare[stencilTest],
        failOp: stencilOps[fail],
        depthFailOp: stencilOps[depthFail],
        passOp: stencilOps[pass],
      };
      ds.stencilFront = face;
      ds.stencilBack = face;
      ds.stencilReadMask = readMask;
      ds.stencilWriteMask = stencilMask;
    }
    descriptor.depthStencil = ds;
  }
  return store(objects[device].createRenderPipeline(descriptor));
}

// A texture keeps the bind groups for its mip chain. Pipeline objects are
// shared by every texture of the same device, format and generation method.
export function mip_pipeline(device, code, format, compute) {
  const gpu = objects[device],
    module = gpu.createShaderModule({ code });
  const pipeline = compute
    ? gpu.createComputePipeline({
        layout: "auto",
        compute: { module, entryPoint: "main" },
      })
    : gpu.createRenderPipeline({
        layout: "auto",
        vertex: { module, entryPoint: "vs_main" },
        fragment: {
          module,
          entryPoint: "fs_main",
          targets: [{ format: formats[format] }],
        },
      });
  return store({
    pipeline,
    layout: pipeline.getBindGroupLayout(0),
    sampler: gpu.createSampler({ minFilter: "linear", magFilter: "linear" }),
  });
}
export function mip_chain(device, program, texture, count, compute) {
  const { pipeline, layout, sampler } = objects[program];
  const views = Array.from({ length: count }, (_, baseMipLevel) =>
    objects[texture].createView({ baseMipLevel, mipLevelCount: 1 }),
  );
  const groups = [];
  for (let i = 1; i < count; i++) {
    const entries = [
      { binding: 0, resource: views[i - 1] },
      { binding: 1, resource: sampler },
    ];
    if (compute) entries.push({ binding: 2, resource: views[i] });
    groups.push(objects[device].createBindGroup({ layout, entries }));
  }
  return store({ pipeline, groups, views });
}
export function generate_mips(encoder, chain, width, height, compute) {
  const { pipeline, groups, views } = objects[chain];
  const target = objects[encoder];
  if (compute) {
    const pass = target.beginComputePass();
    pass.setPipeline(pipeline);
    for (let i = 0; i < groups.length; i++) {
      width = Math.max(1, width >> 1);
      height = Math.max(1, height >> 1);
      pass.setBindGroup(0, groups[i]);
      pass.dispatchWorkgroups(Math.ceil(width / 8), Math.ceil(height / 8));
    }
    pass.end();
  } else {
    for (let i = 0; i < groups.length; i++) {
      const pass = target.beginRenderPass({
        colorAttachments: [
          { view: views[i + 1], loadOp: "clear", storeOp: "store" },
        ],
      });
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, groups[i]);
      pass.draw(3);
      pass.end();
    }
  }
}

export function create_command_encoder(device) {
  return store(objects[device].createCommandEncoder());
}
export function begin_render_pass(
  encoder,
  color,
  clearColor,
  storeColor,
  resolveTarget,
  depth,
  ops,
  clear,
) {
  const colorAttachments = [];
  if (color) {
    const attachment = {
      view: objects[color],
      loadOp: clearColor ? "clear" : "load",
      storeOp: storeColor ? "store" : "discard",
    };
    if (clearColor)
      attachment.clearValue = [clear[0], clear[1], clear[2], clear[3]];
    if (resolveTarget) attachment.resolveTarget = objects[resolveTarget];
    colorAttachments.push(attachment);
  }
  const descriptor = { colorAttachments };
  if (depth) {
    const ds = {
      view: objects[depth],
      depthLoadOp: ops & 1 ? "clear" : "load",
      depthStoreOp: ops & 2 ? "store" : "discard",
    };
    if (ops & 1) ds.depthClearValue = clear[4];
    if (ops & 4) {
      ds.stencilLoadOp = ops & 8 ? "clear" : "load";
      ds.stencilStoreOp = ops & 16 ? "store" : "discard";
      if (ops & 8) ds.stencilClearValue = clear[5];
    }
    descriptor.depthStencilAttachment = ds;
  }
  return store(objects[encoder].beginRenderPass(descriptor));
}

// Both encoder types accept the same draw commands. Dynamic state and
// bundle replay occur only in the enclosing render pass.
function run(pass, words) {
  const floats = new Float32Array(words.buffer, words.byteOffset, words.length);
  for (let i = 0; i < words.length;) {
    switch (words[i++]) {
      case 0:
        pass.setPipeline(objects[words[i++]]);
        break;
      case 1:
        pass.setBindGroup(words[i++], objects[words[i++]]);
        break;
      case 2:
        pass.setBindGroup(words[i++], objects[words[i++]], words, i++, 1);
        break;
      case 3:
        pass.setVertexBuffer(
          words[i++],
          objects[words[i++]],
          words[i++],
          words[i++],
        );
        break;
      case 4:
        pass.setIndexBuffer(objects[words[i++]], "uint16");
        break;
      case 5:
        pass.drawIndexed(
          words[i++],
          words[i++],
          words[i++],
          words[i++] | 0,
          words[i++],
        );
        break;
      case 6:
        pass.setViewport(
          0,
          0,
          words[i++],
          words[i++],
          floats[i++],
          floats[i++],
        );
        break;
      case 7:
        pass.setScissorRect(words[i++], words[i++], words[i++], words[i++]);
        break;
      case 8:
        pass.setStencilReference(words[i++]);
        break;
      case 9:
        pass.setBlendConstant({
          r: floats[i++],
          g: floats[i++],
          b: floats[i++],
          a: floats[i++],
        });
        break;
      case 10:
        pass.executeBundles(objects[words[i++]]);
        break;
      case 11:
        pass.setImmediates(0, words, i++, 1);
        break;
    }
  }
}
export function exec_cmds(pass, words) {
  run(objects[pass], words);
}
export function record_bundle(device, color, depth, sampleCount, words) {
  const encoder = objects[device].createRenderBundleEncoder({
    colorFormats: formats[color] ? [formats[color]] : [],
    depthStencilFormat: formats[depth],
    sampleCount,
  });
  run(encoder, words);
  return store([encoder.finish()]);
}
export function end_pass(slot) {
  objects[slot].end();
  free(slot);
}
export function submit(queue, writes, commands) {
  const buffers = [];
  if (writes) {
    buffers.push(objects[writes].finish());
    free(writes);
  }
  if (commands) {
    buffers.push(objects[commands].finish());
    free(commands);
  }
  if (buffers.length) objects[queue].submit(buffers);
}
