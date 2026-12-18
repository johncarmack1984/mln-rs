// Minimal WebGPU compute sheet painter for the Forecast Lab probe.

export function create_sheet_painter(device, wgsl) {
  const module = device.createShaderModule({ code: wgsl });
  const pipeline = device.createComputePipeline({
    layout: "auto",
    compute: { module, entryPoint: "cs_main" },
  });
  const uniform = device.createBuffer({
    size: 16,
    usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
  });
  return { device, pipeline, uniform, params: new Float32Array(4) };
}

export function render_sheet(painter, texture, seconds) {
  painter.params[0] = seconds;
  painter.device.queue.writeBuffer(painter.uniform, 0, painter.params);
  const bindGroup = painter.device.createBindGroup({
    layout: painter.pipeline.getBindGroupLayout(0),
    entries: [
      { binding: 0, resource: { buffer: painter.uniform } },
      { binding: 1, resource: texture.createView() },
    ],
  });
  const encoder = painter.device.createCommandEncoder();
  const pass = encoder.beginComputePass();
  pass.setPipeline(painter.pipeline);
  pass.setBindGroup(0, bindGroup);
  pass.dispatchWorkgroups(80, 64, 1);
  pass.end();
  painter.device.queue.submit([encoder.finish()]);
}

export function destroy_sheet_painter(painter) {
  painter?.uniform?.destroy();
}
