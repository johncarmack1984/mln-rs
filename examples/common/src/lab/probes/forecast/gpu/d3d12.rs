#![expect(unsafe_code, reason = "Direct3D 12 pipeline and offscreen rendering via windows crate")]

use std::mem::ManuallyDrop;

use mln_d3d12::windows::Win32::Foundation::{HANDLE, RECT};
use mln_d3d12::windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST;
use mln_d3d12::windows::Win32::Graphics::Direct3D12::{
    D3D_ROOT_SIGNATURE_VERSION_1, D3D12_BLEND_DESC, D3D12_COLOR_WRITE_ENABLE_ALL, D3D12_COMMAND_LIST_TYPE_DIRECT,
    D3D12_CPU_DESCRIPTOR_HANDLE, D3D12_CULL_MODE_NONE, D3D12_DEPTH_STENCIL_DESC, D3D12_DESCRIPTOR_HEAP_DESC,
    D3D12_DESCRIPTOR_HEAP_TYPE_RTV, D3D12_FENCE_FLAG_NONE, D3D12_FILL_MODE_SOLID, D3D12_GRAPHICS_PIPELINE_STATE_DESC,
    D3D12_HEAP_FLAG_NONE, D3D12_HEAP_PROPERTIES, D3D12_HEAP_TYPE_DEFAULT, D3D12_INPUT_LAYOUT_DESC,
    D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE, D3D12_RASTERIZER_DESC, D3D12_RENDER_TARGET_BLEND_DESC,
    D3D12_RESOURCE_BARRIER, D3D12_RESOURCE_BARRIER_0, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
    D3D12_RESOURCE_BARRIER_FLAG_NONE, D3D12_RESOURCE_BARRIER_TYPE_TRANSITION, D3D12_RESOURCE_DESC,
    D3D12_RESOURCE_DIMENSION_TEXTURE2D, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, D3D12_RESOURCE_STATE_COPY_SOURCE,
    D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATES, D3D12_RESOURCE_TRANSITION_BARRIER, D3D12_ROOT_CONSTANTS,
    D3D12_ROOT_PARAMETER, D3D12_ROOT_PARAMETER_0, D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS, D3D12_ROOT_SIGNATURE_DESC,
    D3D12_ROOT_SIGNATURE_FLAG_NONE, D3D12_SHADER_BYTECODE, D3D12_SHADER_VISIBILITY_PIXEL, D3D12_VIEWPORT,
    D3D12SerializeRootSignature, ID3D12CommandAllocator, ID3D12DescriptorHeap, ID3D12Fence, ID3D12GraphicsCommandList,
    ID3D12PipelineState, ID3D12Resource, ID3D12RootSignature,
};
use mln_d3d12::windows::Win32::Graphics::Dxgi::Common::{
    DXGI_FORMAT, DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_UNKNOWN, DXGI_SAMPLE_DESC,
};
use mln_d3d12::{D3d12Image, Device, ShaderCompiler, ShaderStage};
use mln_engine::image::{GpuImage, WeakGpuImage};

use super::{SHEET_HEIGHT, SHEET_WIDTH};

const SHADER: &str = include_str!(concat!(env!("OUT_DIR"), "/forecast_sheet.hlsl"));
const MAX_SLOTS: u32 = 8;

struct Slot {
    resource: ID3D12Resource,
    rtv: D3D12_CPU_DESCRIPTOR_HANDLE,
    frame: WeakGpuImage,
}

pub(super) struct Painter {
    device: Device,
    root_signature: ID3D12RootSignature,
    pipeline: ID3D12PipelineState,
    allocator: ID3D12CommandAllocator,
    list: ID3D12GraphicsCommandList,
    rtv_heap: ID3D12DescriptorHeap,
    rtv_step: usize,
    fence: ID3D12Fence,
    fence_value: u64,
    slots: Vec<Slot>,
}

// SAFETY: D3D12 COM objects are thread-safe to move between threads, and
// `Painter` is only mutated through `&mut self`.
unsafe impl Send for Painter {}

impl Painter {
    pub(super) fn new(device: &Device) -> Option<Self> {
        let compiler = ShaderCompiler::new().ok()?;
        let vs = compiler.compile_hlsl(ShaderStage::Vertex, SHADER, "vs_main").ok()?;
        let ps = compiler.compile_hlsl(ShaderStage::Fragment, SHADER, "fs_main").ok()?;
        let dev = device.device();
        // SAFETY: `dev` is a valid D3D12 device owned by the map.
        unsafe {
            let param = D3D12_ROOT_PARAMETER {
                ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
                Anonymous: D3D12_ROOT_PARAMETER_0 {
                    Constants: D3D12_ROOT_CONSTANTS { ShaderRegister: 0, RegisterSpace: 0, Num32BitValues: 4 },
                },
                ShaderVisibility: D3D12_SHADER_VISIBILITY_PIXEL,
            };
            let rs_desc = D3D12_ROOT_SIGNATURE_DESC {
                NumParameters: 1,
                pParameters: &raw const param,
                NumStaticSamplers: 0,
                pStaticSamplers: std::ptr::null(),
                Flags: D3D12_ROOT_SIGNATURE_FLAG_NONE,
            };
            let mut blob = None;
            D3D12SerializeRootSignature(&raw const rs_desc, D3D_ROOT_SIGNATURE_VERSION_1, &raw mut blob, None).ok()?;
            let blob = blob?;
            let bytes = std::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize());
            let root_signature: ID3D12RootSignature = dev.CreateRootSignature(0, bytes).ok()?;

            let mut blend = D3D12_BLEND_DESC::default();
            blend.RenderTarget[0] = D3D12_RENDER_TARGET_BLEND_DESC {
                RenderTargetWriteMask: D3D12_COLOR_WRITE_ENABLE_ALL.0 as u8,
                ..Default::default()
            };
            let mut rtv_formats = [DXGI_FORMAT_UNKNOWN; 8];
            rtv_formats[0] = DXGI_FORMAT_R8G8B8A8_UNORM;
            let pso_desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
                pRootSignature: ManuallyDrop::new(Some(root_signature.clone())),
                VS: D3D12_SHADER_BYTECODE { pShaderBytecode: vs.as_ptr().cast(), BytecodeLength: vs.len() },
                PS: D3D12_SHADER_BYTECODE { pShaderBytecode: ps.as_ptr().cast(), BytecodeLength: ps.len() },
                BlendState: blend,
                SampleMask: u32::MAX,
                RasterizerState: D3D12_RASTERIZER_DESC {
                    FillMode: D3D12_FILL_MODE_SOLID,
                    CullMode: D3D12_CULL_MODE_NONE,
                    ..Default::default()
                },
                DepthStencilState: D3D12_DEPTH_STENCIL_DESC::default(),
                InputLayout: D3D12_INPUT_LAYOUT_DESC::default(),
                PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
                NumRenderTargets: 1,
                RTVFormats: rtv_formats,
                DSVFormat: DXGI_FORMAT::default(),
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                ..Default::default()
            };
            let pipeline: ID3D12PipelineState = dev.CreateGraphicsPipelineState(&raw const pso_desc).ok()?;
            // Drop the cloned root signature held inside ManuallyDrop.
            let _ = ManuallyDrop::into_inner(pso_desc.pRootSignature);

            let allocator: ID3D12CommandAllocator = dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).ok()?;
            let list: ID3D12GraphicsCommandList =
                dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, Some(&pipeline)).ok()?;
            list.Close().ok()?;

            let rtv_heap: ID3D12DescriptorHeap = dev
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
                    NumDescriptors: MAX_SLOTS,
                    ..Default::default()
                })
                .ok()?;
            let rtv_step = dev.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_RTV) as usize;
            let fence: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).ok()?;

            Some(Self {
                device: device.clone(),
                root_signature,
                pipeline,
                allocator,
                list,
                rtv_heap,
                rtv_step,
                fence,
                fence_value: 0,
                slots: Vec::new(),
            })
        }
    }

    pub(super) fn matches(&self, device: &Device) -> bool {
        self.device.device() == device.device()
    }

    pub(super) fn render(&mut self, seconds: f32) -> Option<GpuImage> {
        let idx = if let Some(i) = self.slots.iter().position(|slot| !slot.frame.is_live()) {
            i
        } else if (self.slots.len() as u32) < MAX_SLOTS {
            let slot_idx = self.slots.len();
            let dev = self.device.device();
            // SAFETY: creates a default-heap 2D RGBA8 render target texture.
            let (resource, rtv) = unsafe {
                let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
                let desc = D3D12_RESOURCE_DESC {
                    Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                    Width: u64::from(SHEET_WIDTH),
                    Height: SHEET_HEIGHT,
                    DepthOrArraySize: 1,
                    MipLevels: 1,
                    Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                    SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                    Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
                    ..Default::default()
                };
                let mut resource: Option<ID3D12Resource> = None;
                dev.CreateCommittedResource(
                    &raw const heap,
                    D3D12_HEAP_FLAG_NONE,
                    &raw const desc,
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                    None,
                    &raw mut resource,
                )
                .ok()?;
                let resource = resource?;
                let mut rtv = self.rtv_heap.GetCPUDescriptorHandleForHeapStart();
                rtv.ptr += slot_idx * self.rtv_step;
                dev.CreateRenderTargetView(&resource, None, rtv);
                (resource, rtv)
            };
            self.slots.push(Slot { resource, rtv, frame: WeakGpuImage::default() });
            slot_idx
        } else {
            return None;
        };
        let slot = &mut self.slots[idx];

        // SAFETY: wait for prior execution of our command allocator, then record and submit.
        unsafe {
            if self.fence.GetCompletedValue() < self.fence_value {
                self.fence.SetEventOnCompletion(self.fence_value, HANDLE::default()).ok()?;
            }
            self.allocator.Reset().ok()?;
            self.list.Reset(&self.allocator, Some(&self.pipeline)).ok()?;

            let to_rt =
                transition(&slot.resource, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_RENDER_TARGET);
            self.list.ResourceBarrier(&[to_rt]);
            self.list.OMSetRenderTargets(1, Some(&raw const slot.rtv), false, None);
            self.list.ClearRenderTargetView(slot.rtv, &[0.0, 0.0, 0.0, 0.0], None);
            let vp = D3D12_VIEWPORT {
                TopLeftX: 0.0,
                TopLeftY: 0.0,
                Width: SHEET_WIDTH as f32,
                Height: SHEET_HEIGHT as f32,
                MinDepth: 0.0,
                MaxDepth: 1.0,
            };
            let sc = RECT { left: 0, top: 0, right: SHEET_WIDTH as i32, bottom: SHEET_HEIGHT as i32 };
            self.list.RSSetViewports(&[vp]);
            self.list.RSSetScissorRects(&[sc]);
            self.list.SetGraphicsRootSignature(&self.root_signature);
            self.list.SetGraphicsRoot32BitConstant(0, seconds.to_bits(), 0);
            self.list.IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
            self.list.DrawInstanced(3, 1, 0, 0);
            let to_src =
                transition(&slot.resource, D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_COPY_SOURCE);
            self.list.ResourceBarrier(&[to_src]);
            self.list.Close().ok()?;

            let list: mln_d3d12::windows::Win32::Graphics::Direct3D12::ID3D12CommandList = self.list.clone().into();
            self.device.queue().ExecuteCommandLists(&[Some(list)]);
            let next = self.fence_value + 1;
            self.device.queue().Signal(&self.fence, next).ok()?;
            self.fence_value = next;
        }

        // SAFETY: `slot.resource` is RGBA8Unorm in D3D12_RESOURCE_STATE_COPY_SOURCE
        // on the map's queue and stays intact until dropped.
        let image = unsafe { D3d12Image::new(slot.resource.clone()) };
        let handle = GpuImage::new(image);
        slot.frame = handle.downgrade();
        Some(handle)
    }
}

impl Drop for Painter {
    fn drop(&mut self) {
        // SAFETY: wait for our fence before dropping the allocator and slots.
        unsafe {
            if self.fence.GetCompletedValue() < self.fence_value {
                let _ = self.fence.SetEventOnCompletion(self.fence_value, HANDLE::default());
            }
        }
    }
}

unsafe fn transition(
    resource: &ID3D12Resource,
    before: D3D12_RESOURCE_STATES,
    after: D3D12_RESOURCE_STATES,
) -> D3D12_RESOURCE_BARRIER {
    D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            Transition: ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                // SAFETY: caller drops the barrier immediately after `ResourceBarrier`.
                pResource: unsafe { std::mem::transmute_copy(resource) },
                Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                StateBefore: before,
                StateAfter: after,
            }),
        },
    }
}
