//! The soft shadow where surfaces come close to each other (`post.occlusion`): the opaque meshes' depth as the camera
//! sees them at half the size of the view, how open each place is, and a blur. The lit pass dims only the light that
//! comes from all around by it.

use glam::Mat4;
use orbital_canvas_base::scene3d::model::OcclusionSettings;

const FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::R8Unorm;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Eye {
    view_proj: [[f32; 4]; 4],
    from_clip: [[f32; 4]; 4],
    camera: [f32; 4],
    how: [f32; 4],
}

struct Targets {
    size: (u32, u32),
    depth: wgpu::TextureView,
    raw: wgpu::TextureView,
    even: wgpu::TextureView,
}

impl Drop for Targets {
    fn drop(&mut self) {
        for view in [&self.depth, &self.raw, &self.even] {
            crate::render_target::retire_view(view);
        }
    }
}

impl Drop for Occlusion {
    fn drop(&mut self) {
        crate::render_target::retire_buffer(&self.eye);
    }
}

pub struct Occlusion {
    layout: wgpu::BindGroupLayout,
    open: wgpu::RenderPipeline,
    even: wgpu::RenderPipeline,
    eye: wgpu::Buffer,
    targets: Option<Targets>,
}

impl Occlusion {
    pub fn new(device: &wgpu::Device) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("scene3d occlusion"),
            source: wgpu::ShaderSource::Wgsl(include_str!("occlusion.wgsl").into()),
        });
        let texture = |binding, sample_type| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Texture {
                sample_type,
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("scene3d occlusion"),
            entries: &[
                texture(0, wgpu::TextureSampleType::Depth),
                texture(1, wgpu::TextureSampleType::Float { filterable: true }),
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("scene3d occlusion"),
            bind_group_layouts: &[&layout],
            push_constant_ranges: &[],
        });
        let pipeline = |entry: &str| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("scene3d occlusion"),
                layout: Some(&pipeline_layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some("vs_whole"),
                    buffers: &[],
                    compilation_options: Default::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some(entry),
                    targets: &[Some(FORMAT.into())],
                    compilation_options: Default::default(),
                }),
                primitive: Default::default(),
                depth_stencil: None,
                multisample: Default::default(),
                multiview: None,
                cache: None,
            })
        };
        Self {
            open: pipeline("fs_open"),
            even: pipeline("fs_even"),
            eye: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("scene3d occlusion"),
                size: std::mem::size_of::<Eye>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            layout,
            targets: None,
        }
    }

    pub(super) fn release(&mut self) {
        self.targets = None;
    }

    /// The depth the opaque meshes are drawn into for a view of `width` by `height`.
    pub fn depth(&mut self, device: &wgpu::Device, width: u32, height: u32) -> &wgpu::TextureView {
        let size = (width.div_ceil(2).max(1), height.div_ceil(2).max(1));
        if self.targets.as_ref().is_some_and(|t| t.size != size) {
            self.targets = None;
        }
        let texture = |format| {
            device
                .create_texture(&wgpu::TextureDescriptor {
                    label: Some("scene3d occlusion"),
                    size: wgpu::Extent3d {
                        width: size.0,
                        height: size.1,
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format,
                    usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                        | wgpu::TextureUsages::TEXTURE_BINDING,
                    view_formats: &[],
                })
                .create_view(&Default::default())
        };
        &self
            .targets
            .get_or_insert_with(|| Targets {
                size,
                depth: texture(wgpu::TextureFormat::Depth32Float),
                raw: texture(FORMAT),
                even: texture(FORMAT),
            })
            .depth
    }

    /// How open each place is, from the depth drawn before; `None` where no depth was asked for. `white` stands in for
    /// the picture the first pass does not read.
    #[allow(clippy::too_many_arguments)]
    pub fn encode(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        view_proj: Mat4,
        camera: [f32; 3],
        settings: OcclusionSettings,
        white: &wgpu::TextureView,
    ) -> Option<&wgpu::TextureView> {
        let targets = self.targets.as_ref()?;
        let eye = Eye {
            view_proj: view_proj.to_cols_array_2d(),
            from_clip: view_proj.inverse().to_cols_array_2d(),
            camera: [camera[0], camera[1], camera[2], settings.radius],
            how: [settings.strength, 0.0, 0.0, 0.0],
        };
        queue.write_buffer(&self.eye, 0, bytemuck::bytes_of(&eye));
        for (pipeline, input, output) in [
            (&self.open, white, &targets.raw),
            (&self.even, &targets.raw, &targets.even),
        ] {
            let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("scene3d occlusion"),
                layout: &self.layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(&targets.depth),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(input),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: self.eye.as_entire_binding(),
                    },
                ],
            });
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("scene3d occlusion"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: output,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::WHITE),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: crate::pass_times::pass("scene3d occlusion").as_ref().map(crate::pass_times::Stamp::render),
                occlusion_query_set: None,
            });
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, &group, &[]);
            pass.draw(0..3, 0..1);
        }
        Some(&targets.even)
    }
}
