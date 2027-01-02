//! What lies between the scene and the eye, drawn on the linear picture before bloom: haze near the ground with the
//! sun's shafts in it (`post.air`), a lens sharp at one distance (`post.focus`) and the colour of a place
//! (`post.grade`), and the picture as a drawing (`post.ink`). Also how far the opaque scene lies from the camera, for the surfaces that mirror it.

use glam::Mat4;
use orbital_canvas_base::scene3d::model::PostSettings;
use orbital_canvas_base::shaders::Wgsl;

const FORMAT: wgpu::TextureFormat = super::post::HDR_FORMAT;
const FAR_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::R16Float;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Uniform {
    from_clip: [[f32; 4]; 4],
    light_view_proj: [[f32; 4]; 4],
    camera: [f32; 4],
    to_light: [f32; 4],
    sun: [f32; 4],
    air: [f32; 4],
    shape: [f32; 4],
    focus: [f32; 4],
    grade: [f32; 4],
    shade: [f32; 4],
    light: [f32; 4],
    ink: [f32; 4],
    strokes: [f32; 4],
}

/// The view a frame is seen through, and its sun.
#[derive(Clone, Copy)]
pub struct Sight {
    pub view_proj: Mat4,
    pub light_view_proj: [[f32; 4]; 4],
    pub camera: [f32; 3],
    pub time: f32,
    pub to_light: [f32; 4],
    pub sun: [f32; 4],
    /// The shadow map's bias; `None` without a shadow.
    pub shadow: Option<f32>,
}

struct Targets {
    size: (u32, u32),
    behind: wgpu::TextureView,
    far: wgpu::TextureView,
    air: wgpu::TextureView,
    out: wgpu::TextureView,
    /// What the blur reads: the scene behind its haze and how far it lies. Made for the first frame with a focus.
    taken: Option<(wgpu::TextureView, wgpu::TextureView)>,
}

impl Drop for Targets {
    fn drop(&mut self) {
        for view in [&self.behind, &self.far, &self.air, &self.out] {
            crate::render_target::retire_view(view);
        }
        if let Some((seen, far)) = &self.taken {
            crate::render_target::retire_view(seen);
            crate::render_target::retire_view(far);
        }
    }
}

impl Drop for Lens {
    fn drop(&mut self) {
        crate::render_target::retire_buffer(&self.uniform);
    }
}

pub struct Lens {
    layout: wgpu::BindGroupLayout,
    pipeline_layout: wgpu::PipelineLayout,
    /// The program's own drawing, by its WGSL's key: made when it is first shown.
    drawing: Option<(u64, wgpu::RenderPipeline)>,
    far: wgpu::RenderPipeline,
    air: wgpu::RenderPipeline,
    lens: wgpu::RenderPipeline,
    take: wgpu::RenderPipeline,
    blur: wgpu::RenderPipeline,
    uniform: wgpu::Buffer,
    smooth: wgpu::Sampler,
    targets: Option<Targets>,
}

/// Whether a frame with these settings is seen through anything.
pub fn wanted(post: &PostSettings) -> bool {
    post.air.is_some() || post.focus.is_some() || post.grade.is_some() || post.ink.is_some()
}

fn texture(device: &wgpu::Device, (width, height): (u32, u32), format: wgpu::TextureFormat) -> wgpu::TextureView {
    device
        .create_texture(&wgpu::TextureDescriptor {
            label: Some("scene3d lens"),
            size: wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        })
        .create_view(&Default::default())
}

fn pipeline(
    device: &wgpu::Device,
    layout: &wgpu::PipelineLayout,
    shader: &wgpu::ShaderModule,
    entry: &str,
    targets: &[Option<wgpu::ColorTargetState>],
) -> wgpu::RenderPipeline {
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("scene3d lens"),
        layout: Some(layout),
        vertex: wgpu::VertexState {
            module: shader,
            entry_point: Some("vs_whole"),
            buffers: &[],
            compilation_options: Default::default(),
        },
        fragment: Some(wgpu::FragmentState {
            module: shader,
            entry_point: Some(entry),
            targets,
            compilation_options: Default::default(),
        }),
        primitive: Default::default(),
        depth_stencil: None,
        multisample: Default::default(),
        multiview: None,
        cache: None,
    })
}

impl Lens {
    pub fn new(device: &wgpu::Device) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("scene3d lens"),
            source: wgpu::ShaderSource::Wgsl(orbital_canvas_base::shaders::LENS.into()),
        });
        let entry = |binding, ty| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty,
            count: None,
        };
        let texture = |sample_type| wgpu::BindingType::Texture {
            sample_type,
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        };
        let color = texture(wgpu::TextureSampleType::Float { filterable: true });
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("scene3d lens"),
            entries: &[
                entry(0, color),
                entry(1, texture(wgpu::TextureSampleType::Depth)),
                entry(2, texture(wgpu::TextureSampleType::Depth)),
                entry(3, wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Comparison)),
                entry(
                    4,
                    wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                ),
                entry(5, color),
                entry(6, wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering)),
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("scene3d lens"),
            bind_group_layouts: &[&layout],
            push_constant_ranges: &[],
        });
        let pipeline = |entry: &str, targets: &[Option<wgpu::ColorTargetState>]| pipeline(device, &pipeline_layout, &shader, entry, targets);
        Self {
            far: pipeline("fs_far", &[Some(FORMAT.into())]),
            air: pipeline("fs_air", &[Some(FORMAT.into())]),
            lens: pipeline("fs_lens", &[Some(FORMAT.into())]),
            take: pipeline("fs_take", &[Some(FORMAT.into()), Some(FAR_FORMAT.into())]),
            blur: pipeline("fs_blur", &[Some(FORMAT.into())]),
            uniform: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("scene3d lens"),
                size: std::mem::size_of::<Uniform>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            smooth: device.create_sampler(&wgpu::SamplerDescriptor {
                label: Some("scene3d lens"),
                mag_filter: wgpu::FilterMode::Linear,
                min_filter: wgpu::FilterMode::Linear,
                ..Default::default()
            }),
            layout,
            pipeline_layout,
            drawing: None,
            targets: None,
        }
    }

    fn targets(&mut self, device: &wgpu::Device, size: (u32, u32)) -> &Targets {
        if self.targets.as_ref().is_some_and(|t| t.size != size) {
            self.targets = None;
        }
        self.targets.get_or_insert_with(|| {
            let half = (size.0.div_ceil(2).max(1), size.1.div_ceil(2).max(1));
            let texture = |size, format| texture(device, size, format);
            Targets {
                size,
                behind: texture(half, wgpu::TextureFormat::Depth32Float),
                far: texture(half, FORMAT),
                air: texture(half, FORMAT),
                out: texture((size.0.max(1), size.1.max(1)), FORMAT),
                taken: None,
            }
        })
    }

    pub(super) fn release(&mut self) {
        self.targets = None;
    }

    /// The depth the scene without its mirrors is drawn into, for a view of `size`.
    pub fn behind(&mut self, device: &wgpu::Device, size: (u32, u32)) -> wgpu::TextureView {
        self.targets(device, size).behind.clone()
    }

    /// Take the program's own drawing for the frames that follow, or none.
    pub fn draw_as(&mut self, device: &wgpu::Device, wgsl: Option<&Wgsl>) {
        if self.drawing.as_ref().map(|(key, _)| *key) == wgsl.map(Wgsl::key) {
            return;
        }
        self.drawing = wgsl.map(|wgsl| {
            let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("scene3d drawing"),
                source: wgpu::ShaderSource::Wgsl(orbital_canvas_base::shaders::drawing_source(wgsl).into()),
            });
            (wgsl.key(), pipeline(device, &self.pipeline_layout, &shader, "fs_drawing", &[Some(FORMAT.into())]))
        });
    }

    pub fn see(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, sight: Sight, post: &PostSettings) {
        if let Some(t) = &mut self.targets {
            let size = (t.size.0.max(1), t.size.1.max(1));
            let held = t.taken.take();
            if post.focus.is_some_and(|f| f.blur > 0.0) {
                t.taken = Some(held.unwrap_or_else(|| (texture(device, size, FORMAT), texture(device, size, FAR_FORMAT))));
            } else if let Some((seen, far)) = held {
                crate::render_target::retire_view(&seen);
                crate::render_target::retire_view(&far);
            }
        }
        let air = post.air;
        let grade = post.grade;
        let per_mille = 0.001 * self.targets.as_ref().map_or(0.0, |t| t.size.1 as f32);
        let [r, g, b, _] = sight.sun;
        let [x, y, z, _] = sight.to_light;
        queue.write_buffer(
            &self.uniform,
            0,
            bytemuck::bytes_of(&Uniform {
                from_clip: sight.view_proj.inverse().to_cols_array_2d(),
                light_view_proj: sight.light_view_proj,
                camera: [sight.camera[0], sight.camera[1], sight.camera[2], sight.time],
                to_light: [x, y, z, sight.shadow.is_some() as u32 as f32],
                sun: [r, g, b, air.map_or(0.0, |a| a.shafts)],
                air: air.map_or([0.0; 4], |a| [a.color[0], a.color[1], a.color[2], a.dense]),
                shape: air.map_or([0.0, 1.0, 1.0, 0.0], |a| {
                    [a.base, a.height, a.reach, sight.shadow.unwrap_or(0.0)]
                }),
                focus: post.focus.map_or([0.0; 4], |f| [f.at, f.range, f.blur * per_mille, 0.0]),
                grade: grade.map_or([0.0; 4], |g| [g.exposure, g.contrast, g.saturation, 1.0]),
                shade: grade.map_or([1.0; 4], |g| [g.shade[0], g.shade[1], g.shade[2], 1.0]),
                ink: post.ink.map_or([0.0; 4], |i| [i.color[0], i.color[1], i.color[2], i.width * per_mille]),
                strokes: post.ink.map_or([0.0; 4], |i| [i.detail, i.paint * per_mille, i.tones, i.hatch]),
                light: grade.map_or([1.0; 4], |g| [g.light[0], g.light[1], g.light[2], 1.0]),
            }),
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn run(
        &self,
        name: &str,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        pipeline: &wgpu::RenderPipeline,
        [scene, depth, shadow, air]: [&wgpu::TextureView; 4],
        shadow_sampler: &wgpu::Sampler,
        outputs: &[&wgpu::TextureView],
    ) {
        let view = |binding, view| wgpu::BindGroupEntry {
            binding,
            resource: wgpu::BindingResource::TextureView(view),
        };
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("scene3d lens"),
            layout: &self.layout,
            entries: &[
                view(0, scene),
                view(1, depth),
                view(2, shadow),
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::Sampler(shadow_sampler),
                },
                wgpu::BindGroupEntry { binding: 4, resource: self.uniform.as_entire_binding() },
                view(5, air),
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: wgpu::BindingResource::Sampler(&self.smooth),
                },
            ],
        });
        let attachments: Vec<_> = outputs
            .iter()
            .map(|view| {
                Some(wgpu::RenderPassColorAttachment {
                    view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })
            })
            .collect();
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some(name),
            color_attachments: &attachments,
            depth_stencil_attachment: None,
            timestamp_writes: crate::pass_times::pass(name).as_ref().map(crate::pass_times::Stamp::render),
            occlusion_query_set: None,
        });
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.draw(0..3, 0..1);
    }

    /// How far the scene drawn into [`Lens::behind`] lies from the camera; `white` stands in for what is not read.
    pub fn far(
        &self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        shadow: (&wgpu::TextureView, &wgpu::Sampler),
        white: &wgpu::TextureView,
    ) -> Option<wgpu::TextureView> {
        let t = self.targets.as_ref()?;
        self.run("scene3d mirror distance", device, encoder, &self.far, [white, &t.behind, shadow.0, white], shadow.1, &[&t.far]);
        Some(t.far.clone())
    }

    /// The linear picture `scene` as it reaches the eye.
    #[allow(clippy::too_many_arguments)]
    pub fn through(
        &self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        post: &PostSettings,
        scene: &wgpu::TextureView,
        depth: &wgpu::TextureView,
        shadow: (&wgpu::TextureView, &wgpu::Sampler),
        white: &wgpu::TextureView,
    ) -> Option<wgpu::TextureView> {
        let t = self.targets.as_ref()?;
        if post.air.is_some() {
            self.run("scene3d haze", device, encoder, &self.air, [white, depth, shadow.0, white], shadow.1, &[&t.air]);
        }
        let air = if post.air.is_some() { &t.air } else { white };
        if let Some((seen, far)) = &t.taken {
            self.run("scene3d blur source", device, encoder, &self.take, [scene, depth, shadow.0, air], shadow.1, &[seen, far]);
            self.run("scene3d blur", device, encoder, &self.blur, [seen, depth, shadow.0, far], shadow.1, &[&t.out]);
        } else {
            let lens = self.drawing.as_ref().map_or(&self.lens, |(_, drawing)| drawing);
            self.run("scene3d lens", device, encoder, lens, [scene, depth, shadow.0, air], shadow.1, &[&t.out]);
        }
        Some(t.out.clone())
    }
}
