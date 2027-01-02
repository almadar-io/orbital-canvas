//! `post.steady`: a picture blended with the ones before it, on the linear picture before the lens. It calms edges and
//! strands finer than a pixel, which otherwise flicker as they or the camera move.

use super::post::{hdr_texture, HDR_FORMAT};
use glam::{Mat4, Vec3};
use std::collections::HashMap;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Uniform {
    from_clip: [[f32; 4]; 4],
    now: [[f32; 4]; 4],
    before: [[f32; 4]; 4],
    share: [f32; 4],
}

/// What one place on the page showed.
struct Kept {
    size: (u32, u32),
    /// Which part of a pixel its last picture was off by.
    count: u32,
    last_used: u64,
    /// The last blended picture and the one the next is blended into.
    pictures: [wgpu::TextureView; 2],
    /// The view the last was seen through; `None` before the first.
    before: Option<Mat4>,
}

pub struct Steady {
    layout: wgpu::BindGroupLayout,
    pipeline: wgpu::RenderPipeline,
    uniform: wgpu::Buffer,
    smooth: wgpu::Sampler,
    kept: HashMap<String, Kept>,
}

/// The `i`th number of Halton's sequence, from 0 to 1.
fn halton(mut i: u32, base: u32) -> f32 {
    let (mut share, mut sum) = (1.0, 0.0);
    while i > 0 {
        share /= base as f32;
        sum += share * (i % base) as f32;
        i /= base;
    }
    sum
}

impl Drop for Kept {
    fn drop(&mut self) {
        self.pictures.iter().for_each(crate::render_target::retire_view);
    }
}

impl Drop for Steady {
    fn drop(&mut self) {
        crate::render_target::retire_buffer(&self.uniform);
    }
}

impl Steady {
    pub fn new(device: &wgpu::Device) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("scene3d steady"),
            source: wgpu::ShaderSource::Wgsl(include_str!("steady.wgsl").into()),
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
            label: Some("scene3d steady"),
            entries: &[
                entry(0, color),
                entry(1, texture(wgpu::TextureSampleType::Depth)),
                entry(2, color),
                entry(3, wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering)),
                entry(
                    4,
                    wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                ),
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("scene3d steady"),
            bind_group_layouts: &[&layout],
            push_constant_ranges: &[],
        });
        Self {
            pipeline: device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("scene3d steady"),
                layout: Some(&pipeline_layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some("vs_whole"),
                    buffers: &[],
                    compilation_options: Default::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some("fs_steady"),
                    targets: &[Some(HDR_FORMAT.into())],
                    compilation_options: Default::default(),
                }),
                primitive: Default::default(),
                depth_stencil: None,
                multisample: Default::default(),
                multiview: None,
                cache: None,
            }),
            uniform: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("scene3d steady"),
                size: std::mem::size_of::<Uniform>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            smooth: device.create_sampler(&wgpu::SamplerDescriptor {
                label: Some("scene3d steady"),
                mag_filter: wgpu::FilterMode::Linear,
                min_filter: wgpu::FilterMode::Linear,
                ..Default::default()
            }),
            layout,
            kept: HashMap::new(),
        }
    }

    /// `view_proj` moved by this picture's part of a pixel.
    pub fn off(&mut self, device: &wgpu::Device, place: &str, clock: u64, size: (u32, u32), view_proj: Mat4) -> Mat4 {
        let kept = match self.kept.get_mut(place) {
            Some(kept) if kept.size == size => kept,
            _ => self.kept.entry(place.to_owned()).insert_entry(Kept {
                size,
                count: 0,
                last_used: clock,
                pictures: std::array::from_fn(|_| hdr_texture(device, size, "scene3d steady")),
                before: None,
            }).into_mut(),
        };
        kept.last_used = clock;
        kept.count = kept.count % 8 + 1;
        let (width, height) = size;
        let part = |base, pixels: u32| (halton(kept.count, base) - 0.5) * 2.0 / pixels.max(1) as f32;
        Mat4::from_translation(Vec3::new(part(2, width), part(3, height), 0.0)) * view_proj
    }

    /// Lets go of what no place has shown since `oldest`.
    pub fn prune(&mut self, oldest: u64) {
        self.kept.retain(|_, kept| kept.last_used >= oldest);
    }

    /// `scene`, drawn through what [`Self::off`] gave for `place`, blended with `share` of the pictures before it.
    #[allow(clippy::too_many_arguments)]
    pub fn blend(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        place: &str,
        share: f32,
        (view_proj, off): (Mat4, Mat4),
        scene: &wgpu::TextureView,
        depth: &wgpu::TextureView,
    ) -> Option<wgpu::TextureView> {
        let kept = self.kept.get_mut(place)?;
        queue.write_buffer(
            &self.uniform,
            0,
            bytemuck::bytes_of(&Uniform {
                from_clip: off.inverse().to_cols_array_2d(),
                now: view_proj.to_cols_array_2d(),
                before: kept.before.unwrap_or(view_proj).to_cols_array_2d(),
                share: [if kept.before.is_some() { share } else { 0.0 }, 0.0, 0.0, 0.0],
            }),
        );
        let view = |binding, view| wgpu::BindGroupEntry {
            binding,
            resource: wgpu::BindingResource::TextureView(view),
        };
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("scene3d steady"),
            layout: &self.layout,
            entries: &[
                view(0, scene),
                view(1, depth),
                view(2, &kept.pictures[0]),
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::Sampler(&self.smooth),
                },
                wgpu::BindGroupEntry { binding: 4, resource: self.uniform.as_entire_binding() },
            ],
        });
        let name = "scene3d steady";
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some(name),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &kept.pictures[1],
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: crate::pass_times::pass(name).as_ref().map(crate::pass_times::Stamp::render),
            occlusion_query_set: None,
        });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.draw(0..3, 0..1);
        drop(pass);
        kept.pictures.swap(0, 1);
        kept.before = Some(view_proj);
        Some(kept.pictures[0].clone())
    }
}
