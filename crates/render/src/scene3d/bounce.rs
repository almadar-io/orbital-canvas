//! `lights.bounce`: the light surfaces throw at each other. A scene declares a box of measuring points; each looks round
//! itself in six small pictures and keeps what arrives on a surface facing each of six ways, which the lit pass reads.
//! All look round at a place's first picture and whenever something comes or goes; after that, one a picture.

use super::post::HDR_FORMAT;
use glam::{Mat4, Vec3};
use orbital_canvas_base::scene3d::model::Bounce;
use std::collections::HashMap;

pub const FORMAT: wgpu::TextureFormat = HDR_FORMAT;
/// The side of one of the six pictures a point takes.
pub const SIDE: u32 = 16;

struct Kept {
    grid: Bounce,
    /// What the scene held when all points last looked.
    held: (usize, usize),
    next: u32,
    last_used: u64,
    seen: wgpu::TextureView,
    depth: wgpu::TextureView,
    light: wgpu::TextureView,
}

/// The points that look round for this picture, and what they draw into.
pub struct Due {
    pub first: u32,
    pub count: u32,
    pub seen: wgpu::TextureView,
    pub depth: wgpu::TextureView,
    pub light: wgpu::TextureView,
}

pub struct Bounced {
    layout: wgpu::BindGroupLayout,
    pipeline: wgpu::RenderPipeline,
    ways: wgpu::Buffer,
    kept: HashMap<String, Kept>,
}

/// Where point `i` of the grid stands.
pub fn point_at(grid: &Bounce, i: u32) -> Vec3 {
    let [across, up, _] = grid.points;
    let cell = [i % across, i / across % up, i / across / up];
    Vec3::from(std::array::from_fn(|a| {
        let share = cell[a] as f32 / (grid.points[a] - 1).max(1) as f32;
        grid.low[a] + (grid.high[a] - grid.low[a]) * share
    }))
}

impl Drop for Kept {
    fn drop(&mut self) {
        for view in [&self.seen, &self.depth, &self.light] {
            crate::render_target::retire_view(view);
        }
    }
}

impl Drop for Bounced {
    fn drop(&mut self) {
        crate::render_target::retire_buffer(&self.ways);
    }
}

impl Bounced {
    /// `views` are the six views of a point at the origin.
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue, views: [Mat4; 6]) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("scene3d bounce"),
            source: wgpu::ShaderSource::Wgsl(include_str!("bounce.wgsl").into()),
        });
        let entry = |binding, ty| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty,
            count: None,
        };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("scene3d bounce"),
            entries: &[
                entry(
                    0,
                    wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                ),
                entry(
                    1,
                    wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                ),
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("scene3d bounce"),
            bind_group_layouts: &[&layout],
            push_constant_ranges: &[],
        });
        let ways: [[[f32; 4]; 4]; 6] = views.map(|v| v.inverse().to_cols_array_2d());
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("scene3d bounce"),
            size: std::mem::size_of_val(&ways) as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(&buffer, 0, bytemuck::cast_slice(&ways));
        Self {
            pipeline: device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("scene3d bounce"),
                layout: Some(&pipeline_layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some("vs_whole"),
                    buffers: &[],
                    compilation_options: Default::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some("fs_gather"),
                    targets: &[Some(FORMAT.into())],
                    compilation_options: Default::default(),
                }),
                primitive: Default::default(),
                depth_stencil: None,
                multisample: Default::default(),
                multiview: None,
                cache: None,
            }),
            ways: buffer,
            layout,
            kept: HashMap::new(),
        }
    }

    /// Which points of `grid` look round for the next picture of `place`; `held` counts the scene's meshes and the
    /// pictures on them that have loaded.
    pub fn due(&mut self, device: &wgpu::Device, place: &str, clock: u64, grid: Bounce, held: (usize, usize)) -> Due {
        let total: u32 = grid.points.iter().product();
        let fresh = || {
            let texture = |width, height, format| {
                device
                    .create_texture(&wgpu::TextureDescriptor {
                        label: Some("scene3d bounce"),
                        size: wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
                        mip_level_count: 1,
                        sample_count: 1,
                        dimension: wgpu::TextureDimension::D2,
                        format,
                        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
                        view_formats: &[],
                    })
                    .create_view(&Default::default())
            };
            Kept {
                grid,
                held,
                next: total,
                last_used: clock,
                seen: texture(6 * SIDE, total * SIDE, FORMAT),
                depth: texture(6 * SIDE, total * SIDE, wgpu::TextureFormat::Depth32Float),
                light: texture(6, total, FORMAT),
            }
        };
        let kept = match self.kept.get_mut(place) {
            Some(kept) if kept.grid == grid => {
                if kept.held != held {
                    kept.held = held;
                    kept.next = total;
                }
                kept
            }
            _ => self.kept.entry(place.to_owned()).insert_entry(fresh()).into_mut(),
        };
        kept.last_used = clock;
        let (first, count) = if kept.next >= total { (0, total) } else { (kept.next, 1) };
        kept.next = (first + count) % total;
        Due {
            first,
            count,
            seen: kept.seen.clone(),
            depth: kept.depth.clone(),
            light: kept.light.clone(),
        }
    }

    /// Lets go of what no place has shown since `oldest`.
    pub fn prune(&mut self, oldest: u64) {
        self.kept.retain(|_, kept| kept.last_used >= oldest);
    }

    /// Gathers what the points that were due have seen.
    pub fn gather(&self, device: &wgpu::Device, encoder: &mut wgpu::CommandEncoder, due: &Due) {
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("scene3d bounce"),
            layout: &self.layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: self.ways.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&due.seen) },
            ],
        });
        let name = "scene3d bounce gather";
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some(name),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &due.light,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Load,
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: crate::pass_times::pass(name).as_ref().map(crate::pass_times::Stamp::render),
            occlusion_query_set: None,
        });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.set_scissor_rect(0, due.first, 6, due.count);
        pass.draw(0..3, 0..1);
    }
}
