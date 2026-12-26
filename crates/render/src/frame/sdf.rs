//! The SDF pass: rounded rects, capsules, arcs, polygons, stars and ellipses drawn as instanced quads whose
//! fragment stage evaluates the shape's signed distance. Instances ride one uniform array, so the pass needs no
//! compute and no storage buffers and runs on WebGL2. A shape's fill is the program's `shade` (2D materials).

use orbital_canvas_base::packet::{DrawCommand, SdfKind, SdfMaterial, Vec2};

use orbital_canvas_base::shaders::{check_material, material_source, plain_material_source};

/// Shapes per uniform buffer; the WGSL array holds `MAX_INSTANCES * FIELDS` vec4 slots.
pub(crate) const MAX_INSTANCES: usize = 64;
const FIELDS: usize = 12;
const HEADER_FLOATS: usize = 8;
const _: () = assert!(MAX_INSTANCES * FIELDS == 768);

/// The pipeline key of the plain (no material) pass.
pub(crate) const PLAIN_KEY: u64 = 0;

/// One shape's packed uniform slots.
#[derive(Debug, Copy, Clone, PartialEq)]
pub(crate) struct SdfInstance(pub(crate) [[f32; 4]; FIELDS]);

/// A pooled uniform buffer of shapes and its bind group, with the frame header and shapes it last held: a batch whose
/// shapes did not change since the last frame is not written again.
struct PooledBatch {
    buffer: wgpu::Buffer,
    group: wgpu::BindGroup,
    shapes: Vec<SdfInstance>,
}

/// A frame header uniform (packet size, clock, pointer, scroll) a frame's runs share, and the plain aux bind group
/// naming it.
struct FrameUniform {
    buffer: wgpu::Buffer,
    header: [f32; HEADER_FLOATS],
    plain_aux: Option<wgpu::BindGroup>,
}

/// The frame header of a packet: its size, clock in seconds, pointer and page scroll.
pub(crate) fn frame_header(packet_size: (f32, f32), time_ms: f64, pointer: Option<Vec2>, scroll: f32) -> [f32; HEADER_FLOATS] {
    let mut header = [0.0f32; HEADER_FLOATS];
    header[0] = packet_size.0.max(1.0);
    header[1] = packet_size.1.max(1.0);
    header[2] = (time_ms / 1000.0) as f32;
    if let Some(p) = pointer {
        header[3] = 1.0;
        header[4] = p.x;
        header[5] = p.y;
    }
    header[6] = scroll;
    header
}

impl SdfInstance {
    /// The instance and material of an [`DrawCommand::Sdf`]; `None` for any other command.
    pub(crate) fn from_command(command: &DrawCommand) -> Option<(Self, Option<&SdfMaterial>)> {
        let DrawCommand::Sdf {
            kind,
            rect,
            corners,
            corner_kind,
            arc,
            polygon,
            fill,
            stroke,
            shadow,
            rotation,
            opacity,
            material,
        } = command
        else {
            return None;
        };
        let shape = match kind {
            SdfKind::Rect => 0.0,
            SdfKind::Capsule => 1.0,
            SdfKind::Arc => 2.0,
            SdfKind::Polygon => 3.0,
            SdfKind::Ellipse => 4.0,
        };
        let (stroke_color, stroke_width, dash, dash_offset) = match stroke {
            Some(s) => (s.color, s.width, s.dash, s.dash_offset),
            None => ([0.0; 4], 0.0, [0.0; 2], 0.0),
        };
        let (shadow_color, sigma, offset) = match shadow {
            Some(s) => (s.color, s.sigma, s.offset),
            None => ([0.0; 4], 0.0, Vec2::default()),
        };
        let mut a = [0.0; 4];
        let mut b = [0.0; 4];
        let since = material.as_ref().map_or(0.0, |m| m.since);
        let fixed = material.as_ref().and_then(|m| m.at).map_or(0.0, |at| at + 1.0);
        if let Some(m) = material {
            for (i, v) in m.params.iter().take(8).enumerate() {
                if i < 4 {
                    a[i] = *v;
                } else {
                    b[i - 4] = *v;
                }
            }
        }
        let slots = [
            [rect.x, rect.y, rect.w, rect.h],
            *corners,
            [shape, *corner_kind as f32, *rotation, *opacity],
            [arc[0], arc[1], arc[2], polygon[0]],
            [polygon[1], stroke_width, dash[0], dash[1]],
            [dash_offset, sigma, offset.x, offset.y],
            *fill,
            stroke_color,
            shadow_color,
            a,
            b,
            [since, 0.0, 0.0, fixed],
        ];
        Some((Self(slots), material.as_ref()))
    }
}

impl SdfInstance {
    /// The two instances of an [`DrawCommand::SdfBlend`] and the first one's material: the lead carries the blend
    /// radius in slot 11, the partner (the very next instance) is marked so its own quad is not drawn.
    pub(crate) fn from_blend(command: &DrawCommand) -> Option<([Self; 2], Option<&SdfMaterial>)> {
        let DrawCommand::SdfBlend {
            first,
            second,
            radius,
        } = command
        else {
            return None;
        };
        let (mut lead, material) = Self::from_command(first)?;
        let (mut partner, _) = Self::from_command(second)?;
        lead.0[11][1] = *radius;
        partner.0[11][2] = 1.0;
        Some(([lead, partner], material))
    }

    /// Whether this instance leads a blended pair.
    fn leads_pair(&self) -> bool {
        self.0[11][1] > 0.0
    }
}

/// Split instances into uniform-buffer batches of at most [`MAX_INSTANCES`], never between a blended pair's lead
/// and its partner.
pub(crate) fn batches(instances: &[SdfInstance]) -> Vec<&[SdfInstance]> {
    let mut out = Vec::new();
    let mut start = 0;
    while start < instances.len() {
        let mut end = (start + MAX_INSTANCES).min(instances.len());
        if end < instances.len() && instances[end - 1].leads_pair() {
            end -= 1;
        }
        out.push(&instances[start..end]);
        start = end;
    }
    out
}


fn build_pipeline(
    device: &wgpu::Device,
    layout: &wgpu::PipelineLayout,
    format: wgpu::TextureFormat,
    source: &str,
    fragment: &str,
    blend: wgpu::BlendState,
) -> wgpu::RenderPipeline {
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("sdf shader"),
        source: wgpu::ShaderSource::Wgsl(source.into()),
    });
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("sdf pipeline"),
        layout: Some(layout),
        vertex: wgpu::VertexState {
            module: &module,
            entry_point: Some("vs_main"),
            buffers: &[],
            compilation_options: wgpu::PipelineCompilationOptions::default(),
        },
        fragment: Some(wgpu::FragmentState {
            module: &module,
            entry_point: Some(fragment),
            targets: &[Some(wgpu::ColorTargetState {
                format,
                blend: Some(blend),
                write_mask: wgpu::ColorWrites::ALL,
            })],
            compilation_options: wgpu::PipelineCompilationOptions::default(),
        }),
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            strip_index_format: None,
            front_face: wgpu::FrontFace::Ccw,
            cull_mode: None,
            polygon_mode: wgpu::PolygonMode::Fill,
            unclipped_depth: false,
            conservative: false,
        },
        depth_stencil: None,
        multisample: wgpu::MultisampleState::default(),
        multiview: None,
        cache: None,
    })
}

/// The pipelines of the pass: the plain one and one per material WGSL.
pub(crate) struct SdfPass {
    layout: wgpu::BindGroupLayout,
    aux_layout: wgpu::BindGroupLayout,
    pipeline_layout: wgpu::PipelineLayout,
    format: wgpu::TextureFormat,
    pipelines: orbital_canvas_base::targets::FrameMap<u64, wgpu::RenderPipeline>,
    backdrop: Option<(wgpu::RenderPipeline, wgpu::RenderPipeline)>,
    sampler: wgpu::Sampler,
    repeat_sampler: wgpu::Sampler,
    empty: wgpu::TextureView,
    /// Each pooled uniform buffer, its bind group, and the frame header and shapes it last held.
    pool: Vec<PooledBatch>,
    used: usize,
    /// The group-1 bind group of a draw with no backdrop and no target: the same every frame.
    /// The frame headers in use, each written once per frame it differs in; `frames_used` of them this frame.
    frames: Vec<FrameUniform>,
    frames_used: usize,
    /// The material pipelines made since the frame began, held to the renderer's budget.
    made_this_frame: usize,
    made: u64,
    /// Why each material that does not check was refused, so it is checked once and never waits for the budget.
    refused: std::collections::HashMap<u64, String>,
    #[cfg(test)]
    aux_made: usize,
    #[cfg(test)]
    instance_writes: usize,
}

/// A backdrop's two pipelines: the first clears the frame where the shape covers, the second adds the blurred frame.
fn backdrop_blends() -> (wgpu::BlendState, wgpu::BlendState) {
    let component = |src, dst| wgpu::BlendComponent {
        src_factor: src,
        dst_factor: dst,
        operation: wgpu::BlendOperation::Add,
    };
    let cut = component(wgpu::BlendFactor::Zero, wgpu::BlendFactor::OneMinusSrcAlpha);
    let add = component(wgpu::BlendFactor::One, wgpu::BlendFactor::One);
    (
        wgpu::BlendState {
            color: cut,
            alpha: cut,
        },
        wgpu::BlendState {
            color: add,
            alpha: add,
        },
    )
}

impl SdfPass {
    pub(crate) fn new(device: &wgpu::Device, format: wgpu::TextureFormat) -> Self {
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("sdf bind group layout"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });
        let texture_entry = |binding| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: true },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        };
        let aux_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("sdf aux bind group layout"),
            entries: &[
                texture_entry(0),
                texture_entry(1),
                texture_entry(4),
                texture_entry(5),
                texture_entry(6),
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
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
            label: Some("sdf pipeline layout"),
            bind_group_layouts: &[&layout, &aux_layout],
            push_constant_ranges: &[],
        });
        let mut pipelines = orbital_canvas_base::targets::FrameMap::default();
        pipelines.insert(
            PLAIN_KEY,
            build_pipeline(
                device,
                &pipeline_layout,
                format,
                &plain_material_source(),
                "fs_main",
                wgpu::BlendState::ALPHA_BLENDING,
            ),
        );
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("sdf aux sampler"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let repeat_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("sdf aux repeat sampler"),
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let empty = device
            .create_texture(&wgpu::TextureDescriptor {
                label: Some("sdf empty texture"),
                size: wgpu::Extent3d {
                    width: 1,
                    height: 1,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8Unorm,
                usage: wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            })
            .create_view(&wgpu::TextureViewDescriptor::default());
        Self {
            layout,
            aux_layout,
            pipeline_layout,
            format,
            pipelines,
            backdrop: None,
            sampler,
            repeat_sampler,
            empty,
            pool: Vec::new(),
            used: 0,
            frames: Vec::new(),
            frames_used: 0,
            made_this_frame: 0,
            made: 0,
            refused: std::collections::HashMap::new(),
            #[cfg(test)]
            aux_made: 0,
            #[cfg(test)]
            instance_writes: 0,
        }
    }

    /// The aux bind group of a run: the backdrop under it, its render targets (`target_a..target_d`), the sampler
    /// (repeating when `repeat`) and the frame `header` it reads.
    /// A plain run's group is made once per frame header slot.
    pub(crate) fn aux_group(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        header: [f32; HEADER_FLOATS],
        behind: Option<&wgpu::TextureView>,
        targets: [Option<&wgpu::TextureView>; 4],
        repeat: bool,
    ) -> wgpu::BindGroup {
        let slot = self.frame_slot(device, queue, header);
        let plain = behind.is_none() && targets.iter().all(Option::is_none) && !repeat;
        if plain {
            if let Some(kept) = &self.frames[slot].plain_aux {
                return kept.clone();
            }
        }
        #[cfg(test)]
        {
            self.aux_made += 1;
        }
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("sdf aux bind group"),
            layout: &self.aux_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(behind.unwrap_or(&self.empty)),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(targets[0].unwrap_or(&self.empty)),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(if repeat {
                        &self.repeat_sampler
                    } else {
                        &self.sampler
                    }),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::TextureView(targets[1].unwrap_or(&self.empty)),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: wgpu::BindingResource::TextureView(targets[2].unwrap_or(&self.empty)),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: wgpu::BindingResource::TextureView(targets[3].unwrap_or(&self.empty)),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: self.frames[slot].buffer.as_entire_binding(),
                },
            ],
        });
        if plain {
            self.frames[slot].plain_aux = Some(group.clone());
        }
        group
    }

    /// The frame header slot holding `header` this frame: one already written this frame, else the next slot, written
    /// only when it held another header.
    fn frame_slot(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, header: [f32; HEADER_FLOATS]) -> usize {
        if let Some(at) = self.frames[..self.frames_used].iter().position(|f| f.header == header) {
            return at;
        }
        let at = self.frames_used;
        self.frames_used += 1;
        if at == self.frames.len() {
            let buffer = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("sdf frame"),
                size: (HEADER_FLOATS * std::mem::size_of::<f32>()) as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            queue.write_buffer(&buffer, 0, bytemuck::cast_slice(&header));
            self.frames.push(FrameUniform { buffer, header, plain_aux: None });
        } else if self.frames[at].header != header {
            queue.write_buffer(&self.frames[at].buffer, 0, bytemuck::cast_slice(&header));
            self.frames[at].header = header;
        }
        at
    }

    /// Build the cut and add pipelines of backdrop shapes once.
    pub(crate) fn ensure_backdrop(&mut self, device: &wgpu::Device) {
        if self.backdrop.is_some() {
            return;
        }
        let (cut, add) = backdrop_blends();
        let source = plain_material_source();
        self.backdrop = Some((
            build_pipeline(
                device,
                &self.pipeline_layout,
                self.format,
                &source,
                "fs_backdrop_cut",
                cut,
            ),
            build_pipeline(
                device,
                &self.pipeline_layout,
                self.format,
                &source,
                "fs_backdrop_add",
                add,
            ),
        ));
    }

    pub(crate) fn backdrop_pipelines(
        &self,
    ) -> Option<(&wgpu::RenderPipeline, &wgpu::RenderPipeline)> {
        self.backdrop.as_ref().map(|(cut, add)| (cut, add))
    }

    /// Compile the material's pipeline once; a WGSL that does not check is an error naming the reason. False when
    /// `budget` pipelines were already made this frame: the material waits for a later frame.
    pub(crate) fn ensure(
        &mut self,
        device: &wgpu::Device,
        key: u64,
        wgsl: Option<&str>,
        budget: Option<usize>,
    ) -> Result<bool, String> {
        if self.pipelines.contains_key(&key) {
            return Ok(true);
        }
        if let Some(reason) = self.refused.get(&key) {
            return Err(reason.clone());
        }
        if budget.is_some_and(|most| self.made_this_frame >= most) {
            return Ok(false);
        }
        let wgsl = wgsl.ok_or_else(|| "sdf pipeline has no WGSL".to_string())?;
        if let Err(reason) = check_material(wgsl) {
            self.refused.insert(key, reason.clone());
            return Err(reason);
        }
        self.made_this_frame += 1;
        self.made += 1;
        let pipeline = build_pipeline(
            device,
            &self.pipeline_layout,
            self.format,
            &material_source(wgsl),
            "fs_main",
            wgpu::BlendState::ALPHA_BLENDING,
        );
        self.pipelines.insert(key, pipeline);
        Ok(true)
    }

    /// Material pipelines built since the pass was made.
    pub(crate) fn made(&self) -> u64 {
        self.made
    }

    pub(crate) fn pipeline(&self, key: u64) -> Option<&wgpu::RenderPipeline> {
        self.pipelines.get(&key)
    }

    /// Start a frame: drop the pooled buffers the last frame did not use and hand every kept one out again.
    pub(crate) fn begin_frame(&mut self) {
        self.made_this_frame = 0;
        let used = self.used.min(self.pool.len());
        for pooled in self.pool.drain(used..) {
            pooled.buffer.destroy();
        }
        self.used = 0;
        let frames = self.frames_used.min(self.frames.len());
        for unused in self.frames.drain(frames..) {
            unused.buffer.destroy();
        }
        self.frames_used = 0;
    }

    #[cfg(test)]
    pub(crate) fn aux_made(&self) -> usize {
        self.aux_made
    }

    #[cfg(test)]
    pub(crate) fn instance_writes(&self) -> usize {
        self.instance_writes
    }

    #[cfg(test)]
    pub(crate) fn pool_len(&self) -> usize {
        self.pool.len()
    }

    /// A pooled uniform buffer's bind group holding up to [`MAX_INSTANCES`] shapes; a batch holding the shapes it held
    /// last frame is not written again, and the draw reads no further than the shapes held.
    pub(crate) fn bind_group(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        instances: &[SdfInstance],
    ) -> wgpu::BindGroup {
        let held = &instances[..instances.len().min(MAX_INSTANCES)];
        if self.used == self.pool.len() {
            let buffer = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("sdf instances"),
                size: (MAX_INSTANCES * FIELDS * 4 * std::mem::size_of::<f32>()) as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("sdf bind group"),
                layout: &self.layout,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: buffer.as_entire_binding(),
                }],
            });
            self.pool.push(PooledBatch { buffer, group, shapes: Vec::new() });
        }
        let pooled = &mut self.pool[self.used];
        if pooled.shapes.as_slice() != held {
            let floats: Vec<f32> = held.iter().flat_map(|instance| instance.0.iter().flatten().copied()).collect();
            queue.write_buffer(&pooled.buffer, 0, bytemuck::cast_slice(&floats));
            pooled.shapes.clear();
            pooled.shapes.extend_from_slice(held);
            #[cfg(test)]
            {
                self.instance_writes += 1;
            }
        }
        let group = self.pool[self.used].group.clone();
        self.used += 1;
        group
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use orbital_canvas_base::packet::SdfKind;

    #[test]
    fn the_plain_module_checks_and_a_missing_shade_does_not() {
        assert_eq!(
            orbital_core_base::gpu_wgsl::check_wgsl_portable(&plain_material_source()),
            Ok(())
        );
        let err = check_material("fn other() -> f32 { return 1.0; }").unwrap_err();
        assert!(err.contains("shade"), "{err}");
    }

    #[test]
    fn a_material_reading_time_and_pointer_checks() {
        let wgsl = "fn shade(px: Pixel) -> vec4<f32> { return vec4<f32>(px.uv, sin(px.time) + px.pointer.x * 0.0, 1.0); }";
        assert_eq!(check_material(wgsl), Ok(()));
    }

    fn shape(kind: SdfKind, x: f32) -> DrawCommand {
        DrawCommand::Sdf {
            kind,
            rect: orbital_canvas_base::packet::Rect {
                x,
                y: 0.0,
                w: 10.0,
                h: 10.0,
            },
            corners: [0.0; 4],
            corner_kind: 0,
            arc: [0.0; 3],
            polygon: [0.0; 2],
            fill: [1.0, 0.0, 0.0, 1.0],
            stroke: None,
            shadow: None,
            rotation: 0.0,
            opacity: 1.0,
            material: None,
        }
    }

    fn blend(radius: f32) -> DrawCommand {
        DrawCommand::SdfBlend {
            first: Box::new(shape(SdfKind::Ellipse, 0.0)),
            second: Box::new(shape(SdfKind::Ellipse, 20.0)),
            radius,
        }
    }

    #[test]
    fn a_blend_packs_a_lead_with_the_radius_and_a_marked_partner() {
        let command = blend(6.0);
        let ([lead, partner], material) = SdfInstance::from_blend(&command).expect("a blend");
        assert!(material.is_none());
        assert_eq!(lead.0[11][1], 6.0, "the lead carries the radius");
        assert_eq!(lead.0[11][2], 0.0);
        assert_eq!(partner.0[11][2], 1.0, "the partner is marked");
        assert_eq!(partner.0[11][1], 0.0);
        assert_eq!(lead.0[0][0], 0.0);
        assert_eq!(partner.0[0][0], 20.0, "the partner keeps its own rect");
        let plain_shape = shape(SdfKind::Rect, 0.0);
        assert!(
            SdfInstance::from_blend(&plain_shape).is_none(),
            "control: a plain shape is no blend"
        );
    }

    #[test]
    fn batches_never_split_a_blended_pair() {
        let ([lead, partner], _) = SdfInstance::from_blend(&blend(4.0)).unwrap();
        let (plain, _) = SdfInstance::from_command(&shape(SdfKind::Rect, 0.0)).unwrap();
        let mut all = vec![plain; MAX_INSTANCES - 1];
        all.push(lead);
        all.push(partner);
        let split = batches(&all);
        assert_eq!(
            split.iter().map(|b| b.len()).collect::<Vec<_>>(),
            vec![MAX_INSTANCES - 1, 2]
        );
        assert!(
            split[1][0].leads_pair(),
            "the pair starts the next batch whole"
        );
        let plains = vec![plain; MAX_INSTANCES + 1];
        assert_eq!(
            batches(&plains).iter().map(|b| b.len()).collect::<Vec<_>>(),
            vec![MAX_INSTANCES, 1],
            "control: plain shapes fill a batch"
        );
    }

    #[test]
    fn keys_are_stable_per_wgsl_and_plain_is_apart() {
        use orbital_canvas_base::shaders::Wgsl;
        assert_eq!(Wgsl::new("a").key(), Wgsl::new("a").key());
        assert_ne!(Wgsl::new("a").key(), Wgsl::new("b").key());
        assert_ne!(Wgsl::new("a").key(), PLAIN_KEY, "control: a material's key is not the plain pass's");
    }
}
