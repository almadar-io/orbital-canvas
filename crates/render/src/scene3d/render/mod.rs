//! Draws a [`Scene3D`] on the GPU: vertex transforms, lighting and shadows run in shaders, meshes upload once and are
//! cached by content, and the frame renders multisampled into any target texture of the renderer's device.

use super::environment::{Environment, Source};
use super::bounce::{self, Bounced};
use super::lens::{self, Lens, Sight};
use super::steady::Steady;
use super::occlusion::Occlusion;
use super::mipmap::{mip_level_count, MipmapError, MipmapGenerator};
use super::post::{self, PostStack};
use super::transmission::{self, Transmission};
use glam::{Mat4, Vec3, Vec4};
use orbital_canvas_base::scene3d::model::{
    BoneSource, CopyRows, EnvironmentKind, Flat, MaterialKind, MeshData, MeshInstance, Scene3D, ShaderBlend, Side, Sky,
};
use orbital_canvas_base::scene3d::view_projection;
use orbital_canvas_base::scene3d::SharedMesh;
use crate::render_target::{destroy_retired, retire_buffer, retire_texture, retire_view};
use orbital_canvas_base::shaders::{lit_source, surface_source};
use std::collections::HashMap;
use std::hash::Hash;
use std::sync::Arc;

const OBJECT_STRIDE: u64 = 512;
const MAX_POINTS: usize = 8;

/// Pictures shown without a thing being drawn before it is let go: 10 s of a canvas animating at 60 Hz, so a short
/// visit to a screen without the scene uploads nothing again.
pub(crate) const KEEP_PICTURES: u64 = 600;

/// The color, relief and surface pictures of a material and of the layer over it.
type SurfacePictures = [Option<(String, PictureKind)>; 6];
/// Three rows of a bone matrix; the shader's `bones` holds [`MAX_BONES`] of them, within WebGL2's 16 KiB uniform.
type Bone = [[f32; 4]; 3];
const MAX_BONES: usize = 256;
const BONES_WINDOW: u64 = (MAX_BONES * std::mem::size_of::<Bone>()) as u64;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct FrameUniform {
    view_proj: [[f32; 4]; 4],
    light_view_proj: [[f32; 4]; 4],
    camera_pos: [f32; 4],
    ambient: [f32; 4],
    hemi_sky: [f32; 4],
    hemi_ground: [f32; 4],
    dir_to_light: [f32; 4],
    dir_color: [f32; 4],
    shadow: [f32; 4],
    point_pos: [[f32; 4]; MAX_POINTS],
    point_color: [[f32; 4]; MAX_POINTS],
    options: [f32; 4],
    camera_right: [f32; 4],
    camera_up: [f32; 4],
    clock: [f32; 4],
    fog_color: [f32; 4],
    fog_range: [f32; 4],
    point_shadow: [[f32; 4]; MAX_POINTS],
    point_size: [[f32; 4]; MAX_POINTS / 4],
    bounce_low: [f32; 4],
    bounce_high: [f32; 4],
    bounce_points: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct ObjectUniform {
    model: [[f32; 4]; 4],
    normal_model: [[f32; 4]; 4],
    color: [f32; 4],
    emissive: [f32; 4],
    params: [f32; 4],
    physical: [f32; 4],
    quad: [f32; 4],
    uv_rect: [f32; 4],
    custom_a: [f32; 4],
    custom_b: [f32; 4],
    lay: [f32; 4],
    over: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct GridUniform {
    center: [f32; 4],
    size: [f32; 4],
    lines: [f32; 4],
    cell_color: [f32; 4],
    section_color: [f32; 4],
    camera_on_plane: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Vertex {
    position: [f32; 3],
    normal: [f32; 3],
    uv: [f32; 2],
}

/// What bends a vertex: four bones and their weights.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Bend {
    joints: [u16; 4],
    weights: [f32; 4],
}

const FLAG_FLAT: u32 = 1;
const FLAG_RECEIVE_SHADOW: u32 = 2;
const FLAG_MAP: u32 = 4;
const FLAG_CUTOUT: u32 = 8;
const FLAG_BILLBOARD: u32 = 16;
const FLAG_QUAD: u32 = 32;
const FLAG_ADDITIVE: u32 = 64;
const FLAG_NORMAL_MAP: u32 = 128;
const FLAG_SURFACE_MAP: u32 = 256;
const FLAG_VARY: u32 = 512;
const FLAG_OVER_MAP: u32 = 1024;
const FLAG_OVER_NORMAL: u32 = 2048;
const FLAG_OVER_SURFACE: u32 = 4096;
const FLAG_OVER_LIES: u32 = 8192;
const FLAG_NO_FOG: u32 = 16384;
const FLAG_MIRRORS: u32 = 32768;
const FLAG_WHOLE: u32 = 65536;

/// The picture and the bits of its turn; `None` for the room.
type SurroundingsKey = Option<(String, u32)>;

struct GpuMesh {
    vertices: wgpu::Buffer,
    /// A skinned mesh's [`Bend`]s.
    bends: Option<wgpu::Buffer>,
    indices: wgpu::Buffer,
    count: u32,
    last_used: u64,
}

/// What moves a mesh's vertices before its transform.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum Motion {
    Still,
    Bones,
    Copies,
    Points,
}

impl Motion {
    fn entry(self) -> &'static str {
        match self {
            Self::Still => "vs_main",
            Self::Bones => "vs_skinned",
            Self::Copies => "vs_copies",
            Self::Points => "vs_points",
        }
    }

    /// The second vertex buffer the motion reads.
    fn buffer(self) -> Option<wgpu::VertexBufferLayout<'static>> {
        const COPY: [wgpu::VertexAttribute; 4] =
            wgpu::vertex_attr_array![5 => Float32x4, 6 => Float32x4, 7 => Float32x4, 8 => Float32x4];
        const POINT: [wgpu::VertexAttribute; 2] =
            wgpu::vertex_attr_array![5 => Float32x4, 6 => Float32x4];
        match self {
            Self::Still => None,
            Self::Bones => Some(bend_layout()),
            Self::Copies => Some(wgpu::VertexBufferLayout {
                array_stride: COPY_BYTES,
                step_mode: wgpu::VertexStepMode::Instance,
                attributes: &COPY,
            }),
            Self::Points => Some(wgpu::VertexBufferLayout {
                array_stride: POINT_BYTES,
                step_mode: wgpu::VertexStepMode::Vertex,
                attributes: &POINT,
            }),
        }
    }
}

const COPY_BYTES: u64 = 64;
const POINT_BYTES: u64 = 32;

/// The program buffer a mesh's copies or vertices are read from.
struct Moved {
    motion: Motion,
    buffer: wgpu::Buffer,
    offset: u64,
    copies: u32,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct PipelineKey {
    format: wgpu::TextureFormat,
    samples: u32,
    side: Side,
    transparent: bool,
    additive: bool,
    motion: Motion,
    /// A shader material's module, by the hash of its WGSL; the lit module without one.
    surface: Option<u64>,
    /// Leaves out the samples its picture does not cover.
    cutout: bool,
}

/// three's `WebGLRenderList` lists, in drawing order.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum List {
    Opaque,
    Transmissive,
    Transparent,
}

/// How a picture is stored and read: a color sampled smoothly or by its nearest texel, or numbers kept as they are.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum PictureKind {
    Color,
    Nearest,
    Data,
}

impl PictureKind {
    fn sampled(nearest: bool) -> Self {
        if nearest {
            Self::Nearest
        } else {
            Self::Color
        }
    }

    fn format(self) -> wgpu::TextureFormat {
        match self {
            Self::Color | Self::Nearest => wgpu::TextureFormat::Rgba8UnormSrgb,
            Self::Data => wgpu::TextureFormat::Rgba8Unorm,
        }
    }
}

/// One mesh's draw: its object slot, cached mesh, view depth and the state its pipeline and map are chosen by.
struct Draw {
    slot: usize,
    mesh: u64,
    depth: f32,
    /// How far its farthest point lies, by the depth before it is divided: right for points behind the camera too.
    reach: f32,
    list: List,
    mirrors: bool,
    transparent: bool,
    additive: bool,
    side: Side,
    map: Option<(String, bool)>,
    /// The pictures beside its colour, each with how it is stored: surface detail, roughness, and the second layer's
    /// colour, detail and roughness.
    detail: [Option<(String, PictureKind)>; 5],
    cast_shadow: bool,
    /// The views of lamps with shadows it stands in, one bit each.
    lamps: u64,
    /// Where its bones start in the bone buffer, for a mesh its pose bends.
    bones: Option<u32>,
    moved: Option<Moved>,
    /// Whether any of it can fall inside the frame.
    seen: bool,
    /// Draws its glow tile: a quad sampling the glow atlas.
    glow: bool,
    surface: Option<u64>,
    cutout: bool,
    /// The pictures of a cutout, which its shadow reads too.
    cut: Option<wgpu::BindGroup>,
}

impl Draw {
    fn motion(&self) -> Motion {
        match (&self.moved, self.bones) {
            (Some(moved), _) => moved.motion,
            (None, Some(_)) => Motion::Bones,
            (None, None) => Motion::Still,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct GridKey {
    format: wgpu::TextureFormat,
    samples: u32,
}

struct Targets {
    width: u32,
    height: u32,
    format: wgpu::TextureFormat,
    samples: u32,
    color: Option<wgpu::TextureView>,
    depth: wgpu::TextureView,
}

#[derive(Debug, thiserror::Error)]
pub enum Render3DError {
    #[error("the scene is invalid: {0}")]
    Invalid(String),
    #[error(transparent)]
    Mipmap(#[from] MipmapError),
}

pub struct Renderer3D {
    device: Arc<wgpu::Device>,
    queue: Arc<wgpu::Queue>,
    shader: wgpu::ShaderModule,
    frame_layout: wgpu::BindGroupLayout,
    shadow_frame_layout: wgpu::BindGroupLayout,
    object_layout: wgpu::BindGroupLayout,
    map_layout: wgpu::BindGroupLayout,
    lit_layout: wgpu::PipelineLayout,
    lit_skinned_layout: wgpu::PipelineLayout,
    shadow_pipeline: wgpu::RenderPipeline,
    /// The shadows of cutouts, by how they move.
    shadow_cut_pipelines: [wgpu::RenderPipeline; 4],
    shadow_skinned_pipeline: wgpu::RenderPipeline,
    shadow_copies_pipeline: wgpu::RenderPipeline,
    shadow_points_pipeline: wgpu::RenderPipeline,
    bones_layout: wgpu::BindGroupLayout,
    bones_buffer: wgpu::Buffer,
    /// Bends for a mesh without a skin that a program's bones carry whole: every vertex on the first matrix.
    rigid_bends: Option<wgpu::Buffer>,
    pipelines: HashMap<PipelineKey, wgpu::RenderPipeline>,
    /// One module per shader material's WGSL, keyed by its hash.
    surfaces: HashMap<u64, wgpu::ShaderModule>,
    grid_shader: wgpu::ShaderModule,
    grid_layout: wgpu::BindGroupLayout,
    grid_pipeline_layout: wgpu::PipelineLayout,
    grid_pipelines: HashMap<GridKey, wgpu::RenderPipeline>,
    grid_buffer: wgpu::Buffer,
    sky_shader: wgpu::ShaderModule,
    sky_layout: wgpu::BindGroupLayout,
    sky_pipelines: HashMap<GridKey, wgpu::RenderPipeline>,
    sky_buffer: wgpu::Buffer,
    frame_buffer: wgpu::Buffer,
    object_buffer: wgpu::Buffer,
    object_capacity: u64,
    /// The frame uniform of the passes that draw into the transmission target (no tone mapping, no encode).
    linear_frame_buffer: wgpu::Buffer,
    color_sampler: wgpu::Sampler,
    nearest_sampler: wgpu::Sampler,
    shadow_sampler: wgpu::Sampler,
    shadow_map: Option<wgpu::TextureView>,
    /// What the lamps with shadows see, and one frame uniform for each of their views.
    lamp_map: Option<wgpu::TextureView>,
    lamp_frames: Vec<wgpu::Buffer>,
    placeholder_shadow: wgpu::TextureView,
    white_map: wgpu::BindGroup,
    white: wgpu::Texture,
    mips: MipmapGenerator,
    /// Keyed by the image and whether it samples nearest.
    maps: HashMap<(String, PictureKind), (wgpu::BindGroup, wgpu::Texture, u64)>,
    /// The pictures of a surface bound together, by what they show: the meshes of one material share them.
    surface_groups: HashMap<SurfacePictures, (wgpu::BindGroup, u64)>,
    /// The places of copies given with a scene, by the hash of their numbers, and when they were last drawn.
    given: HashMap<u64, (wgpu::Buffer, u64)>,
    made_picture_groups: usize,
    /// What surrounds a scene, by its picture and turn; the room has none.
    surroundings: HashMap<SurroundingsKey, (Environment, u64)>,
    no_environment: Environment,
    /// Made when a scene first asks for it.
    occlusion: Option<Occlusion>,
    lens: Option<Lens>,
    steady: Option<Steady>,
    bounced: Option<Bounced>,
    /// The place on the page the next picture is for.
    place: String,
    /// One white texel: every place is open to the light from all around.
    all_open: wgpu::TextureView,
    /// The frame uniform of the depth the camera sees.
    eye_frame_buffer: wgpu::Buffer,
    transmission: Transmission,
    post: Option<PostStack>,
    meshes: HashMap<u64, GpuMesh>,
    targets: Option<Targets>,
    /// Pictures shown by the renderer that holds this one, with or without a scene.
    clock: u64,
    /// The picture that last drew a scene.
    scene_drawn: u64,
    glow: super::glow::GlowPass,
    /// How many meshes the last frame's shadow and lit passes drew.
    #[cfg(test)]
    drawn: (usize, usize),
    /// The meshes of the last picture in the order they were drawn, by their place in the scene.
    #[cfg(test)]
    painted: Vec<usize>,
    // last: the fields above retire their textures as they drop
    _sweep: crate::render_target::Sweep,
}

fn uniform_entry(
    binding: u32,
    visibility: wgpu::ShaderStages,
    dynamic: bool,
    size: u64,
) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: dynamic,
            min_binding_size: wgpu::BufferSize::new(size),
        },
        count: None,
    }
}

fn vertex_layout() -> wgpu::VertexBufferLayout<'static> {
    const ATTRIBUTES: [wgpu::VertexAttribute; 3] =
        wgpu::vertex_attr_array![0 => Float32x3, 1 => Float32x3, 2 => Float32x2];
    wgpu::VertexBufferLayout {
        array_stride: std::mem::size_of::<Vertex>() as u64,
        step_mode: wgpu::VertexStepMode::Vertex,
        attributes: &ATTRIBUTES,
    }
}

fn bend_layout() -> wgpu::VertexBufferLayout<'static> {
    const ATTRIBUTES: [wgpu::VertexAttribute; 2] =
        wgpu::vertex_attr_array![3 => Uint16x4, 4 => Float32x4];
    wgpu::VertexBufferLayout {
        array_stride: std::mem::size_of::<Bend>() as u64,
        step_mode: wgpu::VertexStepMode::Vertex,
        attributes: &ATTRIBUTES,
    }
}

fn bones_buffer(device: &wgpu::Device, size: u64) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("scene3d bones"),
        size,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

/// The unit square a glow tile draws on: (0,0)..(1,1) in XY, its V running down so the tile's top row is its top.
fn unit_quad() -> MeshData {
    MeshData {
        positions: vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
        ],
        normals: vec![[0.0, 0.0, 1.0]; 4],
        uvs: vec![[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]],
        indices: vec![0, 1, 2, 0, 2, 3],
    }
}

fn color3(rgb: [f32; 3], scale: f32, w: f32) -> [f32; 4] {
    [rgb[0] * scale, rgb[1] * scale, rgb[2] * scale, w]
}

fn light_view_projection(position: Vec3, target: Vec3, extent: f32, near: f32, far: f32) -> Mat4 {
    let forward = (target - position).normalize_or_zero();
    let up = if forward.cross(Vec3::Y).length_squared() < 1e-6 {
        Vec3::Z
    } else {
        Vec3::Y
    };
    Mat4::orthographic_rh(-extent, extent, -extent, extent, near, far)
        * Mat4::look_at_rh(position, target, up)
}

/// The six views of a point light, as lamp_visible in lit.wgsl finds them: along +x, +y and +z, then against each.
fn lamp_views(position: Vec3, near: f32, far: f32) -> [Mat4; 6] {
    let ways = [(Vec3::X, Vec3::Y), (Vec3::Y, Vec3::Z), (Vec3::Z, Vec3::Y)];
    let lens = Mat4::perspective_rh(std::f32::consts::FRAC_PI_2, 1.0, near, far);
    std::array::from_fn(|i| {
        let (forward, up) = ways[i % 3];
        let forward = if i < 3 { forward } else { -forward };
        lens * Mat4::look_to_rh(position, forward, up)
    })
}

impl Renderer3D {
    pub fn new(device: Arc<wgpu::Device>, queue: Arc<wgpu::Queue>) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("scene3d shader"),
            source: wgpu::ShaderSource::Wgsl(lit_source().into()),
        });
        let frame_size = std::mem::size_of::<FrameUniform>() as u64;
        let object_size = std::mem::size_of::<ObjectUniform>() as u64;
        let vertex_fragment = wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT;
        let [environment_texture, environment_sampler] = Environment::layout_entries(3);
        let [transmission_texture, transmission_sampler] = Transmission::layout_entries(5);
        let frame_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("scene3d frame"),
            entries: &[
                uniform_entry(0, vertex_fragment, false, frame_size),
                depth_entry(1),
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Comparison),
                    count: None,
                },
                environment_texture,
                environment_sampler,
                transmission_texture,
                transmission_sampler,
                detail_entry(7),
                detail_entry(8),
                depth_entry(9),
                detail_entry(10),
            ],
        });
        let shadow_frame_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("scene3d shadow frame"),
                entries: &[uniform_entry(0, vertex_fragment, false, frame_size)],
            });
        let object_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("scene3d object"),
            entries: &[uniform_entry(0, vertex_fragment, true, object_size)],
        });
        let map_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("scene3d map"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                detail_entry(2),
                detail_entry(3),
                detail_entry(4),
                detail_entry(5),
                detail_entry(6),
            ],
        });
        let lit_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("scene3d lit"),
            bind_group_layouts: &[&frame_layout, &object_layout, &map_layout],
            push_constant_ranges: &[],
        });
        let bones_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("scene3d bones"),
            entries: &[uniform_entry(
                0,
                wgpu::ShaderStages::VERTEX,
                true,
                BONES_WINDOW,
            )],
        });
        let lit_skinned_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("scene3d lit skinned"),
            bind_group_layouts: &[&frame_layout, &object_layout, &map_layout, &bones_layout],
            push_constant_ranges: &[],
        });
        // group 2 only keeps the bones in the slot the lit pass reads them from
        let shadow_skinned_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("scene3d shadow skinned"),
                bind_group_layouts: &[
                    &shadow_frame_layout,
                    &object_layout,
                    &map_layout,
                    &bones_layout,
                ],
                push_constant_ranges: &[],
            });
        let shadow_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("scene3d shadow"),
            bind_group_layouts: &[&shadow_frame_layout, &object_layout],
            push_constant_ranges: &[],
        });
        let shadow_pipeline_of =
            |layout: &wgpu::PipelineLayout,
             entry: &str,
             buffers: &[wgpu::VertexBufferLayout<'_>],
             fragment: Option<&str>| {
                device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                    label: Some("scene3d shadow"),
                    layout: Some(layout),
                    vertex: wgpu::VertexState {
                        module: &shader,
                        entry_point: Some(entry),
                        buffers,
                        compilation_options: Default::default(),
                    },
                    fragment: fragment.map(|entry| wgpu::FragmentState {
                        module: &shader,
                        entry_point: Some(entry),
                        targets: &[],
                        compilation_options: Default::default(),
                    }),
                    primitive: wgpu::PrimitiveState {
                        cull_mode: None,
                        ..Default::default()
                    },
                    depth_stencil: Some(wgpu::DepthStencilState {
                        format: wgpu::TextureFormat::Depth32Float,
                        depth_write_enabled: true,
                        depth_compare: wgpu::CompareFunction::LessEqual,
                        stencil: Default::default(),
                        bias: Default::default(),
                    }),
                    multisample: Default::default(),
                    multiview: None,
                    cache: None,
                })
            };
        let shadow_pipeline = shadow_pipeline_of(&shadow_layout, "vs_shadow", &[vertex_layout()], None);
        let shadow_skinned_pipeline = shadow_pipeline_of(
            &shadow_skinned_layout,
            "vs_shadow_skinned",
            &[vertex_layout(), bend_layout()],
            None,
        );
        let shadow_moved = |entry: &str, motion: Motion| {
            let buffers: Vec<_> = std::iter::once(vertex_layout()).chain(motion.buffer()).collect();
            shadow_pipeline_of(&shadow_layout, entry, &buffers, None)
        };
        let shadow_copies_pipeline = shadow_moved("vs_shadow_copies", Motion::Copies);
        let shadow_points_pipeline = shadow_moved("vs_shadow_points", Motion::Points);
        let shadow_cut_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("scene3d cutout shadow"),
            bind_group_layouts: &[&shadow_frame_layout, &object_layout, &map_layout],
            push_constant_ranges: &[],
        });
        let shadow_cut = |layout: &wgpu::PipelineLayout, entry: &str, motion: Motion| {
            let buffers: Vec<_> = std::iter::once(vertex_layout()).chain(motion.buffer()).collect();
            shadow_pipeline_of(layout, entry, &buffers, Some("fs_shadow_cut"))
        };
        let shadow_cut_pipelines = [
            shadow_cut(&shadow_cut_layout, "vs_shadow_cut", Motion::Still),
            shadow_cut(&shadow_skinned_layout, "vs_shadow_cut_skinned", Motion::Bones),
            shadow_cut(&shadow_cut_layout, "vs_shadow_cut_copies", Motion::Copies),
            shadow_cut(&shadow_cut_layout, "vs_shadow_cut_points", Motion::Points),
        ];
        let bones_buffer = bones_buffer(&device, BONES_WINDOW);
        let grid_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("scene3d grid shader"),
            source: wgpu::ShaderSource::Wgsl(
                [
                    orbital_canvas_base::shaders::PRELUDE_3D,
                    include_str!("../grid.wgsl"),
                ]
                .concat()
                .into(),
            ),
        });
        let grid_size = std::mem::size_of::<GridUniform>() as u64;
        let grid_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("scene3d grid"),
            entries: &[uniform_entry(0, vertex_fragment, false, grid_size)],
        });
        let grid_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("scene3d grid"),
            bind_group_layouts: &[&shadow_frame_layout, &grid_layout],
            push_constant_ranges: &[],
        });
        let grid_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("scene3d grid"),
            size: grid_size,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let sky_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("scene3d sky shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("../sky.wgsl").into()),
        });
        let sky_size = std::mem::size_of::<[[f32; 4]; 2]>() as u64;
        let sky_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("scene3d sky"),
            entries: &[uniform_entry(
                0,
                wgpu::ShaderStages::FRAGMENT,
                false,
                sky_size,
            )],
        });
        let sky_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("scene3d sky"),
            size: sky_size,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let frame_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("scene3d frame"),
            size: frame_size,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let linear_frame_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("scene3d linear frame"),
            size: frame_size,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let object_capacity = 64;
        let object_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("scene3d objects"),
            size: OBJECT_STRIDE * object_capacity,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let color_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("scene3d map sampler"),
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let nearest_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("scene3d nearest map sampler"),
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            mag_filter: wgpu::FilterMode::Nearest,
            min_filter: wgpu::FilterMode::Nearest,
            ..Default::default()
        });
        let shadow_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("scene3d shadow sampler"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            compare: Some(wgpu::CompareFunction::LessEqual),
            ..Default::default()
        });
        let placeholder_shadow = depth_texture(&device, 1, 1, 1, true, "scene3d no shadow");
        let white = upload_rgba(
            &device,
            &queue,
            1,
            1,
            1,
            &[255, 255, 255, 255],
            PictureKind::Color.format(),
        );
        let white_map = map_bind_group(
            &device,
            &map_layout,
            alone(&white, &white),
            &color_sampler,
        );
        let mips = MipmapGenerator::new(device.clone());
        let no_environment = Environment::placeholder(&device);
        let all_open = white.create_view(&Default::default());
        let eye_frame_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("scene3d eye frame"),
            size: frame_size,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let transmission = Transmission::new(device.clone());
        let glow = super::glow::GlowPass::new(&device, vertex_layout());
        Self {
            device,
            queue,
            shader,
            frame_layout,
            shadow_frame_layout,
            object_layout,
            map_layout,
            lit_layout,
            lit_skinned_layout,
            shadow_pipeline,
            shadow_cut_pipelines,
            shadow_skinned_pipeline,
            shadow_copies_pipeline,
            shadow_points_pipeline,
            bones_layout,
            bones_buffer,
            rigid_bends: None,
            pipelines: HashMap::new(),
            surfaces: HashMap::new(),
            grid_shader,
            grid_layout,
            grid_pipeline_layout,
            grid_pipelines: HashMap::new(),
            grid_buffer,
            sky_shader,
            sky_layout,
            sky_pipelines: HashMap::new(),
            sky_buffer,
            frame_buffer,
            linear_frame_buffer,
            object_buffer,
            object_capacity,
            color_sampler,
            nearest_sampler,
            shadow_sampler,
            shadow_map: None,
            lamp_map: None,
            lamp_frames: Vec::new(),
            placeholder_shadow,
            white_map,
            white,
            mips,
            maps: HashMap::new(),
            surface_groups: HashMap::new(),
            given: HashMap::new(),
            made_picture_groups: 0,
            surroundings: HashMap::new(),
            occlusion: None,
            lens: None,
            steady: None,
            bounced: None,
            place: String::new(),
            all_open,
            eye_frame_buffer,
            no_environment,
            transmission,
            post: None,
            meshes: HashMap::new(),
            targets: None,
            clock: 0,
            scene_drawn: 0,
            _sweep: Default::default(),
            glow,
            #[cfg(test)]
            drawn: (0, 0),
            #[cfg(test)]
            painted: Vec::new(),
        }
    }

    /// How many times the pictures of a surface were bound together.
    pub fn made_picture_groups(&self) -> usize {
        self.made_picture_groups
    }

    /// How many distinct meshes are on the GPU.
    pub fn cached_meshes(&self) -> usize {
        self.meshes.len()
    }

    /// The module of a shader material's WGSL, made on first use.
    fn surface(&mut self, wgsl: &orbital_canvas_base::shaders::Wgsl) -> u64 {
        let key = wgsl.key();
        let device = &self.device;
        self.surfaces.entry(key).or_insert_with(|| {
            device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("scene3d shader material"),
                source: wgpu::ShaderSource::Wgsl(surface_source(wgsl).into()),
            })
        });
        key
    }

    fn pipeline(&mut self, key: PipelineKey) -> &wgpu::RenderPipeline {
        let device = &self.device;
        let layout = match key.motion {
            Motion::Bones => &self.lit_skinned_layout,
            _ => &self.lit_layout,
        };
        let buffers: Vec<_> = std::iter::once(vertex_layout())
            .chain(key.motion.buffer())
            .collect();
        let (shader, fragment_entry) = match key.surface {
            Some(surface) => (&self.surfaces[&surface], "fs_surface"),
            None if key.cutout => (&self.shader, "fs_cutout"),
            None => (&self.shader, "fs_main"),
        };
        self.pipelines.entry(key).or_insert_with(|| {
            let cull_mode = match key.side {
                Side::Front => Some(wgpu::Face::Back),
                Side::Back => Some(wgpu::Face::Front),
                Side::Double => None,
            };
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("scene3d lit"),
                layout: Some(layout),
                vertex: wgpu::VertexState {
                    module: shader,
                    entry_point: Some(key.motion.entry()),
                    buffers: &buffers,
                    compilation_options: Default::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: shader,
                    entry_point: Some(fragment_entry),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: key.format,
                        blend: match (key.transparent, key.additive) {
                            (_, true) => Some(ADDITIVE),
                            (true, false) => Some(wgpu::BlendState::ALPHA_BLENDING),
                            (false, false) => None,
                        },
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                    compilation_options: Default::default(),
                }),
                primitive: wgpu::PrimitiveState {
                    front_face: wgpu::FrontFace::Ccw,
                    cull_mode,
                    ..Default::default()
                },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: wgpu::TextureFormat::Depth32Float,
                    // three keeps depthWrite on for transparent materials
                    depth_write_enabled: true,
                    depth_compare: wgpu::CompareFunction::LessEqual,
                    stencil: Default::default(),
                    bias: Default::default(),
                }),
                multisample: wgpu::MultisampleState {
                    count: key.samples,
                    ..Default::default()
                },
                multiview: None,
                cache: None,
            })
        })
    }

    fn grid_pipeline(&mut self, key: GridKey) {
        let (device, shader, layout) =
            (&self.device, &self.grid_shader, &self.grid_pipeline_layout);
        self.grid_pipelines.entry(key).or_insert_with(|| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("scene3d grid"),
                layout: Some(layout),
                vertex: wgpu::VertexState {
                    module: shader,
                    entry_point: Some("vs_grid"),
                    buffers: &[],
                    compilation_options: Default::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: shader,
                    entry_point: Some("fs_grid"),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: key.format,
                        blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                    compilation_options: Default::default(),
                }),
                // drei draws the grid's back side, which faces up: visible from above only
                primitive: wgpu::PrimitiveState {
                    front_face: wgpu::FrontFace::Ccw,
                    cull_mode: Some(wgpu::Face::Back),
                    ..Default::default()
                },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: wgpu::TextureFormat::Depth32Float,
                    depth_write_enabled: true,
                    depth_compare: wgpu::CompareFunction::LessEqual,
                    stencil: Default::default(),
                    bias: Default::default(),
                }),
                multisample: wgpu::MultisampleState {
                    count: key.samples,
                    ..Default::default()
                },
                multiview: None,
                cache: None,
            })
        });
    }

    fn sky_pipeline(&mut self, key: GridKey) -> &wgpu::RenderPipeline {
        let (device, shader, bindings) = (&self.device, &self.sky_shader, &self.sky_layout);
        self.sky_pipelines.entry(key).or_insert_with(|| {
            let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("scene3d sky"),
                bind_group_layouts: &[bindings],
                push_constant_ranges: &[],
            });
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("scene3d sky"),
                layout: Some(&layout),
                vertex: wgpu::VertexState {
                    module: shader,
                    entry_point: Some("vs_sky"),
                    buffers: &[],
                    compilation_options: Default::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: shader,
                    entry_point: Some("fs_sky"),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: key.format,
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                    compilation_options: Default::default(),
                }),
                primitive: Default::default(),
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: wgpu::TextureFormat::Depth32Float,
                    depth_write_enabled: false,
                    depth_compare: wgpu::CompareFunction::Always,
                    stencil: Default::default(),
                    bias: Default::default(),
                }),
                multisample: wgpu::MultisampleState {
                    count: key.samples,
                    ..Default::default()
                },
                multiview: None,
                cache: None,
            })
        })
    }

    /// The sky's colours premultiplied for a target that takes them linear or sRGB-encoded, as the clear does.
    fn sky_group(&self, buffer: &wgpu::Buffer, sky: Sky, encode: bool) -> wgpu::BindGroup {
        let premultiplied = |c: [f32; 4]| {
            let channel = |v: f32| if encode { linear_to_srgb(v) } else { v } * c[3];
            [channel(c[0]), channel(c[1]), channel(c[2]), c[3]]
        };
        self.queue.write_buffer(
            buffer,
            0,
            bytemuck::bytes_of(&[premultiplied(sky.top), premultiplied(sky.bottom)]),
        );
        self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("scene3d sky"),
            layout: &self.sky_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: buffer.as_entire_binding(),
            }],
        })
    }

    fn mesh(&mut self, data: &SharedMesh) -> u64 {
        let key = data.key();
        let clock = self.clock;
        if let Some(mesh) = self.meshes.get_mut(&key) {
            mesh.last_used = clock;
            return key;
        }
        let vertices: Vec<Vertex> = data
            .positions
            .iter()
            .enumerate()
            .map(|(i, &position)| Vertex {
                position,
                normal: data.normals.get(i).copied().unwrap_or([0.0, 1.0, 0.0]),
                uv: data.uvs.get(i).copied().unwrap_or([0.0, 0.0]),
            })
            .collect();
        use wgpu::util::DeviceExt;
        let vertex_buffer = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("scene3d vertices"),
                contents: bytemuck::cast_slice(&vertices),
                usage: wgpu::BufferUsages::VERTEX,
            });
        let index_buffer = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("scene3d indices"),
                contents: bytemuck::cast_slice(&data.indices),
                usage: wgpu::BufferUsages::INDEX,
            });
        let bends = data.influences().map(|bend| {
            let bends: Vec<Bend> = bend
                .joints
                .iter()
                .zip(&bend.weights)
                .map(|(&joints, &weights)| Bend { joints, weights })
                .collect();
            self.device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("scene3d bends"),
                    contents: bytemuck::cast_slice(&bends),
                    usage: wgpu::BufferUsages::VERTEX,
                })
        });
        self.meshes.insert(
            key,
            GpuMesh {
                vertices: vertex_buffer,
                bends,
                indices: index_buffer,
                count: data.indices.len() as u32,
                last_used: clock,
            },
        );
        key
    }

    /// Grows the shared one-bone bends to cover `vertices`.
    fn ensure_rigid_bends(&mut self, vertices: usize) {
        let size = (vertices.max(1) * std::mem::size_of::<Bend>()) as u64;
        if self.rigid_bends.as_ref().is_some_and(|b| b.size() >= size) {
            return;
        }
        if let Some(old) = &self.rigid_bends {
            retire_buffer(old);
        }
        use wgpu::util::DeviceExt;
        let bend = Bend {
            joints: [0; 4],
            weights: [1.0, 0.0, 0.0, 0.0],
        };
        self.rigid_bends = Some(self.device.create_buffer_init(
            &wgpu::util::BufferInitDescriptor {
                label: Some("scene3d rigid bends"),
                contents: bytemuck::cast_slice(&vec![bend; vertices.max(1)]),
                usage: wgpu::BufferUsages::VERTEX,
            },
        ));
    }

    /// The bind group of the image at `url`, uploaded as sRGB and sampled nearest or linear; `None` until the asset
    /// has loaded or when it fails. A linear map gets its full mip chain, sent on its own (three's
    /// `generateMipmaps` with `LinearMipmapLinearFilter`); a nearest one keeps its single level, as three's
    /// `NearestFilter` does.
    fn map(
        &mut self,
        url: &str,
        nearest: bool,
    ) -> Result<Option<&wgpu::BindGroup>, Render3DError> {
        let picture = self.picture(url, PictureKind::sampled(nearest))?;
        Ok(picture.map(|(group, _)| group))
    }

    /// The color map of `draw` beside its surface pictures, white where one is not there yet.
    fn detailed_map(
        &mut self,
        draw: &Draw,
    ) -> Result<wgpu::BindGroup, Render3DError> {
        let [normal, surface, over_color, over_normal, over_surface] = draw.detail.clone();
        let color = draw.map.as_ref().map(|(url, _)| (url.clone(), PictureKind::Color));
        let wanted = [color, normal, surface, over_color, over_normal, over_surface];
        let mut pictures: [wgpu::Texture; 6] = std::array::from_fn(|_| self.white.clone());
        let mut all_there = true;
        for (slot, wanted) in pictures.iter_mut().zip(&wanted) {
            if let Some((url, kind)) = wanted {
                match self.picture(url, *kind)? {
                    Some((_, texture)) => *slot = texture.clone(),
                    None => all_there = false,
                }
            }
        }
        if let Some((group, last_used)) = self.surface_groups.get_mut(&wanted) {
            *last_used = self.clock;
            return Ok(group.clone());
        }
        self.made_picture_groups += 1;
        let group = map_bind_group(
            &self.device,
            &self.map_layout,
            pictures.each_ref(),
            &self.color_sampler,
        );
        if all_there {
            self.surface_groups.insert(wanted, (group.clone(), self.clock));
        }
        Ok(group)
    }

    /// The buffer that holds these places, made once for as long as a scene draws them.
    fn given_rows(&mut self, rows: &[u32]) -> wgpu::Buffer {
        use std::hash::{Hash, Hasher};
        use wgpu::util::DeviceExt;
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        rows.hash(&mut hasher);
        let (device, clock) = (&self.device, self.clock);
        let (buffer, last_used) = self.given.entry(hasher.finish()).or_insert_with(|| {
            let buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("scene3d places"),
                // an empty buffer cannot be bound, and no copy is drawn from it
                contents: if rows.is_empty() { &[0; COPY_BYTES as usize] } else { bytemuck::cast_slice(rows) },
                usage: wgpu::BufferUsages::VERTEX,
            });
            (buffer, clock)
        });
        *last_used = clock;
        buffer.clone()
    }

    fn picture(
        &mut self,
        url: &str,
        kind: PictureKind,
    ) -> Result<Option<(&wgpu::BindGroup, &wgpu::Texture)>, Render3DError> {
        let clock = self.clock;
        let nearest = kind == PictureKind::Nearest;
        let key = (url.to_string(), kind);
        if self.maps.contains_key(&key) {
            let entry = self.maps.get_mut(&key).ok_or_else(|| {
                Render3DError::Invalid(format!("the map `{url}` vanished from the cache"))
            })?;
            entry.2 = clock;
            return Ok(Some((&entry.0, &entry.1)));
        }
        let Some(rgba) = self.decode_map(url) else {
            return Ok(None);
        };
        let (w, h) = rgba.dimensions();
        let levels = if nearest { 1 } else { mip_level_count(w, h) };
        let texture = upload_rgba(
            &self.device,
            &self.queue,
            w,
            h,
            levels,
            rgba.as_raw(),
            kind.format(),
        );
        // sent on its own: a scene's pictures in one unsent encoder fill the Metal queue, which then waits for itself
        let mut mips = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("scene3d picture mips"),
        });
        self.mips.generate(&mut mips, &texture)?;
        self.queue.submit([mips.finish()]);
        let sampler = if nearest {
            &self.nearest_sampler
        } else {
            &self.color_sampler
        };
        let group = map_bind_group(
            &self.device,
            &self.map_layout,
            alone(&texture, &self.white),
            sampler,
        );
        self.maps.insert(key.clone(), (group, texture, clock));
        Ok(self.maps.get(&key).map(|entry| (&entry.0, &entry.1)))
    }

    fn decode_map(&self, url: &str) -> Option<image::RgbaImage> {
        orbital_canvas_paint::asset::ensure_asset(url);
        let bytes = orbital_canvas_paint::asset::asset_bytes(url)?;
        let rgba = match orbital_canvas_paint::asset::asset_kind(url)? {
            orbital_canvas_paint::asset::AssetKind::Raster => orbital_canvas_paint::asset::decode_raster(&bytes)
                .map_err(|error| tracing::warn!(target: "almadar::scene3d", url, %error, "map decode failed"))
                .ok()?,
            orbital_canvas_paint::asset::AssetKind::Svg => {
                let size = orbital_canvas_paint::svg::intrinsic_size(url, &bytes)?;
                let raster = orbital_canvas_paint::svg::raster_size(size, 2.0, self.device.limits().max_texture_dimension_2d);
                let r = orbital_canvas_paint::svg::rasterize(url, &bytes, raster.0, raster.1)?;
                image::RgbaImage::from_raw(raster.0, raster.1, r.rgba)?
            }
        };
        Some(rgba)
    }

    fn ensure_targets(
        &mut self,
        width: u32,
        height: u32,
        format: wgpu::TextureFormat,
        samples: u32,
    ) {
        let fits = self.targets.as_ref().is_some_and(|t| {
            t.width == width && t.height == height && t.format == format && t.samples == samples
        });
        if fits {
            return;
        }
        tracing::info!(target: "almadar::scene3d", width, height, ?format, samples, "scene targets made");
        let color = (samples > 1).then(|| {
            self.device
                .create_texture(&wgpu::TextureDescriptor {
                    label: Some("scene3d msaa color"),
                    size: wgpu::Extent3d {
                        width,
                        height,
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count: samples,
                    dimension: wgpu::TextureDimension::D2,
                    format,
                    usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                    view_formats: &[],
                })
                .create_view(&Default::default())
        });
        let depth = depth_texture(&self.device, width, height, samples, false, "scene3d depth");
        self.targets = Some(Targets {
            width,
            height,
            format,
            samples,
            color,
            depth,
        });
    }

    /// Render `scene` into `target` (a texture of this renderer's device, usable as a render attachment), clearing it to
    /// the scene's background first. `samples` is the multisample count (1 or 4).
    pub fn render(
        &mut self,
        scene: &Scene3D,
        target: &wgpu::Texture,
        samples: u32,
    ) -> Result<(), Render3DError> {
        self.next_picture();
        destroy_retired();
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("scene3d"),
            });
        self.encode(&mut encoder, scene, target, samples)?;
        self.queue.submit([encoder.finish()]);
        Ok(())
    }

    /// A picture is being made, with a scene in it or not: lets go of what the last [`KEEP_PICTURES`] pictures did
    /// not draw. Everything let go comes back from the bytes of its asset.
    pub fn next_picture(&mut self) {
        self.clock += 1;
        let clock = self.clock;
        let oldest = clock.saturating_sub(KEEP_PICTURES);
        if let Some(steady) = &mut self.steady {
            steady.prune(oldest);
        }
        if let Some(bounced) = &mut self.bounced {
            bounced.prune(oldest);
        }
        self.meshes
            .retain(|_, mesh| clock - mesh.last_used <= KEEP_PICTURES);
        self.maps.retain(|_, entry| {
            let kept = clock - entry.2 <= KEEP_PICTURES;
            if !kept {
                retire_texture(&entry.1);
            }
            kept
        });
        self.surface_groups
            .retain(|_, kept| clock - kept.1 <= KEEP_PICTURES);
        self.given.retain(|_, kept| {
            let keep = clock - kept.1 <= KEEP_PICTURES;
            if !keep {
                retire_buffer(&kept.0);
            }
            keep
        });
        self.surroundings
            .retain(|_, kept| clock - kept.1 <= KEEP_PICTURES);
        if clock - self.scene_drawn > KEEP_PICTURES {
            self.release_screen();
        }
    }

    /// What is as large as the picture or the shadows of a scene, not one thing in it.
    fn release_screen(&mut self) {
        self.targets = None;
        if let Some(map) = self.shadow_map.take() {
            retire_view(&map);
        }
        if let Some(map) = self.lamp_map.take() {
            retire_view(&map);
        }
        self.lamp_frames.drain(..).for_each(|b| retire_buffer(&b));
        if let Some(lens) = &mut self.lens {
            lens.release();
        }
        if let Some(occlusion) = &mut self.occlusion {
            occlusion.release();
        }
        if let Some(post) = &mut self.post {
            post.release();
        }
        self.transmission.release();
        self.glow.release();
    }

    /// How many textures and buffers of scenes are held; the fixed stand-ins and uniforms are not counted.
    #[cfg(test)]
    pub(crate) fn held(&self) -> usize {
        self.maps.len()
            + self.meshes.len()
            + self.given.len()
            + self.surroundings.len()
            + self.lamp_frames.len()
            + usize::from(self.targets.is_some())
            + usize::from(self.shadow_map.is_some())
            + usize::from(self.lamp_map.is_some())
    }

    /// The points of a bounce box that are due each draw the scene in six small pictures, which are then gathered.
    fn look_round(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        scene: &Scene3D,
        frame: &FrameUniform,
        due: &bounce::Due,
        draw: impl Fn(&Self, &mut wgpu::RenderPass<'_>),
        [shadow, lamps]: [&wgpu::TextureView; 2],
    ) -> Result<(), Render3DError> {
        let (Some(grid), Some(bounced)) = (scene.lights.bounce, &self.bounced) else {
            return Ok(());
        };
        let length = std::mem::size_of::<FrameUniform>() as u64;
        let stride = length.next_multiple_of(u64::from(self.device.limits().min_uniform_buffer_offset_alignment));
        let mut bytes = Vec::with_capacity((stride * u64::from(due.count) * 6) as usize);
        for i in due.first..due.first + due.count {
            let at = bounce::point_at(&grid, i);
            for view in lamp_views(at, scene.camera.near, scene.camera.far) {
                let mut seen = *frame;
                seen.view_proj = view.to_cols_array_2d();
                seen.camera_pos = [at.x, at.y, at.z, 1.0];
                seen.options = [frame.options[0], 0.0, 0.0, 0.0];
                seen.fog_color[3] = 0.0;
                seen.bounce_low[3] = 0.0;
                seen.bounce_points[3] = 1.0;
                bytes.extend_from_slice(bytemuck::bytes_of(&seen));
                bytes.resize(bytes.len().next_multiple_of(stride as usize), 0);
            }
        }
        let frames = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("scene3d bounce frames"),
            size: bytes.len() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.queue.write_buffer(&frames, 0, &bytes);
        retire_buffer(&frames);
        let groups = (0..u64::from(due.count) * 6)
            .map(|i| {
                let one = wgpu::BufferBinding {
                    buffer: &frames,
                    offset: i * stride,
                    size: wgpu::BufferSize::new(length),
                };
                let nothing = self.transmission.placeholder_view();
                self.frame_group(one, [shadow, lamps, &self.all_open], None, nothing, &self.all_open, &self.all_open)
            })
            .collect::<Result<Vec<_>, _>>()?;
        let name = "scene3d bounce";
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some(name),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &due.seen,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &due.depth,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(1.0),
                    store: wgpu::StoreOp::Discard,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: crate::pass_times::pass(name).as_ref().map(crate::pass_times::Stamp::render),
            occlusion_query_set: None,
        });
        for (i, group) in groups.iter().enumerate() {
            let i = i as u32;
            let (left, top) = (i % 6 * bounce::SIDE, (due.first + i / 6) * bounce::SIDE);
            pass.set_viewport(left as f32, top as f32, bounce::SIDE as f32, bounce::SIDE as f32, 0.0, 1.0);
            pass.set_scissor_rect(left, top, bounce::SIDE, bounce::SIDE);
            pass.set_bind_group(0, group, &[]);
            draw(self, &mut pass);
        }
        drop(pass);
        bounced.gather(&self.device, encoder, due);
        Ok(())
    }

    /// Names the place on the page the next picture is for: pictures of one place follow each other.
    pub fn show_at(&mut self, place: &str) {
        if self.place != place {
            place.clone_into(&mut self.place);
        }
    }

    fn post_stack(&mut self, format: wgpu::TextureFormat) -> &mut PostStack {
        if self.post.as_ref().map(|p| p.format()) != Some(format) {
            self.post = None;
        }
        let (device, queue) = (self.device.clone(), self.queue.clone());
        self.post
            .get_or_insert_with(|| PostStack::new(device, queue, format))
    }

    /// Builds what surrounds the scene on first use; `None` while its picture is loading.
    fn surroundings(
        &mut self,
        kind: &EnvironmentKind,
        encoder: &mut wgpu::CommandEncoder,
    ) -> Result<Option<SurroundingsKey>, Render3DError> {
        let clock = self.clock;
        let (key, built) = match kind {
            EnvironmentKind::Room => {
                if let Some(kept) = self.surroundings.get_mut(&None) {
                    kept.1 = clock;
                    return Ok(Some(None));
                }
                (None, Environment::room(&self.device, &self.queue)?)
            }
            EnvironmentKind::Picture { map, turn, .. } => {
                let key = Some((map.clone(), turn.to_bits()));
                if let Some(kept) = self.surroundings.get_mut(&key) {
                    kept.1 = clock;
                    return Ok(Some(key));
                }
                let Some((_, picture)) = self.picture(map, PictureKind::Color)? else {
                    return Ok(None);
                };
                let picture = picture.clone();
                let source = Source::Picture {
                    picture: &picture,
                    turn: *turn,
                };
                (
                    key,
                    Environment::encode(&self.device, &self.queue, encoder, source)?,
                )
            }
        };
        self.surroundings.insert(key.clone(), (built, clock));
        Ok(Some(key))
    }

    /// The depth of each part's draws seen through the light matrix of its frame, in its square of `view` (left, top,
    /// side) or over all of it.
    fn draw_depth(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        view: &wgpu::TextureView,
        parts: &[(&wgpu::Buffer, Option<[u32; 3]>, Vec<&Draw>)],
        objects: &wgpu::BindGroup,
        bones: &wgpu::BindGroup,
    ) {
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("scene3d shadow"),
            color_attachments: &[],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(1.0),
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: crate::pass_times::pass("scene3d shadow").as_ref().map(crate::pass_times::Stamp::render),
            occlusion_query_set: None,
        });
        for (frame, square, draws) in parts {
            let frame_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("scene3d shadow frame"),
                layout: &self.shadow_frame_layout,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: frame.as_entire_binding(),
                }],
            });
            pass.set_bind_group(0, &frame_group, &[]);
            if let Some([left, top, side]) = *square {
                pass.set_viewport(left as f32, top as f32, side as f32, side as f32, 0.0, 1.0);
                pass.set_scissor_rect(left, top, side, side);
            }
            for draw in draws {
                let mesh = &self.meshes[&draw.mesh];
                let [still, bent, copied, points] = &self.shadow_cut_pipelines;
                pass.set_pipeline(match (draw.motion(), draw.cut.is_some()) {
                    (Motion::Still, false) => &self.shadow_pipeline,
                    (Motion::Bones, false) => &self.shadow_skinned_pipeline,
                    (Motion::Copies, false) => &self.shadow_copies_pipeline,
                    (Motion::Points, false) => &self.shadow_points_pipeline,
                    (Motion::Still, true) => still,
                    (Motion::Bones, true) => bent,
                    (Motion::Copies, true) => copied,
                    (Motion::Points, true) => points,
                });
                pass.set_bind_group(2, draw.cut.as_ref().unwrap_or(&self.white_map), &[]);
                pass.set_bind_group(1, objects, &[(draw.slot as u64 * OBJECT_STRIDE) as u32]);
                self.draw_geometry(&mut pass, mesh, draw, bones);
            }
        }
    }

    fn frame_group(
        &self,
        uniform: wgpu::BufferBinding<'_>,
        [shadow, lamps, bounced]: [&wgpu::TextureView; 3],
        environment: Option<&SurroundingsKey>,
        transmission: &wgpu::TextureView,
        open: &wgpu::TextureView,
        far: &wgpu::TextureView,
    ) -> Result<wgpu::BindGroup, Render3DError> {
        let environment = match environment {
            Some(key) => self.surroundings.get(key).map(|(e, _)| e).ok_or_else(|| {
                Render3DError::Invalid("the environment was not built before the frame".into())
            })?,
            None => &self.no_environment,
        };
        let [environment_texture, environment_sampler] = environment.bind_entries(3);
        Ok(self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("scene3d frame"),
            layout: &self.frame_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::Buffer(uniform),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(shadow),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(&self.shadow_sampler),
                },
                environment_texture,
                environment_sampler,
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: wgpu::BindingResource::TextureView(transmission),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: wgpu::BindingResource::Sampler(self.transmission.sampler()),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: wgpu::BindingResource::TextureView(open),
                },
                wgpu::BindGroupEntry {
                    binding: 8,
                    resource: wgpu::BindingResource::TextureView(far),
                },
                wgpu::BindGroupEntry {
                    binding: 9,
                    resource: wgpu::BindingResource::TextureView(lamps),
                },
                wgpu::BindGroupEntry {
                    binding: 10,
                    resource: wgpu::BindingResource::TextureView(bounced),
                },
            ],
        }))
    }

    fn draw_mesh(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        draw: &Draw,
        objects: &wgpu::BindGroup,
        bones: &wgpu::BindGroup,
        map: Option<&wgpu::BindGroup>,
        key: PipelineKey,
    ) {
        let mesh = &self.meshes[&draw.mesh];
        pass.set_pipeline(&self.pipelines[&key]);
        pass.set_bind_group(1, objects, &[(draw.slot as u64 * OBJECT_STRIDE) as u32]);
        pass.set_bind_group(2, map.unwrap_or(&self.white_map), &[]);
        self.draw_geometry(pass, mesh, draw, bones);
    }

    /// The mesh's triangles, bent by its bones when the draw poses it, with the pipeline and object already set.
    fn draw_geometry(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        mesh: &GpuMesh,
        draw: &Draw,
        bones: &wgpu::BindGroup,
    ) {
        // A model may hold a piece without triangles, and wgpu panics on a slice of an empty buffer.
        if mesh.count == 0 {
            return;
        }
        pass.set_vertex_buffer(0, mesh.vertices.slice(..));
        let bends = mesh.bends.as_ref().or(self.rigid_bends.as_ref());
        if let (Some(offset), Some(bends)) = (draw.bones, bends) {
            pass.set_bind_group(3, bones, &[offset]);
            pass.set_vertex_buffer(1, bends.slice(..));
        }
        let mut copies = 1;
        if let Some(moved) = &draw.moved {
            pass.set_vertex_buffer(1, moved.buffer.slice(moved.offset..));
            copies = moved.copies;
        }
        pass.set_index_buffer(mesh.indices.slice(..), wgpu::IndexFormat::Uint32);
        pass.draw_indexed(0..mesh.count, 0, 0..copies);
    }

    pub fn encode(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        scene: &Scene3D,
        target: &wgpu::Texture,
        samples: u32,
    ) -> Result<(), Render3DError> {
        self.scene_drawn = self.clock;
        let (width, height, format) = (target.width(), target.height(), target.format());
        let samples = if samples > 1 { 4 } else { 1 };
        if scene.lights.points.len() > MAX_POINTS {
            return Err(Render3DError::Invalid(format!(
                "{} point lights; a scene holds at most {MAX_POINTS}",
                scene.lights.points.len()
            )));
        }
        // @react-three/postprocessing mounts its composer only around an effect
        let effects = scene
            .post
            .filter(|p| p.bloom.is_some() || p.vignette.is_some() || lens::wanted(p) || p.steady.is_some());
        // a WebGL2 device, which runs no compute, cannot read a depth texel by its place either
        let reads_depth = self.device.limits().max_compute_workgroups_per_dimension > 0;
        let mut depth_view = None;
        let lit_format = if effects.is_some() {
            post::HDR_FORMAT
        } else {
            format
        };
        let with_environment = match &scene.environment {
            None => None,
            Some(kind) => self.surroundings(kind, encoder)?.map(|key| (key, kind.strength())),
        };
        let aspect = width as f32 / height.max(1) as f32;
        let steady = scene.post.and_then(|p| p.steady).filter(|_| reads_depth);
        let whole_view = view_projection(scene, aspect);
        let view_proj = match steady {
            None => whole_view,
            Some(_) => self.steady.get_or_insert_with(|| Steady::new(&self.device)).off(
                &self.device,
                &self.place,
                self.clock,
                (width, height),
                whole_view,
            ),
        };
        let view = Mat4::look_at_rh(
            Vec3::from(scene.camera.eye),
            Vec3::from(scene.camera.target),
            Vec3::from(scene.camera.up),
        );
        let (right, up) = (view.row(0), view.row(1));

        let shadow = scene
            .lights
            .directional
            .and_then(|light| light.shadow.filter(|_| scene.shadows).map(|s| (light, s)));
        let light_view_proj = shadow
            .map(|(light, s)| {
                light_view_projection(
                    Vec3::from(light.position),
                    Vec3::from(light.target),
                    s.extent,
                    s.near,
                    s.far,
                )
            })
            .unwrap_or(Mat4::IDENTITY);

        let mut frame = FrameUniform {
            view_proj: view_proj.to_cols_array_2d(),
            light_view_proj: light_view_proj.to_cols_array_2d(),
            camera_pos: [
                scene.camera.eye[0],
                scene.camera.eye[1],
                scene.camera.eye[2],
                1.0,
            ],
            ambient: scene
                .lights
                .ambient
                .map_or([0.0; 4], |a| color3(a.color, a.intensity, 0.0)),
            hemi_sky: scene
                .lights
                .hemisphere
                .map_or([0.0; 4], |h| color3(h.sky, h.intensity, 1.0)),
            hemi_ground: scene
                .lights
                .hemisphere
                .map_or([0.0; 4], |h| color3(h.ground, h.intensity, 0.0)),
            dir_to_light: [0.0; 4],
            dir_color: [0.0; 4],
            shadow: [0.0; 4],
            point_pos: [[0.0; 4]; MAX_POINTS],
            point_color: [[0.0; 4]; MAX_POINTS],
            options: [
                scene.lights.points.len() as f32,
                (effects.is_none()
                    && scene.tone_mapping == orbital_canvas_base::scene3d::model::ToneMapping::Aces)
                    as u32 as f32,
                (effects.is_none() && !format.is_srgb()) as u32 as f32,
                with_environment.as_ref().map_or(0.0, |(_, strength)| *strength),
            ],
            camera_right: [right.x, right.y, right.z, 0.0],
            camera_up: [up.x, up.y, up.z, 0.0],
            clock: [scene.time, 0.0, 0.0, 0.0],
            fog_color: scene.fog.map_or([0.0; 4], |f| color3(f.color, 1.0, 1.0)),
            fog_range: scene.fog.map_or([0.0; 4], |f| [f.near, f.far, 0.0, 0.0]),
            point_shadow: [[-1.0, 0.0, 0.0, 0.0]; MAX_POINTS],
            point_size: [[0.0; 4]; MAX_POINTS / 4],
            bounce_low: [0.0; 4],
            bounce_high: [0.0; 4],
            bounce_points: [0.0; 4],
        };
        if let Some(light) = scene.lights.directional {
            let to_light =
                (Vec3::from(light.position) - Vec3::from(light.target)).normalize_or_zero();
            frame.dir_to_light = [to_light.x, to_light.y, to_light.z, 1.0];
            frame.dir_color = color3(light.color, light.intensity, 0.0);
        }
        if let Some((_, s)) = shadow {
            frame.shadow = [s.bias, s.normal_bias, 1.0 / s.map_size.max(1) as f32, 1.0];
            frame.clock[1] = s.far - s.near;
        }
        for (i, p) in scene.lights.points.iter().enumerate() {
            frame.point_pos[i] = [p.position[0], p.position[1], p.position[2], p.distance];
            frame.point_color[i] = color3(p.color, p.intensity, p.decay);
        }
        if let Some(b) = scene.lights.bounce {
            frame.bounce_low = [b.low[0], b.low[1], b.low[2], 1.0];
            frame.bounce_high = [b.high[0], b.high[1], b.high[2], 0.0];
            frame.bounce_points = [b.points[0] as f32, b.points[1] as f32, b.points[2] as f32, 0.0];
        }
        // each lamp with shadows: its six views and the side of their pictures, all lamps sharing the widest
        let mut lamps: Vec<[Mat4; 6]> = Vec::new();
        let mut lamp_side = 1;
        for (i, p) in scene.lights.points.iter().enumerate() {
            let Some(s) = p.shadow.filter(|_| scene.shadows) else {
                continue;
            };
            frame.point_shadow[i] = [lamps.len() as f32, s.bias, s.near, s.far];
            frame.point_size[i / 4][i % 4] = s.light_size;
            lamps.push(lamp_views(Vec3::from(p.position), s.near, s.far));
            lamp_side = lamp_side.max(s.map_size);
        }
        let widest = self.device.limits().max_texture_dimension_2d;
        if lamp_side * 3 > widest || lamp_side * 2 * lamps.len() as u32 > widest {
            return Err(Render3DError::Invalid(format!(
                "{} point lights with shadows of {lamp_side} texels need more than this card's {widest}; lower shadowSize",
                lamps.len()
            )));
        }
        self.queue
            .write_buffer(&self.frame_buffer, 0, bytemuck::bytes_of(&frame));
        // three renders the transmission target with NoToneMapping into a linear half-float buffer
        let linear_frame = FrameUniform {
            options: [frame.options[0], 0.0, 0.0, frame.options[3]],
            ..frame
        };
        self.queue.write_buffer(
            &self.linear_frame_buffer,
            0,
            bytemuck::bytes_of(&linear_frame),
        );

        // Objects: one uniform slot each, and the meshes uploaded (or found in the cache).
        let needed = scene.meshes.len().max(1) as u64;
        if needed > self.object_capacity {
            self.object_capacity = needed.next_power_of_two();
            retire_buffer(&self.object_buffer);
            self.object_buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("scene3d objects"),
                size: OBJECT_STRIDE * self.object_capacity,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
        }
        let mut objects = vec![0u8; (OBJECT_STRIDE * needed) as usize];
        // Glows: each glowing mesh's coverage blurred in its atlas tile, drawn below as a quad over that tile.
        let glowing: Vec<(usize, f32)> = scene
            .meshes
            .iter()
            .enumerate()
            .filter_map(|(i, m)| m.glow.map(|sigma| (i, sigma)))
            .collect();
        let glow_frame = if glowing.is_empty() {
            None
        } else {
            let shapes = glowing
                .iter()
                .map(|&(i, _)| as_posed(i, &scene.meshes[i]))
                .collect::<Result<Vec<SharedMesh>, _>>()?;
            let inputs: Vec<(&MeshData, f32)> = glowing
                .iter()
                .zip(&shapes)
                .map(|(&(_, sigma), shape)| (&**shape, sigma))
                .collect();
            let (tiles, size) =
                super::glow::plan(&inputs).map_err(|e| Render3DError::Invalid(e.to_string()))?;
            let keys: Vec<u64> = shapes.iter().map(|shape| self.mesh(shape)).collect();
            let quad = self.mesh(&unit_quad().into());
            let buffers: Vec<(&wgpu::Buffer, &wgpu::Buffer, u32)> = keys
                .iter()
                .map(|k| {
                    let m = &self.meshes[k];
                    (&m.vertices, &m.indices, m.count)
                })
                .collect();
            let atlas =
                self.glow
                    .encode(&self.device, &self.queue, encoder, size, &tiles, &buffers)?;
            let group = map_bind_group(
                &self.device,
                &self.map_layout,
                alone(atlas, &self.white),
                &self.color_sampler,
            );
            let atlas_size = self.glow.atlas_size().ok_or_else(|| {
                Render3DError::Invalid(
                    "the glow atlas was not drawn before its tiles were placed".into(),
                )
            })?;
            let uv: Vec<[f32; 4]> = tiles.iter().map(|t| t.uv(atlas_size)).collect();
            Some((tiles, uv, quad, group))
        };
        let mut glass = false;
        let mut draws = Vec::with_capacity(scene.meshes.len());
        let mut bones: Vec<Bone> = Vec::new();
        // (program buffer, offset in it, offset in the bone buffer, length)
        let mut bone_copies: Vec<(wgpu::Buffer, u64, u64, u64)> = Vec::new();
        for (i, instance) in scene.meshes.iter().enumerate() {
            let glow_tile = match (&glow_frame, instance.glow) {
                (Some((tiles, uv, _, _)), Some(_)) => {
                    let n = glowing.iter().position(|&(g, _)| g == i).ok_or_else(|| {
                        Render3DError::Invalid(format!("mesh {i} glows but has no glow tile"))
                    })?;
                    Some((tiles[n].rect, uv[n]))
                }
                _ => None,
            };
            let m = &instance.material;
            if instance.mesh.indices.len() % 3 != 0 {
                return Err(Render3DError::Invalid(format!(
                    "mesh {i}: the index count is not a multiple of three"
                )));
            }
            let model = Mat4::from_cols_array(&instance.transform);
            let mut flags = 0u32;
            if m.flat_shading {
                flags |= FLAG_FLAT;
            }
            if instance.receive_shadow && (shadow.is_some() || !lamps.is_empty()) {
                flags |= FLAG_RECEIVE_SHADOW;
            }
            if m.map.is_some() {
                flags |= FLAG_MAP;
            }
            let detail = [
                (m.normal_map.as_ref().map(|n| &n.map), PictureKind::Data),
                (m.surface_map.as_ref(), PictureKind::Data),
                (
                    m.over.as_ref().and_then(|o| o.map.as_ref()),
                    PictureKind::Color,
                ),
                (
                    m.over.as_ref().and_then(|o| o.normal_map.as_ref()),
                    PictureKind::Data,
                ),
                (
                    m.over.as_ref().and_then(|o| o.surface_map.as_ref()),
                    PictureKind::Data,
                ),
            ]
            .map(|(url, kind)| url.map(|url| (url.clone(), kind)));
            if m.lay.is_some_and(|l| l.vary) {
                flags |= FLAG_VARY;
            }
            if m.over.as_ref().is_some_and(|o| o.lies) {
                flags |= FLAG_OVER_LIES;
            }
            for (picture, flag) in detail.iter().zip([
                FLAG_NORMAL_MAP,
                FLAG_SURFACE_MAP,
                FLAG_OVER_MAP,
                FLAG_OVER_NORMAL,
                FLAG_OVER_SURFACE,
            ]) {
                if let Some((url, kind)) = picture {
                    if self.picture(url, *kind)?.is_some() {
                        flags |= flag;
                    }
                }
            }
            if !m.fog {
                flags |= FLAG_NO_FOG;
            }
            let mirrors = if reads_depth { m.mirrors } else { 0.0 };
            if mirrors > 0.0 {
                flags |= FLAG_MIRRORS;
            }
            if instance.copies.as_ref().is_some_and(|c| c.whole) {
                flags |= FLAG_WHOLE;
            }
            let flat = match m.kind {
                MaterialKind::Flat(flat) => flat,
                _ => Flat::default(),
            };
            if flat.cutout {
                flags |= FLAG_CUTOUT;
            }
            if flat.billboard {
                flags |= FLAG_BILLBOARD;
            }
            if glow_tile.is_some() {
                flags |= FLAG_MAP | FLAG_QUAD;
            }
            let kind = match m.kind {
                MaterialKind::Basic => 0.0,
                MaterialKind::Standard => 1.0,
                MaterialKind::Physical => 2.0,
                MaterialKind::Toon => 3.0,
                MaterialKind::Flat(_) => 4.0,
                MaterialKind::Shader => 5.0,
            };
            let surface = match (m.kind, &m.shader) {
                (MaterialKind::Shader, Some(shader)) => Some(shader),
                (MaterialKind::Shader, None) => {
                    return Err(Render3DError::Invalid(format!(
                        "mesh {i}: a shader material without its WGSL"
                    )))
                }
                _ => None,
            };
            let additive =
                flat.additive || surface.is_some_and(|s| s.blend == ShaderBlend::Additive);
            if additive && scene.fog.is_some() {
                flags |= FLAG_ADDITIVE;
            }
            let uniform = ObjectUniform {
                model: model.to_cols_array_2d(),
                normal_model: model.inverse().transpose().to_cols_array_2d(),
                color: [m.color[0], m.color[1], m.color[2], m.opacity],
                emissive: color3(m.emissive, m.emissive_intensity, 0.0),
                params: [m.metalness, m.roughness, kind, flags as f32],
                physical: [
                    m.transmission,
                    m.ior,
                    m.normal_map.as_ref().map_or(0.0, |n| n.scale),
                    surface.map_or(0.0, |s| s.since),
                ],
                quad: glow_tile.map_or([0.0, 0.0, 1.0, 1.0], |(rect, _)| rect),
                uv_rect: glow_tile.map_or([0.0, 0.0, 1.0, 1.0], |(_, uv)| uv),
                custom_a: surface.map_or([mirrors, m.skin, m.hair, m.alpha_test], |s| s.a),
                custom_b: surface.map_or([0.0; 4], |s| s.b),
                lay: [
                    m.lay.map_or(0.0, |l| l.tile),
                    m.occlusion,
                    m.over.as_ref().map_or(0.0, |o| o.cover),
                    m.over.as_ref().map_or(1.0, |o| o.tile),
                ],
                over: m
                    .over
                    .as_ref()
                    .map_or([0.0; 4], |o| color3(o.color, 1.0, o.patch)),
            };
            let offset = i * OBJECT_STRIDE as usize;
            objects[offset..offset + std::mem::size_of::<ObjectUniform>()]
                .copy_from_slice(bytemuck::bytes_of(&uniform));
            let bends = instance.mesh.influences().is_some() && !instance.pose.is_empty();
            if bends && instance.pose.len() < instance.mesh.bones() {
                return Err(Render3DError::Invalid(format!(
                    "mesh {i}: {} bones pose a skin of {}",
                    instance.pose.len(),
                    instance.mesh.bones()
                )));
            }
            let driven = instance.bones.filter(|_| glow_tile.is_none());
            let bone_offset = (driven.is_none()
                && bends
                && glow_tile.is_none()
                && instance.mesh.bones() <= MAX_BONES)
                .then(|| {
                    let offset = std::mem::size_of_val(&bones[..]) as u32;
                    bones.extend(instance.pose.iter().take(instance.mesh.bones()).map(|m| {
                        let rows = m.transpose().to_cols_array_2d();
                        [rows[0], rows[1], rows[2]]
                    }));
                    // the next draw's bones start on a dynamic-offset boundary, 16 bones being 768 bytes
                    bones.resize(bones.len().next_multiple_of(16), [[0.0; 4]; 3]);
                    offset
                });
            let bone_offset = match driven {
                Some(source) => {
                    let count = instance.mesh.bones().max(1);
                    if count > MAX_BONES {
                        return Err(Render3DError::Invalid(format!(
                            "mesh {i}: {count} bones; a mesh whose bones a buffer holds has at most {MAX_BONES}"
                        )));
                    }
                    let length = (count * std::mem::size_of::<Bone>()) as u64;
                    let buffer = program_buffer(i, "bones", source, length, BUFFER_COPY)?;
                    let offset = std::mem::size_of_val(&bones[..]) as u32;
                    let end = bones.len() + count;
                    bones.extend(instance.pose.iter().take(count).map(|m| {
                        let rows = m.transpose().to_cols_array_2d();
                        [rows[0], rows[1], rows[2]]
                    }));
                    bones.resize(
                        end,
                        [
                            [1.0, 0.0, 0.0, 0.0],
                            [0.0, 1.0, 0.0, 0.0],
                            [0.0, 0.0, 1.0, 0.0],
                        ],
                    );
                    bones.resize(bones.len().next_multiple_of(16), [[0.0; 4]; 3]);
                    bone_copies.push((buffer, source.offset, u64::from(offset), length));
                    Some(offset)
                }
                None => bone_offset,
            };
            let moved = match (instance.copies.as_deref(), instance.points) {
                _ if glow_tile.is_some() => None,
                (None, None) => None,
                (Some(copies), None) if !bends && driven.is_none() => Some(match &copies.at {
                    CopyRows::Program(at) => Moved {
                        motion: Motion::Copies,
                        buffer: program_buffer(
                            i,
                            "copies",
                            *at,
                            u64::from(copies.count) * COPY_BYTES,
                            BUFFER_VERTEX,
                        )?,
                        offset: at.offset,
                        copies: copies.count,
                    },
                    CopyRows::Given(rows) => Moved {
                        motion: Motion::Copies,
                        buffer: self.given_rows(rows),
                        offset: 0,
                        copies: copies.count,
                    },
                }),
                (None, Some(at)) if !bends && driven.is_none() => Some(Moved {
                    motion: Motion::Points,
                    buffer: program_buffer(
                        i,
                        "points",
                        at,
                        instance.mesh.positions.len() as u64 * POINT_BYTES,
                        BUFFER_VERTEX,
                    )?,
                    offset: at.offset,
                    copies: 1,
                }),
                _ => {
                    return Err(Render3DError::Invalid(format!(
                        "mesh {i}: a program moves a mesh by one of bones, copies and points"
                    )))
                }
            };
            let mesh = match (&glow_frame, glow_tile) {
                (Some((_, _, quad, _)), Some(_)) => *quad,
                // more bones than the shader holds: posed here instead
                _ if bends && bone_offset.is_none() => self.mesh(&as_posed(i, instance)?),
                _ => self.mesh(&instance.mesh),
            };
            if driven.is_some() && instance.mesh.influences().is_none() {
                self.ensure_rigid_bends(instance.mesh.positions.len());
            }
            let center = if flat.billboard {
                model.transform_point3(Vec3::ZERO)
            } else {
                model.transform_point3(instance.mesh.centre(&instance.pose))
            };
            // a glow reaches past its mesh, and a program's buffer moves one anywhere: both always count as in view
            let corners = instance
                .mesh
                .extent(&instance.pose)
                .filter(|_| glow_tile.is_none() && driven.is_none() && moved.is_none())
                .map(|extent| {
                    let (sx, sy) = (
                        model.x_axis.truncate().length(),
                        model.y_axis.truncate().length(),
                    );
                    extent.corners().map(|c| {
                        if flat.billboard {
                            center + right.truncate() * (c.x * sx) + up.truncate() * (c.y * sy)
                        } else {
                            model.transform_point3(c)
                        }
                    })
                });
            let within = |view: &Mat4| corners.as_ref().is_none_or(|c| in_view(view, c));
            let clear = matches!(m.kind, MaterialKind::Physical) && m.transmission > 0.0;
            glass |= clear;
            let list = if mirrors > 0.0 || clear {
                List::Transmissive
            } else if m.is_transparent() {
                List::Transparent
            } else {
                List::Opaque
            };
            draws.push(Draw {
                slot: i,
                mesh,
                depth: view_proj.project_point3(center).z,
                reach: corners.as_ref().map_or(&[center][..], |c| &c[..]).iter().fold(f32::MIN, |far, &c| far.max((view_proj * c.extend(1.0)).z)),
                list,
                mirrors: mirrors > 0.0,
                transparent: m.is_transparent(),
                additive,
                side: m.side,
                map: m.map.clone().map(|url| (url, flat.nearest)),
                detail,
                cast_shadow: instance.cast_shadow
                    && glow_tile.is_none()
                    && shadow.is_some()
                    && within(&light_view_proj),
                lamps: if instance.cast_shadow && glow_tile.is_none() && !m.is_transparent() {
                    let views = lamps.iter().flatten().enumerate();
                    views.fold(0, |bits, (i, view)| bits | (u64::from(within(view)) << i))
                } else {
                    0
                },
                bones: bone_offset,
                moved,
                seen: within(&view_proj),
                glow: glow_tile.is_some(),
                surface: surface.map(|s| self.surface(&s.wgsl)),
                cutout: m.alpha_test > 0.0 && surface.is_none() && glow_tile.is_none(),
                cut: None,
            });
        }
        // a glow sorts with the shape the mapper emits right after it, and draws first: the sort is stable
        for d in 0..draws.len().saturating_sub(1) {
            if draws[d].glow && !draws[d + 1].glow {
                draws[d].depth = draws[d + 1].depth;
            }
        }
        self.queue.write_buffer(&self.object_buffer, 0, &objects);
        let object_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("scene3d objects"),
            layout: &self.object_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: &self.object_buffer,
                    offset: 0,
                    size: wgpu::BufferSize::new(std::mem::size_of::<ObjectUniform>() as u64),
                }),
            }],
        });

        let bones_size = std::mem::size_of_val(&bones[..]) as u64 + BONES_WINDOW;
        if bones_size > self.bones_buffer.size() {
            retire_buffer(&self.bones_buffer);
            self.bones_buffer = bones_buffer(&self.device, bones_size.next_power_of_two());
        }
        self.queue
            .write_buffer(&self.bones_buffer, 0, bytemuck::cast_slice(&bones));
        // the write above lands before this encoder's commands, so the program's bones replace the clip's
        for (buffer, from, to, length) in &bone_copies {
            encoder.copy_buffer_to_buffer(buffer, *from, &self.bones_buffer, *to, *length);
        }
        let bones_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("scene3d bones"),
            layout: &self.bones_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: &self.bones_buffer,
                    offset: 0,
                    size: wgpu::BufferSize::new(BONES_WINDOW),
                }),
            }],
        });

        let mut map_groups: Vec<Option<wgpu::BindGroup>> = Vec::with_capacity(draws.len());
        for draw in &mut draws {
            let group = match (&draw.map, &glow_frame) {
                (_, Some((_, _, _, glow_group))) if draw.glow => Some(glow_group.clone()),
                _ if draw.detail.iter().any(Option::is_some) => {
                    Some(self.detailed_map(draw)?)
                }
                (Some((url, nearest)), _) => self.map(url, *nearest)?.cloned(),
                _ => None,
            };
            draw.cut = group.clone().filter(|_| draw.cutout);
            map_groups.push(group);
        }

        // Shadow pass.
        let shadow_view = match shadow {
            Some((_, s)) => {
                let side = s.map_size.max(1);
                let view = kept_depth(&self.device, &mut self.shadow_map, [side, side], "scene3d shadow map");
                let casts: Vec<&Draw> = draws
                    .iter()
                    .filter(|d| d.cast_shadow && !d.transparent)
                    .collect();
                self.draw_depth(
                    encoder,
                    &view,
                    &[(&self.frame_buffer, None, casts)],
                    &object_group,
                    &bones_group,
                );
                view
            }
            None => self.placeholder_shadow.clone(),
        };
        let lamp_view = if lamps.is_empty() {
            self.placeholder_shadow.clone()
        } else {
            let size = [lamp_side * 3, lamp_side * 2 * lamps.len() as u32];
            let view = kept_depth(&self.device, &mut self.lamp_map, size, "scene3d lamp map");
            while self.lamp_frames.len() < lamps.len() * 6 {
                self.lamp_frames.push(self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("scene3d lamp frame"),
                    size: std::mem::size_of::<FrameUniform>() as u64,
                    usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                }));
            }
            let parts: Vec<_> = lamps
                .iter()
                .flatten()
                .zip(&self.lamp_frames)
                .enumerate()
                .map(|(i, (seen, buffer))| {
                    // the whole frame copied: naming its fields in a closure crashes rustc 1.93
                    let mut lamp_frame = frame;
                    lamp_frame.light_view_proj = seen.to_cols_array_2d();
                    self.queue.write_buffer(buffer, 0, bytemuck::bytes_of(&lamp_frame));
                    let (column, row) = (i as u32 % 3, i as u32 / 3);
                    let casts = draws.iter().filter(|d| d.lamps & (1 << i) != 0).collect();
                    (buffer, Some([column * lamp_side, row * lamp_side, lamp_side]), casts)
                })
                .collect();
            self.draw_depth(encoder, &view, &parts, &object_group, &bones_group);
            view
        };

        let occlusion = scene.post.and_then(|p| p.occlusion).filter(|_| reads_depth);
        let seen_through = scene.post.filter(|p| reads_depth && lens::wanted(p));
        let mirrors = draws.iter().any(|d| d.seen && d.mirrors);
        if occlusion.is_some() || seen_through.is_some() || steady.is_some() || mirrors {
            let near: Vec<&Draw> = draws
                .iter()
                .filter(|d| d.seen && (d.list == List::Opaque || d.mirrors))
                .collect();
            // the shadow pipelines draw through the light's matrix, which here is the camera's
            let eye_frame = FrameUniform {
                light_view_proj: frame.view_proj,
                ..frame
            };
            self.queue
                .write_buffer(&self.eye_frame_buffer, 0, bytemuck::bytes_of(&eye_frame));
            let depth = self
                .occlusion
                .get_or_insert_with(|| Occlusion::new(&self.device))
                .depth(&self.device, width, height)
                .clone();
            self.draw_depth(
                encoder,
                &depth,
                &[(&self.eye_frame_buffer, None, near)],
                &object_group,
                &bones_group,
            );
            depth_view = Some(depth);
        }
        if seen_through.is_some() || mirrors {
            let behind = self
                .lens
                .get_or_insert_with(|| Lens::new(&self.device))
                .behind(&self.device, (width, height));
            if mirrors {
                let without: Vec<&Draw> = draws
                    .iter()
                    .filter(|d| d.seen && d.list == List::Opaque)
                    .collect();
                self.draw_depth(
                    encoder,
                    &behind,
                    &[(&self.eye_frame_buffer, None, without)],
                    &object_group,
                    &bones_group,
                );
            }
            if let Some(lens) = &mut self.lens {
                lens.draw_as(&self.device, scene.drawing.as_ref());
                lens.see(
                    &self.device,
                    &self.queue,
                    Sight {
                        view_proj,
                        light_view_proj: frame.light_view_proj,
                        camera: scene.camera.eye,
                        time: scene.time,
                        to_light: frame.dir_to_light,
                        sun: frame.dir_color,
                        shadow: shadow.map(|(_, s)| s.bias),
                    },
                    &scene.post.unwrap_or_default(),
                );
            }
        }
        let sun_shadow = (&shadow_view, &self.shadow_sampler);
        let far_view = self
            .lens
            .as_ref()
            .filter(|_| mirrors)
            .and_then(|lens| lens.far(&self.device, encoder, sun_shadow, &self.all_open))
            .unwrap_or_else(|| self.all_open.clone());
        let open_view = occlusion
            .zip(self.occlusion.as_ref())
            .and_then(|(settings, occlusion)| {
                occlusion.encode(
                    &self.device,
                    &self.queue,
                    encoder,
                    view_proj,
                    scene.camera.eye,
                    settings,
                    &self.all_open,
                )
            })
            .unwrap_or(&self.all_open)
            .clone();

        // Opaque front to back by its farthest point, so that a ground comes after what stands on it and hides part of it;
        // transmissive front to back, then transparent back to front.
        let mut order: Vec<usize> = (0..draws.len()).filter(|&d| draws[d].seen).collect();
        order.sort_by(|&a, &b| {
            let (da, db) = (&draws[a], &draws[b]);
            da.list.cmp(&db.list).then_with(|| {
                match da.list {
                    List::Opaque => da.reach.total_cmp(&db.reach),
                    List::Transmissive => da.depth.total_cmp(&db.depth),
                    List::Transparent => db.depth.total_cmp(&da.depth),
                }
            })
        });
        #[cfg(test)]
        {
            let shadowed = draws
                .iter()
                .filter(|d| d.cast_shadow && !d.transparent)
                .count();
            self.drawn = (shadowed, order.len());
            self.painted = order.iter().map(|&d| draws[d].slot).collect();
        }
        let transmissive = draws.iter().any(|d| d.seen && d.list == List::Transmissive);
        for draw in &draws {
            self.pipeline(pipeline_key(draw, lit_format, samples, draw.side));
            if transmissive {
                match draw.list {
                    List::Opaque => {
                        self.pipeline(pipeline_key(
                            draw,
                            transmission::FORMAT,
                            transmission::SAMPLES,
                            draw.side,
                        ));
                    }
                    List::Transmissive if draw.side == Side::Double => {
                        self.pipeline(pipeline_key(
                            draw,
                            transmission::FORMAT,
                            transmission::SAMPLES,
                            Side::Back,
                        ));
                    }
                    _ => {}
                }
            }
        }
        let bounce_view = match scene.lights.bounce {
            None => self.all_open.clone(),
            Some(grid) => {
                let thrown: Vec<usize> = (0..draws.len())
                    .filter(|&i| draws[i].list == List::Opaque && !draws[i].glow)
                    .collect();
                let key = |draw: &Draw| pipeline_key(draw, bounce::FORMAT, 1, draw.side);
                for &i in &thrown {
                    self.pipeline(key(&draws[i]));
                }
                let loaded = map_groups.iter().flatten().count();
                let due = self
                    .bounced
                    .get_or_insert_with(|| Bounced::new(&self.device, &self.queue, lamp_views(Vec3::ZERO, 1.0, 2.0)))
                    .due(&self.device, &self.place, self.clock, grid, (draws.len(), loaded));
                self.look_round(encoder, scene, &frame, &due, |renderer, pass| {
                    for &i in &thrown {
                        renderer.draw_mesh(pass, &draws[i], &object_group, &bones_group, map_groups[i].as_ref(), key(&draws[i]));
                    }
                }, [&shadow_view, &lamp_view])?;
                due.light
            }
        };
        let grid_key = GridKey {
            format: lit_format,
            samples,
        };
        let grid_draw = match &scene.grid {
            Some(g) => {
                let center = Vec3::from(g.center);
                let eye = Vec3::from(scene.camera.eye);
                let uniform = GridUniform {
                    center: [center.x, center.y, center.z, 1.0],
                    size: [g.size[0], g.size[1], g.cell_size, g.section_size],
                    lines: [
                        g.cell_thickness,
                        g.section_thickness,
                        g.fade_distance,
                        g.fade_strength,
                    ],
                    cell_color: g.cell_color,
                    section_color: g.section_color,
                    camera_on_plane: [eye.x, center.y, eye.z, g.fade_from],
                };
                self.queue
                    .write_buffer(&self.grid_buffer, 0, bytemuck::bytes_of(&uniform));
                self.grid_pipeline(grid_key);
                let frame_only = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("scene3d grid frame"),
                    layout: &self.shadow_frame_layout,
                    entries: &[wgpu::BindGroupEntry {
                        binding: 0,
                        resource: self.frame_buffer.as_entire_binding(),
                    }],
                });
                let params = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("scene3d grid"),
                    layout: &self.grid_layout,
                    entries: &[wgpu::BindGroupEntry {
                        binding: 0,
                        resource: self.grid_buffer.as_entire_binding(),
                    }],
                });
                Some((view_proj.project_point3(center).z, frame_only, params))
            }
            None => None,
        };

        let sky_key = GridKey {
            format: lit_format,
            samples,
        };
        let transmission_sky_key = GridKey {
            format: transmission::FORMAT,
            samples: transmission::SAMPLES,
        };
        if scene.sky.is_some() {
            self.sky_pipeline(sky_key);
            if transmissive {
                self.sky_pipeline(transmission_sky_key);
            }
        }
        let sky_group = scene.sky.map(|sky| {
            self.sky_group(
                &self.sky_buffer,
                sky,
                effects.is_none() && !format.is_srgb(),
            )
        });
        // the transmission target is linear, so its sky has its own buffer
        let linear_sky_group = scene.sky.filter(|_| transmissive).map(|sky| {
            let buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("scene3d linear sky"),
                size: std::mem::size_of::<[[f32; 4]; 2]>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            retire_buffer(&buffer);
            self.sky_group(&buffer, sky, false)
        });

        // three's renderTransmissionPass: the opaque list, then double-sided transmissive back faces.
        let transmission_view = if transmissive {
            let opaque_group = self.frame_group(
                self.linear_frame_buffer.as_entire_buffer_binding(),
                [&shadow_view, &lamp_view, &bounce_view],
                with_environment.as_ref().map(|(key, _)| key),
                self.transmission.placeholder_view(),
                &self.all_open,
                &self.all_open,
            )?;
            // a mirror shows the scene blurred and by a depth of half the size; glass shows it as it is
            let (across, down) = if glass { (width, height) } else { (width.div_ceil(2), height.div_ceil(2)) };
            let mut pass =
                self.transmission
                    .begin_opaque(encoder, across, down, scene.background)?;
            if let Some(sky) = &linear_sky_group {
                pass.set_pipeline(&self.sky_pipelines[&transmission_sky_key]);
                pass.set_bind_group(0, sky, &[]);
                pass.draw(0..3, 0..1);
            }
            pass.set_bind_group(0, &opaque_group, &[]);
            for &index in &order {
                let draw = &draws[index];
                if draw.list != List::Opaque {
                    continue;
                }
                self.draw_mesh(
                    &mut pass,
                    draw,
                    &object_group,
                    &bones_group,
                    map_groups[index].as_ref(),
                    pipeline_key(draw, transmission::FORMAT, transmission::SAMPLES, draw.side),
                );
            }
            drop(pass);
            self.transmission.end_opaque(encoder)?;
            let back_faces: Vec<usize> = order
                .iter()
                .copied()
                .filter(|&i| draws[i].list == List::Transmissive && draws[i].side == Side::Double)
                .collect();
            if !back_faces.is_empty() {
                let back_group = self.frame_group(
                    self.linear_frame_buffer.as_entire_buffer_binding(),
                    [&shadow_view, &lamp_view, &bounce_view],
                    with_environment.as_ref().map(|(key, _)| key),
                    &self.transmission.opaque_view()?,
                    &self.all_open,
                    &self.all_open,
                )?;
                let mut pass = self.transmission.begin_back_faces(encoder)?;
                pass.set_bind_group(0, &back_group, &[]);
                for &index in &back_faces {
                    let draw = &draws[index];
                    self.draw_mesh(
                        &mut pass,
                        draw,
                        &object_group,
                        &bones_group,
                        map_groups[index].as_ref(),
                        pipeline_key(
                            draw,
                            transmission::FORMAT,
                            transmission::SAMPLES,
                            Side::Back,
                        ),
                    );
                }
                drop(pass);
                self.transmission.end_back_faces(encoder)?;
            }
            Some(self.transmission.view()?)
        } else {
            None
        };
        let frame_group = self.frame_group(
            self.frame_buffer.as_entire_buffer_binding(),
            [&shadow_view, &lamp_view, &bounce_view],
            with_environment.as_ref().map(|(key, _)| key),
            transmission_view
                .as_ref()
                .unwrap_or(self.transmission.placeholder_view()),
            &open_view,
            &far_view,
        )?;

        let scene_view = effects.map(|_| self.post_stack(format).scene_target(width, height));
        self.ensure_targets(width, height, lit_format, samples);
        let targets = self.targets.as_ref().ok_or_else(|| {
            Render3DError::Invalid("the lit pass targets were not made for this frame".into())
        })?;
        let target_view = target.create_view(&Default::default());
        // the clear bypasses the shader, so it takes the same sRGB encode a non-sRGB target gets there, premultiplied;
        // under post it stays linear, as three's setClearColor into the composer's buffer
        let bg = scene.background;
        let channel = |linear: f32| -> f64 {
            let encoded = if effects.is_some() || format.is_srgb() {
                linear
            } else {
                linear_to_srgb(linear)
            };
            (encoded * bg[3]) as f64
        };
        let clear = wgpu::Color {
            r: channel(bg[0]),
            g: channel(bg[1]),
            b: channel(bg[2]),
            a: bg[3] as f64,
        };
        let output = scene_view.as_ref().unwrap_or(&target_view);
        // The samples are never read again once resolved: kept, a phone's card writes all of them to memory each picture.
        let (view, resolve, store) = match &targets.color {
            Some(msaa) => (msaa, Some(output), wgpu::StoreOp::Discard),
            None => (output, None, wgpu::StoreOp::Store),
        };
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("scene3d lit"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view,
                depth_slice: None,
                resolve_target: resolve,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(clear),
                    store,
                },
            })],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &targets.depth,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(1.0),
                    store: wgpu::StoreOp::Discard,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: crate::pass_times::pass("scene3d lit").as_ref().map(crate::pass_times::Stamp::render),
            occlusion_query_set: None,
        });
        if let Some(sky) = &sky_group {
            pass.set_pipeline(&self.sky_pipelines[&sky_key]);
            pass.set_bind_group(0, sky, &[]);
            pass.draw(0..3, 0..1);
        }
        pass.set_bind_group(0, &frame_group, &[]);
        let mut grid_pending = grid_draw.as_ref();
        for &index in &order {
            let draw = &draws[index];
            // the grid is a transparent object: drawn among them, back to front
            if draw.list == List::Transparent {
                if let Some((_, frame_only, params)) =
                    grid_pending.filter(|(d, _, _)| *d >= draw.depth)
                {
                    pass.set_pipeline(&self.grid_pipelines[&grid_key]);
                    pass.set_bind_group(0, frame_only, &[]);
                    pass.set_bind_group(1, params, &[]);
                    pass.draw(0..6, 0..1);
                    pass.set_bind_group(0, &frame_group, &[]);
                    grid_pending = None;
                }
            }
            self.draw_mesh(
                &mut pass,
                draw,
                &object_group,
                &bones_group,
                map_groups[index].as_ref(),
                pipeline_key(draw, lit_format, samples, draw.side),
            );
        }
        if let Some((_, frame_only, params)) = grid_pending {
            pass.set_pipeline(&self.grid_pipelines[&grid_key]);
            pass.set_bind_group(0, frame_only, &[]);
            pass.set_bind_group(1, params, &[]);
            pass.draw(0..6, 0..1);
        }
        drop(pass);

        let scene_view = match (steady, &depth_view, &scene_view, &mut self.steady) {
            (Some(share), Some(depth), Some(scene_view), Some(steady)) => steady.blend(
                &self.device,
                &self.queue,
                encoder,
                &self.place,
                share,
                (whole_view, view_proj),
                scene_view,
                depth,
            ),
            _ => scene_view,
        };
        let scene_view = match (seen_through, &depth_view, &scene_view, &self.lens) {
            (Some(post), Some(depth), Some(scene_view), Some(lens)) => lens.through(
                &self.device,
                encoder,
                &post,
                scene_view,
                depth,
                (&shadow_view, &self.shadow_sampler),
                &self.all_open,
            ),
            _ => scene_view,
        };
        if let (Some(settings), Some(scene_view)) = (effects, &scene_view) {
            let bloom = settings.bloom.map(|b| post::Bloom {
                intensity: b.intensity,
                threshold: b.threshold,
                smoothing: b.smoothing,
            });
            let vignette = settings.vignette.map(|v| post::Vignette {
                offset: v.offset,
                darkness: v.darkness,
            });
            self.post_stack(format).apply(
                encoder,
                scene_view,
                (width, height),
                &target_view,
                bloom,
                vignette,
            )?;
        }
        Ok(())
    }

    #[cfg(test)]
    fn map_levels(&self, url: &str, nearest: bool) -> Option<u32> {
        self.maps
            .get(&(url.to_string(), PictureKind::sampled(nearest)))
            .map(|entry| entry.1.mip_level_count())
    }
}

/// A buffer use and the name a program declares it by.
type BufferUse = (wgpu::BufferUsages, &'static str);
const BUFFER_COPY: BufferUse = (wgpu::BufferUsages::COPY_SRC, "copy-src");
const BUFFER_VERTEX: BufferUse = (wgpu::BufferUsages::VERTEX, "vertex");

/// The program buffer mesh `i` takes its `what` from, checked to hold `length` bytes at the stated offset.
fn program_buffer(
    i: usize,
    what: &str,
    source: BoneSource,
    length: u64,
    (needed, named): BufferUse,
) -> Result<wgpu::Buffer, Render3DError> {
    use crate::gpu::drawable::{resolve, DrawableGpu};
    let refuse = |why: String| Render3DError::Invalid(format!("mesh {i} {what}: {why}"));
    let (buffer, size, usage) = match resolve(source.id, source.device) {
        Ok(DrawableGpu::Buffer {
            buffer,
            size,
            usage,
        }) => (buffer, size, usage),
        Ok(DrawableGpu::Texture { .. }) => {
            return Err(refuse(format!(
                "handle {} is a texture, not a buffer",
                source.id
            )))
        }
        Err(error) => return Err(refuse(error.to_string())),
    };
    if !usage.contains(needed) {
        return Err(refuse(format!(
            "the gpu buffer {} was not created with `{named}` usage",
            source.id
        )));
    }
    if !source.offset.is_multiple_of(wgpu::COPY_BUFFER_ALIGNMENT) {
        return Err(refuse(format!(
            "offset {} is not a multiple of {}",
            source.offset,
            wgpu::COPY_BUFFER_ALIGNMENT
        )));
    }
    if source.offset.checked_add(length).is_none_or(|end| end > size) {
        return Err(refuse(format!(
            "{length} bytes at offset {} run past the {size} bytes of gpu buffer {}",
            source.offset, source.id
        )));
    }
    Ok(buffer)
}

/// The instance's geometry as its pose leaves it.
fn as_posed(i: usize, instance: &MeshInstance) -> Result<SharedMesh, Render3DError> {
    if instance.pose.is_empty() || instance.mesh.influences().is_none() {
        return Ok(instance.mesh.clone());
    }
    let shape = instance
        .posed()
        .map_err(|e| Render3DError::Invalid(format!("mesh {i}: {e}")))?;
    Ok(shape.into_owned().into())
}

fn pipeline_key(draw: &Draw, format: wgpu::TextureFormat, samples: u32, side: Side) -> PipelineKey {
    PipelineKey {
        format,
        samples,
        side,
        motion: draw.motion(),
        transparent: draw.transparent,
        additive: draw.additive,
        surface: draw.surface,
        cutout: draw.cutout,
    }
}

/// three's `AdditiveBlending` (no premultiplied alpha): source times its alpha, added to what is there.
const ADDITIVE: wgpu::BlendState = wgpu::BlendState {
    color: wgpu::BlendComponent {
        src_factor: wgpu::BlendFactor::SrcAlpha,
        dst_factor: wgpu::BlendFactor::One,
        operation: wgpu::BlendOperation::Add,
    },
    alpha: wgpu::BlendComponent {
        src_factor: wgpu::BlendFactor::SrcAlpha,
        dst_factor: wgpu::BlendFactor::One,
        operation: wgpu::BlendOperation::Add,
    },
};

fn linear_to_srgb(c: f32) -> f32 {
    let c = c.clamp(0.0, 1.0);
    if c <= 0.0031308 {
        c * 12.92
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    }
}

/// Whether any of `corners` can land inside the view: false only when they all lie beyond one side of it.
fn in_view(view_proj: &Mat4, corners: &[Vec3]) -> bool {
    let clip: Vec<Vec4> = corners.iter().map(|c| *view_proj * c.extend(1.0)).collect();
    let beyond = |side: fn(&Vec4) -> bool| clip.iter().all(side);
    !(beyond(|c| c.x < -c.w)
        || beyond(|c| c.x > c.w)
        || beyond(|c| c.y < -c.w)
        || beyond(|c| c.y > c.w)
        || beyond(|c| c.z < 0.0)
        || beyond(|c| c.z > c.w))
}

/// `sampled` is for a depth texture a shader reads (the shadow map); the frame's own depth target is only an attachment,
/// which a WebGL2 device can make at any sample count (it has no multisampled textures).
fn depth_texture(
    device: &wgpu::Device,
    width: u32,
    height: u32,
    samples: u32,
    sampled: bool,
    label: &str,
) -> wgpu::TextureView {
    let usage = if sampled {
        wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING
    } else {
        wgpu::TextureUsages::RENDER_ATTACHMENT
    };
    device
        .create_texture(&wgpu::TextureDescriptor {
            label: Some(label),
            size: wgpu::Extent3d {
                width: width.max(1),
                height: height.max(1),
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: samples,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            usage,
            view_formats: &[],
        })
        .create_view(&Default::default())
}

fn upload_rgba(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    width: u32,
    height: u32,
    levels: u32,
    rgba: &[u8],
    format: wgpu::TextureFormat,
) -> wgpu::Texture {
    crate::texture::upload_rgba(
        device,
        queue,
        rgba,
        width,
        height,
        crate::texture::TextureSpec {
            label: "scene3d map",
            format,
            mip_levels: levels,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::RENDER_ATTACHMENT,
        },
    )
}

/// The kept depth picture, made anew only when its size changes.
fn kept_depth(
    device: &wgpu::Device,
    kept: &mut Option<wgpu::TextureView>,
    [width, height]: [u32; 2],
    label: &str,
) -> wgpu::TextureView {
    if let Some(view) = kept
        .as_ref()
        .filter(|v| (v.texture().width(), v.texture().height()) == (width, height))
    {
        return view.clone();
    }
    if let Some(old) = kept.as_ref() {
        retire_view(old);
    }
    let view = depth_texture(device, width, height, 1, true, label);
    *kept = Some(view.clone());
    view
}

fn depth_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Depth,
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        ..detail_entry(binding)
    }
}

fn detail_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: true },
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    }
}

/// A color picture without any other.
fn alone<'a>(color: &'a wgpu::Texture, white: &'a wgpu::Texture) -> [&'a wgpu::Texture; 6] {
    [color, white, white, white, white, white]
}

fn map_bind_group(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    pictures: [&wgpu::Texture; 6],
    sampler: &wgpu::Sampler,
) -> wgpu::BindGroup {
    let [color, normal, surface, over_color, over_normal, over_surface] =
        pictures.map(|t| t.create_view(&Default::default()));
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("scene3d map"),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(&color),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::Sampler(sampler),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: wgpu::BindingResource::TextureView(&normal),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: wgpu::BindingResource::TextureView(&surface),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: wgpu::BindingResource::TextureView(&over_color),
            },
            wgpu::BindGroupEntry {
                binding: 5,
                resource: wgpu::BindingResource::TextureView(&over_normal),
            },
            wgpu::BindGroupEntry {
                binding: 6,
                resource: wgpu::BindingResource::TextureView(&over_surface),
            },
        ],
    })
}

#[cfg(test)]
mod integration_tests;

impl Drop for GpuMesh {
    fn drop(&mut self) {
        retire_buffer(&self.vertices);
        retire_buffer(&self.indices);
        if let Some(bends) = &self.bends {
            retire_buffer(bends);
        }
    }
}

impl Drop for Targets {
    fn drop(&mut self) {
        if let Some(color) = &self.color {
            retire_view(color);
        }
        retire_view(&self.depth);
    }
}

// The fields that are not their own owner: maps, places and the buffers this renderer made for itself.
impl Drop for Renderer3D {
    fn drop(&mut self) {
        self.release_screen();
        self.maps.values().for_each(|entry| retire_texture(&entry.1));
        self.given.values().for_each(|kept| retire_buffer(&kept.0));
        retire_texture(&self.white);
        retire_view(&self.placeholder_shadow);
        for buffer in [
            &self.bones_buffer,
            &self.object_buffer,
            &self.grid_buffer,
            &self.sky_buffer,
            &self.frame_buffer,
            &self.linear_frame_buffer,
            &self.eye_frame_buffer,
        ] {
            retire_buffer(buffer);
        }
        if let Some(bends) = &self.rigid_bends {
            retire_buffer(bends);
        }
    }
}
