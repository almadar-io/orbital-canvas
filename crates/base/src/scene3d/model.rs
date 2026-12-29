//! The retained 3D scene the mappers build and the 3D renderer draws: world space is Y-up and right-handed, colors are
//! linear RGB, and every mesh carries its own world transform (groups are flattened by the mapper).

use super::mesh::SharedMesh;
use super::skin::{self, SkinError};
use glam::Mat4;
use serde::{Deserialize, Serialize};
use std::borrow::Cow;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Scene3D {
    pub camera: Camera,
    /// Linear RGBA the frame clears to.
    pub background: [f32; 4],
    pub lights: Lights,
    /// Whether lights that cast shadows render a shadow map.
    pub shadows: bool,
    pub tone_mapping: ToneMapping,
    pub meshes: Vec<MeshInstance>,
    /// A ground grid drawn as drei's `Grid` draws it.
    pub grid: Option<Grid>,
    #[serde(default)]
    pub interaction: Interaction,
    /// Whether any drawable declares a keyframe animation, so the host keeps redrawing on its canvas clock.
    #[serde(default)]
    pub animated: bool,
    /// Image-based lighting for standard and physical materials (`lighting.environment`).
    #[serde(default)]
    pub environment: Option<EnvironmentKind>,
    /// The post-processing stack (`post`): bloom and vignette as @react-three/postprocessing draws them.
    #[serde(default)]
    pub post: Option<PostSettings>,
    /// Seconds on the canvas clock; a shader material reads it as `px.time`.
    #[serde(default)]
    pub time: f32,
    /// Linear distance fog over every mesh and the grid; the background takes none.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fog: Option<Fog>,
    /// A vertical gradient drawn behind everything, over `background`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sky: Option<Sky>,
    /// The program's own WGSL for `post.ink`: it declares `fn draw(at: vec2<f32>) -> vec4<f32>` for the whole picture.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub drawing: Option<crate::shaders::Wgsl>,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
pub struct Fog {
    /// Linear RGB.
    pub color: [f32; 3],
    /// World distances from the camera: none of the fog before `near`, all of it from `far`.
    pub near: f32,
    pub far: f32,
}

/// Linear RGBA at the top and bottom edges of the view.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
pub struct Sky {
    pub top: [f32; 4],
    pub bottom: [f32; 4],
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "kebab-case")]
pub enum EnvironmentKind {
    /// three's `RoomEnvironment` through `PMREMGenerator`.
    Room,
    /// A picture of all directions, twice as wide as high: straight up along its top edge, +X in its middle. `turn`
    /// radians turn it about the vertical axis; `strength` scales its light.
    Picture {
        map: String,
        strength: f32,
        turn: f32,
    },
}

impl EnvironmentKind {
    pub fn strength(&self) -> f32 {
        match self {
            Self::Room => 1.0,
            Self::Picture { strength, .. } => *strength,
        }
    }
}

#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize, PartialEq)]
pub struct PostSettings {
    pub bloom: Option<BloomSettings>,
    pub vignette: Option<VignetteSettings>,
    #[serde(default)]
    pub occlusion: Option<OcclusionSettings>,
    #[serde(default)]
    pub air: Option<AirSettings>,
    #[serde(default)]
    pub focus: Option<FocusSettings>,
    #[serde(default)]
    pub grade: Option<GradeSettings>,
    #[serde(default)]
    pub ink: Option<InkSettings>,
    /// How much of a picture comes from the ones before it, from 0 to under 1: more calms finer flicker and settles
    /// later. `None` draws each on its own.
    #[serde(default)]
    pub steady: Option<f32>,
}

/// Haze that lies near the ground: `dense` is the share one world unit takes at the height `base`, falling off with
/// `height`; `color` is its own linear light, `shafts` how much of the sun it scatters where the sun reaches it, and
/// `reach` how far from the camera it is gathered.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
pub struct AirSettings {
    pub color: [f32; 3],
    pub dense: f32,
    pub base: f32,
    pub height: f32,
    pub shafts: f32,
    pub reach: f32,
}

/// A lens: sharp from `at - range` to `at + range` world units, at most `blur` thousandths of the view's height wide beyond.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
pub struct FocusSettings {
    pub at: f32,
    pub range: f32,
    pub blur: f32,
}

/// The colour of a place, on linear light: 1 and white change nothing. `shade` tints the dark, `light` the bright.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
pub struct GradeSettings {
    pub exposure: f32,
    pub contrast: f32,
    pub saturation: f32,
    pub shade: [f32; 3],
    pub light: [f32; 3],
}

/// The picture as a drawing: `color` lines, `width` thousandths of the view's height wide, where a shape ends and, by
/// `detail` from 0 to 1, where its colours change. `paint` thousandths of the view's height are gathered into one
/// patch, light falls in `tones` flat steps and `hatch` from 0 to 1 strokes the dark; 0 leaves each as it is.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
pub struct InkSettings {
    pub color: [f32; 3],
    pub width: f32,
    pub detail: f32,
    pub paint: f32,
    pub tones: f32,
    pub hatch: f32,
}

/// Where surfaces come close to each other less light from all around reaches them: `radius` world units is how near
/// counts, `strength` how much is taken. Lamps and the sun are not dimmed.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
pub struct OcclusionSettings {
    pub radius: f32,
    pub strength: f32,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
pub struct BloomSettings {
    pub intensity: f32,
    pub threshold: f32,
    pub smoothing: f32,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
pub struct VignetteSettings {
    pub offset: f32,
    pub darkness: f32,
}

/// What a host needs to turn pointer input into the scene's own events: whether the user may orbit the camera,
/// and how world points map back to scene cells (`scene = world / cell + min`).
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub struct Interaction {
    pub orbit: bool,
    pub cell: f32,
    pub min_x: f32,
    pub min_z: f32,
    /// The scene cell of each top-level drawable that carries an id.
    pub cells: Vec<CellId>,
    /// The far edge of the drawn bounds, in scene units (with `min_x`/`min_z`, the board the ground spans).
    #[serde(default)]
    pub max_x: f32,
    #[serde(default)]
    pub max_z: f32,
    /// A following camera's starting pose, which it eases from toward its mapped pose (three's first frame).
    #[serde(default)]
    pub follow_from: Option<[f32; 3]>,
    /// Every top-level drawn position, in scene units (overlays: coordinates, minimap).
    #[serde(default)]
    pub drawn: Vec<[f64; 2]>,
    /// Edit mode: drawables are selected and dragged instead of the camera orbiting.
    #[serde(default)]
    pub editable: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct CellId {
    pub x: i64,
    pub y: i64,
    pub id: String,
}

/// drei's `Grid`: cell and section lines on the y = `center[1]` plane, faded with distance from the camera's
/// projection onto that plane, visible from above only.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
pub struct Grid {
    pub center: [f32; 3],
    /// Extent along X and Z.
    pub size: [f32; 2],
    pub cell_size: f32,
    pub cell_thickness: f32,
    /// Linear RGBA; the alpha scales the line's opacity.
    pub cell_color: [f32; 4],
    pub section_size: f32,
    pub section_thickness: f32,
    pub section_color: [f32; 4],
    pub fade_distance: f32,
    pub fade_strength: f32,
    pub fade_from: f32,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "kebab-case")]
pub enum ToneMapping {
    None,
    Aces,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
#[serde(tag = "kind", rename_all = "kebab-case")]
pub enum Projection {
    Perspective {
        fov_y_degrees: f32,
    },
    /// `height` is the world-space height the view spans.
    Orthographic {
        height: f32,
    },
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
pub struct Camera {
    pub eye: [f32; 3],
    pub target: [f32; 3],
    pub up: [f32; 3],
    pub projection: Projection,
    pub near: f32,
    pub far: f32,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub struct Lights {
    pub ambient: Option<AmbientLight>,
    pub hemisphere: Option<HemisphereLight>,
    pub directional: Option<DirectionalLight>,
    pub points: Vec<PointLight>,
    /// Where surfaces light each other; `None` where they do not.
    #[serde(default)]
    pub bounce: Option<Bounce>,
}

/// A box in which surfaces throw light at each other, measured at `points` places along each of its edges. A place
/// outside it takes what its nearest side takes.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
pub struct Bounce {
    pub low: [f32; 3],
    pub high: [f32; 3],
    pub points: [u32; 3],
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
pub struct AmbientLight {
    pub color: [f32; 3],
    pub intensity: f32,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
pub struct HemisphereLight {
    pub sky: [f32; 3],
    pub ground: [f32; 3],
    pub intensity: f32,
}

/// A light from `position` toward `target`; a shadow caster when `shadow` is set.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
pub struct DirectionalLight {
    pub position: [f32; 3],
    pub target: [f32; 3],
    pub color: [f32; 3],
    pub intensity: f32,
    pub shadow: Option<ShadowSettings>,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
pub struct ShadowSettings {
    pub map_size: u32,
    pub bias: f32,
    pub normal_bias: f32,
    /// Half the extent of the light's orthographic shadow camera.
    pub extent: f32,
    pub near: f32,
    pub far: f32,
}

/// `distance` 0 means unbounded; `decay` follows the physically based inverse-square falloff at 2.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
pub struct PointLight {
    pub position: [f32; 3],
    pub color: [f32; 3],
    pub intensity: f32,
    pub distance: f32,
    pub decay: f32,
    /// Set when things between the light and a surface keep its light away.
    #[serde(default)]
    pub shadow: Option<PointShadow>,
}

/// The shadows of a point light: the depth of what stands round it, one square picture for each of six directions.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
pub struct PointShadow {
    /// The side of each of the six pictures, in texels.
    pub map_size: u32,
    /// How wide the light itself is, in world units: the wider, the softer a shadow gets away from what throws it. 0 is
    /// a point, whose shadows are sharp.
    #[serde(default)]
    pub light_size: f32,
    /// How far a surface may lie behind what the light sees and still be lit, in world units.
    pub bias: f32,
    pub near: f32,
    pub far: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct MeshInstance {
    pub mesh: SharedMesh,
    /// Where each bone of a skinned mesh places its vertices, in the mesh's own space; empty draws it as modelled.
    #[serde(default)]
    pub pose: Vec<Mat4>,
    /// Column-major world transform.
    pub transform: [f32; 16],
    pub material: Material,
    pub cast_shadow: bool,
    pub receive_shadow: bool,
    /// The id of the innermost drawable this mesh belongs to, for picking.
    #[serde(default)]
    pub id: Option<String>,
    /// Draw only the mesh's coverage, Gaussian-blurred by this sigma in its local units within its local XY plane, in
    /// the material's color: canvas `shadowBlur` (twice the sigma) under a flat shape.
    #[serde(default)]
    pub glow: Option<f32>,
    /// Bone matrices on the graphics card that replace `pose` when drawn; `pose` still serves bounds and sorting.
    #[serde(default)]
    pub bones: Option<BoneSource>,
    /// Places on the graphics card the mesh is drawn at, once per copy.
    #[serde(default)]
    pub copies: Option<Box<CopySource>>,
    /// Vertices on the graphics card that replace the mesh's own positions and normals: per vertex 32 bytes, position
    /// xyz and normal xyz, each padded to four floats. The last float may hold a colour that multiplies the material's,
    /// as 1 + red + 256 green + 65536 blue in whole steps of 255; 0 is no colour.
    #[serde(default)]
    pub points: Option<BoneSource>,
}

/// Where one 64-byte block per copy lies: three rows of a 3x4 matrix in the mesh's own space, then a
/// colour (rgba) that multiplies the material's. A copy with a zero matrix is not seen.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct CopySource {
    pub at: CopyRows,
    pub count: u32,
    /// The copies place the finished instance, its own transform included, in the scene, not its vertices in their own
    /// space: what a model of several parts needs.
    #[serde(default)]
    pub whole: bool,
}

/// The blocks of a mesh's copies: in a program's buffer, or given with the scene as the bits of 16 floats a copy.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CopyRows {
    Program(BoneSource),
    Given(Vec<u32>),
}

/// Where a GPU buffer holds one 48-byte block (three rows of a 3x4 matrix) per joint of the skin, from `offset`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct BoneSource {
    pub id: u64,
    pub device: u64,
    pub offset: u64,
}

impl MeshInstance {
    /// The mesh's geometry with its bones applied.
    pub fn posed(&self) -> Result<Cow<'_, MeshData>, SkinError> {
        match self.mesh.influences() {
            Some(bend) if !self.pose.is_empty() => skin::skin_mesh(
                &self.mesh,
                &bend.joints,
                &bend.weights,
                &self.pose,
                Mat4::IDENTITY,
                Mat4::IDENTITY,
            )
            .map(Cow::Owned),
            _ => Ok(Cow::Borrowed(&self.mesh)),
        }
    }
}

/// Indexed triangles in the mesh's local space, counter-clockwise front faces.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub struct MeshData {
    pub positions: Vec<[f32; 3]>,
    pub normals: Vec<[f32; 3]>,
    pub uvs: Vec<[f32; 2]>,
    pub indices: Vec<u32>,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Hash)]
#[serde(rename_all = "kebab-case")]
pub enum MaterialKind {
    Basic,
    Standard,
    Physical,
    Toon,
    Flat(Flat),
    /// The surface is coloured by the program's own WGSL ([`Material::shader`]).
    Shader,
}

/// How a shader material's colour meets what is behind it.
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize, PartialEq, Eq, Hash)]
#[serde(rename_all = "kebab-case")]
pub enum ShaderBlend {
    #[default]
    Opaque,
    Alpha,
    Additive,
}

/// A surface coloured by a program's own WGSL (`material.kind: "shader"`).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct SurfaceShader {
    /// WGSL that declares `fn shade(px: Pixel) -> vec4<f32>`: the pixel's linear colour and alpha.
    pub wgsl: crate::shaders::Wgsl,
    /// `material.uniforms.a` and `.b`, read as `px.a` and `px.b`.
    pub a: [f32; 4],
    pub b: [f32; 4],
    /// Seconds from `material.anchor` to this frame's epoch, read as `px.since`; 0 without an anchor or an epoch.
    #[serde(default)]
    pub since: f32,
    pub blend: ShaderBlend,
}

impl Material {
    /// Whether the surface can look different at another instant by itself.
    pub fn reads_clock(&self) -> bool {
        self.shader.as_ref().is_some_and(|s| s.wgsl.reads_clock())
    }
}

/// An unlit, always-blended surface as three draws its 2D drawables in a 3D scene (`MeshBasicMaterial` with
/// `transparent`): sprites, labels and ground shapes. It lives on the material kind because these switches change how
/// the renderer samples, blends and places the surface, and every other kind leaves them off.
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize, PartialEq, Eq, Hash)]
pub struct Flat {
    /// Sample the map with nearest filtering (three's `NearestFilter` on sprite textures), else linear.
    pub nearest: bool,
    /// Discard fragments whose alpha (map × opacity) is below 0.1, three's sprite `alphaTest`.
    pub cutout: bool,
    /// Add to what is behind (three's `AdditiveBlending`, the canvas `lighter` blend mode) instead of blending over it.
    pub additive: bool,
    /// Turn to face the camera as drei's `Billboard` does: the mesh keeps its world origin and scale, and its local X/Y
    /// axes follow the camera's right and up vectors.
    pub billboard: bool,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Hash)]
#[serde(rename_all = "kebab-case")]
pub enum Side {
    Front,
    Back,
    Double,
}

/// A picture of surface detail: each texel is a normal in the surface's own frame, red along u and green against v
/// (glTF's `normalTexture`), its lean scaled by `scale`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct NormalMap {
    pub map: String,
    pub scale: f32,
}

/// Pictures laid on a mesh from its three sides, one repeat every `tile` world units, so nothing stretches and no
/// UVs are needed. `vary` turns the picture a quarter in some places, so its repeat does not show; not for a pattern
/// such as bricks.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
pub struct Lay {
    pub tile: f32,
    pub vary: bool,
}

/// A second layer: `cover` is how much of the material lies under it, 0 none, 1 all; its patches are about `patch`
/// world units wide and settle first where the material below is low (dark in the red of its surface map).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Over {
    pub map: Option<String>,
    pub normal_map: Option<String>,
    pub surface_map: Option<String>,
    /// Linear RGB.
    pub color: [f32; 3],
    pub tile: f32,
    pub cover: f32,
    pub patch: f32,
    /// It lies like dust and sand: only where the surface faces up.
    pub lies: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Material {
    pub kind: MaterialKind,
    /// Linear RGB.
    pub color: [f32; 3],
    pub opacity: f32,
    pub metalness: f32,
    pub roughness: f32,
    /// Linear RGB, scaled by `emissive_intensity`.
    pub emissive: [f32; 3],
    pub emissive_intensity: f32,
    pub transmission: f32,
    pub ior: f32,
    pub flat_shading: bool,
    pub side: Side,
    /// An image the renderer resolves like a sprite texture; sampled with repeat wrapping.
    pub map: Option<String>,
    #[serde(default)]
    pub normal_map: Option<NormalMap>,
    /// A picture whose green scales `roughness` and blue scales `metalness` (glTF's `metallicRoughnessTexture`).
    #[serde(default)]
    pub surface_map: Option<String>,
    /// How much of the light from all around the red of `surface_map` takes away, 0 none (glTF's `occlusionTexture`).
    #[serde(default)]
    pub occlusion: f32,
    /// Lays the pictures by size instead of by the mesh's UVs.
    #[serde(default)]
    pub lay: Option<Lay>,
    /// A second material lying over this one in patches; it needs `lay`.
    #[serde(default)]
    pub over: Option<Over>,
    /// The WGSL of a [`MaterialKind::Shader`] surface.
    #[serde(default)]
    pub shader: Option<SurfaceShader>,
    /// Whether a [`MaterialKind::Shader`] surface fades into the scene's fog (three's `material.fog`).
    #[serde(default = "in_the_fog")]
    pub fog: bool,
    /// How much of the opaque scene a [`MaterialKind::Standard`] surface mirrors where the view shows it, 0 none.
    #[serde(default)]
    pub mirrors: f32,
    /// How far red light travels inside a [`MaterialKind::Standard`] surface before it comes out again, in world units;
    /// green and blue get less far. 0 is a surface that light does not enter.
    #[serde(default)]
    pub skin: f32,
    /// How rough the strands of a [`MaterialKind::Standard`] surface of hair are, up to 1: the rougher, the wider their
    /// shine. They run along v of its texture coordinates. 0 is a surface that is not hair.
    #[serde(default)]
    pub hair: f32,
    /// Where its picture covers less than this, up to 1, nothing is drawn and no shadow falls (glTF's `alphaCutoff`).
    /// 0 cuts nothing out.
    #[serde(default)]
    pub alpha_test: f32,
    /// What a model calls it.
    #[serde(default)]
    pub name: Option<String>,
}

fn in_the_fog() -> bool {
    true
}

impl Default for Material {
    fn default() -> Self {
        Self {
            kind: MaterialKind::Standard,
            color: [1.0, 1.0, 1.0],
            opacity: 1.0,
            metalness: 0.0,
            roughness: 1.0,
            emissive: [0.0, 0.0, 0.0],
            emissive_intensity: 1.0,
            transmission: 0.0,
            ior: 1.5,
            flat_shading: false,
            side: Side::Front,
            map: None,
            normal_map: None,
            surface_map: None,
            occlusion: 0.0,
            lay: None,
            over: None,
            shader: None,
            fog: true,
            mirrors: 0.0,
            skin: 0.0,
            hair: 0.0,
            alpha_test: 0.0,
            name: None,
        }
    }
}

impl Material {
    pub fn is_transparent(&self) -> bool {
        self.opacity < 1.0
            || matches!(self.kind, MaterialKind::Flat(_))
            || self
                .shader
                .as_ref()
                .is_some_and(|s| s.blend != ShaderBlend::Opaque)
    }
}

/// sRGB-encoded channel (0..1) to linear.
pub fn srgb_to_linear(channel: f32) -> f32 {
    if channel <= 0.04045 {
        channel / 12.92
    } else {
        ((channel + 0.055) / 1.055).powf(2.4)
    }
}

pub fn srgb_to_linear_rgb(rgb: [f32; 3]) -> [f32; 3] {
    rgb.map(srgb_to_linear)
}
