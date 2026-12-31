//! `canvas` with `mode: "3d"` → [`Scene3D`]: the scene the three.js host (`Canvas3DHost`, `Drawable3D`, `DrawMesh3D`,
//! `Lighting3D`) builds today, rebuilt as a retained scene. Anything the pattern declares that this slice does not draw
//! is a typed error naming the field, never a silent drop.

use crate::error::CanvasSceneError;
use crate::game_canvas_2d::to_drawable_nodes;
use crate::skinned_mesh_2d;
use glam::{DMat4, DVec3, Mat4};
use orbital_canvas_base::color::parse_css_color;
use orbital_canvas_base::packet::DrawCommand;
use orbital_canvas_base::path_data::parse_path_data;
use orbital_canvas_base::projector::{Projection as Layout2D, Projector, TILE_WIDTH};
use orbital_canvas_base::scene3d::animation::{
    self, AnimatedState, Animation, AnimationError, MATERIAL_TRACKS,
};
use orbital_canvas_base::scene3d::geometry;
use orbital_canvas_base::scene3d::model::{
    srgb_to_linear, srgb_to_linear_rgb, AmbientLight, BoneSource, Bounce, Camera, CopyRows, CopySource, DirectionalLight, EnvironmentKind,
    Flat, Fog, Grid, HemisphereLight, Lay, Lights, Material, MaterialKind, MeshData, MeshInstance, NormalMap, Over, PointLight,
    PointShadow, Projection, Scene3D, ShaderBlend, ShadowSettings, Side, Sky, SurfaceShader, ToneMapping,
};
use orbital_canvas_base::scene3d::model::{CellId, Interaction};
use orbital_canvas_base::scene3d::skin;
use orbital_canvas_base::scene3d::tessellate::{self, Subpath};
use orbital_canvas_base::skinning_2d::{self, BoneDef, Pose, SkinMesh};
use orbital_canvas_base::transform::Xf;
use orbital_canvas_paint::asset;
use orbital_canvas_paint::atlas;
use orbital_canvas_paint::scene3d::gltf::{model_state, ModelState, Play};
use orbital_canvas_paint::scene3d::label::{label, LabelStyle};
use serde_json::{Map, Value};
use std::collections::HashMap;
use std::f64::consts::FRAC_PI_2;

type Fields = Map<String, Value>;

const STEP_PARITY: u8 = 4;

/// The theme's scene axis as `canvasTheme.ts` resolves it from CSS variables. [`Default`] holds that resolver's
/// fallbacks, which is what the three host draws under a theme that declares none of these variables.
#[derive(Debug, Clone, PartialEq, serde::Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct SceneTheme {
    /// `--surface-diagram`; `None` is transparent.
    pub ground: Option<String>,
    /// `--light-ambient`.
    pub ambient: f32,
    /// `--light-key`.
    pub key: f32,
    /// `--light-key-color`.
    pub key_color: String,
    /// `--material-roughness`, for standard/physical meshes that leave it unset.
    pub roughness: f32,
    /// `--material-metalness`, likewise.
    pub metalness: f32,
    /// `--material-flat` >= 1.
    pub flat: bool,
    /// `--material-outline`; above zero gives every mesh an outline.
    pub outline: f32,
    /// The diagram tones (`grid`, `axis`, `ink`, `series-N`, …) as CSS colors; a tone the theme leaves out draws
    /// white, which is what three keeps when the web host hands it `currentColor`.
    pub tones: std::collections::BTreeMap<String, String>,
}

impl Default for SceneTheme {
    fn default() -> Self {
        Self {
            ground: None,
            ambient: 0.55,
            key: 1.0,
            key_color: "#ffffff".into(),
            roughness: 0.6,
            metalness: 0.0,
            flat: false,
            outline: 0.0,
            tones: std::collections::BTreeMap::new(),
        }
    }
}

impl SceneTheme {
    /// The scene theme in a host's `canvasTheme`: its `ground` (`transparent` is none), its `tones` (one left at
    /// `currentColor` is unset) and its `scene` axis; an axis field the canvas theme does not carry keeps the
    /// resolver's fallback, as the web resolver keeps it for an undeclared CSS variable.
    pub fn from_canvas_theme(theme: &Value) -> Result<Self, CanvasSceneError> {
        let path = "canvasTheme";
        let fields = theme
            .as_object()
            .ok_or_else(|| bad(path, "must be the resolved canvas theme"))?;
        let mut out = SceneTheme::default();
        if let Some(ground) = opt_str(fields, "ground", path)? {
            out.ground = (ground != "transparent").then(|| ground.to_owned());
        }
        if let Some(tones) = opt_object(fields, "tones", path)? {
            for (tone, css) in tones {
                let css = css
                    .as_str()
                    .ok_or_else(|| bad(&join(&join(path, "tones"), tone), "must be a CSS color"))?;
                if css != "currentColor" {
                    out.tones.insert(tone.clone(), css.to_owned());
                }
            }
        }
        if let Some(scene) = opt_object(fields, "scene", path)? {
            let at = join(path, "scene");
            let num = |k: &str| opt_number(scene, k, &at);
            out.ambient = num("ambient")?.map_or(out.ambient, |v| v as f32);
            out.key = num("key")?.map_or(out.key, |v| v as f32);
            out.roughness = num("roughness")?.map_or(out.roughness, |v| v as f32);
            out.metalness = num("metalness")?.map_or(out.metalness, |v| v as f32);
            out.outline = num("outline")?.map_or(out.outline, |v| v as f32);
            if let Some(color) = opt_str(scene, "keyColor", &at)? {
                out.key_color = color.to_owned();
            }
            if let Some(flat) = present(scene, "flat") {
                out.flat = flat
                    .as_bool()
                    .ok_or_else(|| bad(&join(&at, "flat"), "must be a boolean"))?;
            }
        }
        Ok(out)
    }
}

pub fn scene_from_canvas_node(
    node: &Value,
    width: f32,
    height: f32,
) -> Result<Scene3D, CanvasSceneError> {
    scene_from_canvas_node_themed(node, width, height, &SceneTheme::default())
}

/// The scene at rest: every declared `animation` is left unapplied, as the three host draws before its first frame
/// and under reduced motion. [`Scene3D::animated`] still reports it, so a host that plays motion maps with
/// [`scene_from_canvas_node_at`] instead.
pub fn scene_from_canvas_node_themed(
    node: &Value,
    width: f32,
    height: f32,
    theme: &SceneTheme,
) -> Result<Scene3D, CanvasSceneError> {
    compose(node, width, height, theme, None, None)
}

/// The scene with every `animation` sampled at `elapsed_ms` on the canvas clock: the three host's
/// `clock.elapsedTime`, one clock per canvas that starts at its first frame and is never reset when the drawables
/// change, so every mesh and group shares the phase whenever it mounted.
pub fn scene_from_canvas_node_at(
    node: &Value,
    width: f32,
    height: f32,
    theme: &SceneTheme,
    elapsed_ms: f64,
) -> Result<Scene3D, CanvasSceneError> {
    if !(elapsed_ms.is_finite() && elapsed_ms >= 0.0) {
        return Err(bad(
            "elapsedMs",
            format!("{elapsed_ms} is not a time on the canvas clock (finite, at least zero)"),
        ));
    }
    compose(node, width, height, theme, Some(elapsed_ms), None)
}

/// [`scene_from_canvas_node_at`] with the page's wall clock as well: `epoch_ms` is the three host's
/// `performance.timeOrigin + performance.now()`, the clock sprite sheets play on.
pub fn scene_from_canvas_node_at_epoch(
    node: &Value,
    width: f32,
    height: f32,
    theme: &SceneTheme,
    elapsed_ms: f64,
    epoch_ms: f64,
) -> Result<Scene3D, CanvasSceneError> {
    for (field, ms) in [("elapsedMs", elapsed_ms), ("epochMs", epoch_ms)] {
        if !(ms.is_finite() && ms >= 0.0) {
            return Err(bad(
                field,
                format!("{ms} is not a time on the canvas clock (finite, at least zero)"),
            ));
        }
    }
    compose(node, width, height, theme, Some(elapsed_ms), Some(epoch_ms))
}

/// The meshes of a live scene's still top-level drawables, by their index: kept across the frames of one scene node,
/// so a frame walks only what moves. A drawable is kept when nothing in it plays by itself and walking it left no
/// bone or skin for a later drawable to read.
#[derive(Debug, Default)]
pub struct StillMeshes {
    meshes: HashMap<usize, Vec<MeshInstance>>,
    /// The scene's top-level drawables as the mapper reads them, prepared once.
    nodes: Option<std::sync::Arc<Vec<Listed>>>,
    held: HeldScene,
}

impl StillMeshes {
    /// Nothing kept yet, for a scene that names held drawables.
    pub fn holding(held: HeldScene) -> Self {
        Self { held, ..Self::default() }
    }

    /// How many top-level drawables are kept.
    pub fn len(&self) -> usize {
        self.meshes.len()
    }

    /// Whether none is kept.
    pub fn is_empty(&self) -> bool {
        self.meshes.is_empty()
    }
}

/// Whether a program moves something in a scene: the scene stays as declared, so its meshes are kept, but what it shows
/// follows the clock.
pub fn program_moves(value: &Value) -> bool {
    match value {
        Value::Array(items) => items.iter().any(program_moves),
        Value::Object(fields) => {
            ["bones", "copies", "points"].iter().any(|key| fields.get(*key).is_some_and(|v| v.get("buffer").is_some()))
                || fields.values().any(program_moves)
        }
        _ => false,
    }
}

/// Whether a drawable plays by itself: a mesh or group `animation`, an emitter, or a shader material whose WGSL reads
/// the clock.
pub fn drawable_moves(value: &Value) -> bool {
    match value {
        Value::Array(items) => items.iter().any(drawable_moves),
        Value::Object(fields) => {
            fields.get("animation").is_some_and(Value::is_object)
                || (fields
                    .get("animation")
                    .and_then(Value::as_str)
                    .is_some_and(|clip| !clip.is_empty())
                    && fields.get("clockMs").is_none())
                || (fields.get("kind").and_then(Value::as_str) == Some("shader")
                    && fields
                        .get("wgsl")
                        .and_then(Value::as_str)
                        .is_none_or(orbital_canvas_base::shaders::reads_clock))
                || fields.get("type").and_then(Value::as_str) == Some("draw-emitter")
                || fields.values().any(drawable_moves)
        }
        _ => false,
    }
}

/// The scene as [`scene_from_canvas_node_at_epoch`] draws it at `epoch_ms` (or at rest, as
/// [`scene_from_canvas_node_themed`] does, when `None`), reusing and filling `still` for one unchanged `node`.
pub fn scene_from_canvas_node_live(
    node: &Value,
    width: f32,
    height: f32,
    theme: &SceneTheme,
    epoch_ms: Option<f64>,
    still: &mut StillMeshes,
) -> Result<Scene3D, CanvasSceneError> {
    if let Some(ms) = epoch_ms.filter(|ms| !(ms.is_finite() && *ms >= 0.0)) {
        return Err(bad(
            "epochMs",
            format!("{ms} is not a time on the canvas clock (finite, at least zero)"),
        ));
    }
    compose_kept(
        node,
        width,
        height,
        theme,
        Clocks {
            elapsed_ms: epoch_ms,
            epoch_ms,
        },
        None,
        Some(still),
    )
}

fn compose(
    node: &Value,
    width: f32,
    height: f32,
    theme: &SceneTheme,
    elapsed_ms: Option<f64>,
    epoch_ms: Option<f64>,
) -> Result<Scene3D, CanvasSceneError> {
    compose_with(node, width, height, theme, elapsed_ms, epoch_ms, None)
}

pub use orbital_canvas_base::scene3d::view::DragPreview;

/// [`scene_from_canvas_node_at_epoch`] with an edit-mode drag preview.
pub fn scene_from_canvas_node_with_preview(
    node: &Value,
    width: f32,
    height: f32,
    theme: &SceneTheme,
    elapsed_ms: Option<f64>,
    epoch_ms: Option<f64>,
    preview: Option<&DragPreview>,
) -> Result<Scene3D, CanvasSceneError> {
    compose_with(node, width, height, theme, elapsed_ms, epoch_ms, preview)
}

fn compose_with(
    node: &Value,
    width: f32,
    height: f32,
    theme: &SceneTheme,
    elapsed_ms: Option<f64>,
    epoch_ms: Option<f64>,
    preview: Option<&DragPreview>,
) -> Result<Scene3D, CanvasSceneError> {
    let clocks = Clocks { elapsed_ms, epoch_ms };
    compose_kept(node, width, height, theme, clocks, preview, None)
}

/// The clocks a scene is composed at: the canvas's own and the page's wall clock.
#[derive(Clone, Copy)]
struct Clocks {
    elapsed_ms: Option<f64>,
    epoch_ms: Option<f64>,
}

fn compose_kept(
    node: &Value,
    width: f32,
    height: f32,
    theme: &SceneTheme,
    clocks: Clocks,
    preview: Option<&DragPreview>,
    mut still: Option<&mut StillMeshes>,
) -> Result<Scene3D, CanvasSceneError> {
    let Clocks { elapsed_ms, epoch_ms } = clocks;
    let object = node.as_object().ok_or(CanvasSceneError::NotAnObject)?;
    let fields = object
        .get("props")
        .and_then(Value::as_object)
        .unwrap_or(object);
    let mode = present(fields, "mode").and_then(Value::as_str);
    if mode != Some("3d") {
        return Err(CanvasSceneError::UnsupportedMode(
            mode.unwrap_or("2d").to_owned(),
        ));
    }
    if !(width.is_finite() && height.is_finite() && width > 0.0 && height > 0.0) {
        return Err(bad(
            "viewport",
            format!("{width}x{height} is not a positive size"),
        ));
    }
    check_canvas_keys(fields)?;
    let props = crate::canvas3d_props::canvas_props_3d(node)?;

    let cell = match opt_number(fields, "pixelsPerUnit", "canvas")? {
        Some(ppu) if ppu > 0.0 => 1.0 / ppu,
        Some(ppu) => {
            return Err(bad(
                "canvas.pixelsPerUnit",
                format!("{ppu} must be above zero (the three host ignores it otherwise)"),
            ))
        }
        None => 1.0,
    };
    let show_grid = opt_bool(fields, "showGrid", "canvas")?.unwrap_or(true);
    let post_fields = opt_object(fields, "post", "canvas")?;
    let post = post_settings(post_fields, cell)?;
    let drawing = stage::drawing(post_fields)?;
    let environment = match opt_object(fields, "lighting", "canvas")? {
        Some(l) => stage::environment(l)?,
        None => None,
    };

    let held = still.as_deref().map(|s| s.held.clone()).unwrap_or_default();
    let mut held_meshes = held.meshes();
    let nodes = match still.as_deref().and_then(|s| s.nodes.clone()) {
        Some(kept) => kept,
        None => {
            let mut nodes = Vec::new();
            if let Some(drawables) = present(fields, "drawables") {
                if !drawables.is_array() {
                    return Err(bad("canvas.drawables", "must be an array"));
                }
                nodes = list_drawables(drawables, &held, &mut held_meshes)?;
            }
            if let Some(children) = present(fields, "children") {
                for (i, node) in drawable_nodes(children, "children")?
                    .into_iter()
                    .enumerate()
                {
                    nodes.push(Listed::own(format!("children[{i}]"), node));
                }
            }
            let nodes = std::sync::Arc::new(nodes);
            if let Some(s) = still.as_deref_mut() {
                s.nodes = Some(std::sync::Arc::clone(&nodes));
            }
            nodes
        }
    };

    let mut drawn_items = Vec::with_capacity(nodes.len());
    for listed in nodes.iter() {
        match listed.held.and_then(|at| held_meshes.entries.get(&at)) {
            Some(entry) => drawn_items.extend(entry.drawn.iter().cloned()),
            None => drawn_items.extend(models::drawn_items([(listed.path.as_str(), &*listed.node)])?),
        }
    }
    let drawn_bounds = scene_bounds(&drawn_items);
    let [min_x, max_x, min_z, max_z] = props.world_bounds([
        drawn_bounds.min_x,
        drawn_bounds.max_x,
        drawn_bounds.min_z,
        drawn_bounds.max_z,
    ]);
    let bounds = Bounds {
        min_x,
        max_x,
        min_z,
        max_z,
    };
    let drawn: Vec<[f64; 2]> = drawn_items.iter().map(|(pos, _)| [pos[0], pos[1]]).collect();
    let paint_nodes: std::borrow::Cow<[Listed]> = match preview {
        Some(p) => {
            let values: Vec<Value> = nodes.iter().map(|n| (*n.node).clone()).collect();
            let moved = crate::canvas3d_props::with_preview_position(&values, &p.id, p.x, p.y);
            std::borrow::Cow::Owned(
                nodes
                    .iter()
                    .zip(moved)
                    .map(|(listed, node)| Listed::own(listed.path.clone(), node))
                    .collect(),
            )
        }
        None => std::borrow::Cow::Borrowed(nodes.as_slice()),
    };
    let shadows = opt_bool(fields, "shadows", "canvas")?.unwrap_or(true);
    geometry_cache::with_cache(|cache| cache.begin_build());
    orbital_canvas_paint::scene3d::gltf::begin_build();
    // made before the walk: an emitter's particles face this camera
    let camera = camera(opt_object(fields, "camera", "canvas")?, &bounds, cell)?;
    let mut walk = Walk {
        theme,
        meshes: Vec::new(),
        pick_id: None,
        elapsed_ms,
        epoch_ms,
        animated: false,
        scopes: vec![HashMap::new()],
        scope: 0,
        skins: Vec::new(),
        facing: facing(&camera),
    };
    let place = Placement {
        cell,
        off_x: -bounds.min_x * cell,
        off_z: -bounds.min_z * cell,
    };
    held_meshes.drawn_in(HeldContext {
        cell,
        off_x: place.off_x,
        off_z: place.off_z,
        unit_scale: props.unit_scale,
        fog_of_war: props.fog_of_war.clone(),
        generations: held.generations,
    });
    let mut reused = 0;
    for (index, Listed { path, node, held }) in paint_nodes.iter().enumerate() {
        let node: &Value = node;
        let held = held.and_then(|at| held_meshes.entries.get_mut(&at));
        if let Some(HeldMesh { meshes: Some(kept), assets, .. }) = &held {
            walk.meshes.extend(kept.iter().cloned());
            asset::note_asked(assets);
            reused += 1;
            continue;
        }
        if let Some(kept) = still.as_deref().and_then(|s| s.meshes.get(&index)) {
            walk.meshes.extend(kept.iter().cloned());
            continue;
        }
        let left = (walk.scopes.len(), walk.scopes[0].len(), walk.skins.len());
        let fields_of = node.as_object();
        let has_id = fields_of
            .and_then(|f| f.get("id"))
            .and_then(Value::as_str)
            .is_some();
        let pos = fields_of
            .and_then(|f| present(f, "position"))
            .map(|p| scene_pos(p, path))
            .transpose()?;
        let parent = match pos {
            Some(pos) => props.unit_transform(has_id, place.world(pos)),
            None => DMat4::IDENTITY,
        };
        let first = walk.meshes.len();
        let (walked, assets) = asset::record_asked(|| walk.drawable(node, path, parent, place, 1.0));
        walked?;
        if let (Some(fog), Some(pos)) = (&props.fog_of_war, pos) {
            if fog.fogged(pos[0], pos[1]) {
                crate::canvas3d_props::shade_fogged(&mut walk.meshes[first..]);
            }
        }
        let unchanged = left == (walk.scopes.len(), walk.scopes[0].len(), walk.skins.len());
        if let Some(entry) = held {
            if unchanged {
                entry.meshes = Some(walk.meshes[first..].to_vec());
                entry.assets = assets;
            }
        } else if let Some(kept) = still.as_deref_mut() {
            if unchanged && !drawable_moves(node) {
                kept.meshes.insert(index, walk.meshes[first..].to_vec());
            }
        }
    }
    walk.bind_skins()?;

    let (lights, tone_mapping) = lights(
        opt_object(fields, "lighting", "canvas")?,
        shadows,
        theme,
        place,
    )?;
    let fog = fog(opt_object(fields, "fog", "canvas")?, cell)?;
    let sky = sky(opt_object(fields, "background", "canvas")?)?;
    if sky.is_some() {
        for (other, set) in [
            ("canvas.backgroundColor", present(fields, "backgroundColor").is_some()),
            ("canvas.backgroundImage", props.background_image.is_some()),
        ] {
            if set {
                return Err(bad(other, "`background` already paints behind the scene"));
            }
        }
    }
    // a backdrop image paints behind the scene in the 2D layer, so the scene itself clears to transparent
    let background = match (&props.background_image, present(fields, "backgroundColor")) {
        (Some(_), _) => [0.0; 4],
        (None, Some(value)) => rgba(value, "canvas.backgroundColor")?,
        (None, None) => match &theme.ground {
            Some(ground) => rgba(&Value::String(ground.clone()), "theme --surface-diagram")?,
            None => [0.0; 4],
        },
    };
    let grid = if show_grid {
        Some(grid(&bounds, cell, theme)?)
    } else {
        None
    };
    held_meshes.reused = reused;
    let mut interaction = interaction(fields, &drawn_items, &bounds, cell)?;
    interaction.max_x = bounds.max_x as f32;
    interaction.max_z = bounds.max_z as f32;
    interaction.drawn = drawn;
    interaction.editable = props.edit.is_some();
    interaction.follow_from = follow_start(opt_object(fields, "camera", "canvas")?, &bounds, cell)?;
    let mut meshes = walk.meshes;
    if let Some(selected) = props.edit.as_ref().and_then(|e| e.selected.as_deref()) {
        let at = match preview.filter(|p| p.id == selected) {
            Some(p) => Some([p.x as f64, p.y as f64, 0.0]),
            None => drawn_items.iter().find(|(_, item)| item.as_deref() == Some(selected)).map(|(pos, _)| *pos),
        };
        if let Some(at) = at {
            let color = match theme.tones.get("highlight") {
                Some(css) => rgb(&Value::String(css.clone()), "theme tone highlight")?,
                None => [1.0, 1.0, 1.0],
            };
            meshes.push(crate::canvas3d_props::selection_ring(
                &interaction,
                at,
                color,
            )?);
        }
    }
    // only a shader material reads the clock: a scene without one that does is the same scene at every instant
    let time = if meshes.iter().any(|m| m.material.reads_clock()) {
        elapsed_ms.map_or(0.0, |ms| (ms / 1000.0) as f32)
    } else {
        0.0
    };
    Ok(Scene3D {
        camera,
        background,
        lights,
        shadows,
        tone_mapping,
        meshes,
        grid,
        interaction,
        animated: walk.animated,
        environment,
        post,
        time,
        fog,
        sky,
        drawing,
    })
}

/// A following camera's first-frame pose (the host's CameraPose `follow`/`chase` framing, `[cx, d*0.5, cz+d]` turned by
/// `azimuth`), which GameCamera3D then eases toward the follow pose; `None` for a camera that does not follow.
fn follow_start(
    c: Option<&Fields>,
    b: &Bounds,
    cell: f64,
) -> Result<Option<[f32; 3]>, CanvasSceneError> {
    let Some(c) = c else { return Ok(None) };
    if !matches!(
        present(c, "mode").and_then(Value::as_str),
        Some("follow" | "chase")
    ) {
        return Ok(None);
    }
    let (span_x, span_z) = (b.max_x - b.min_x, b.max_z - b.min_z);
    let (cx, cz) = (span_x / 2.0 * cell, span_z / 2.0 * cell);
    let size = (span_x * cell).max(span_z * cell).max(4.0);
    let d = size
        / opt_number(c, "zoom", "canvas.camera")?
            .filter(|z| *z > 0.0)
            .unwrap_or(1.0);
    let (x, y, z) = (cx, d * 0.5, cz + d);
    let (x, z) = match opt_number(c, "azimuth", "canvas.camera")?.filter(|a| *a != 0.0) {
        Some(a) => {
            let (ox, oz) = (x - cx, z - cz);
            let (s, co) = a.sin_cos();
            (cx + ox * co - oz * s, cz + ox * s + oz * co)
        }
        None => (x, z),
    };
    Ok(Some([x as f32, y as f32, z as f32]))
}

fn check_canvas_keys(fields: &Fields) -> Result<(), CanvasSceneError> {
    for (key, value) in fields {
        let field = format!("canvas.{key}");
        match key.as_str() {
            "type" | "mode" | "drawables" | "children" | "camera" | "backgroundColor"
            | "pixelsPerUnit" | "showGrid" | "shadows" | "lighting" | "post" | "fog" | "background" => {}
            // Interaction and DOM-wrapper props: they change no pixel of the scene.
            "tileClickEvent" | "unitClickEvent" | "tileHoverEvent" | "tileLeaveEvent"
            | "featureClickEvent" | "keyMap" | "keyUpMap" | "gestureMap" | "selectedId"
            | "onSelect" | "onMove" | "selectEvent" | "moveEvent" | "className" | "enter"
            | "enterDelay" | "skeleton" | "aria-label" | "aria-labelledby" | "aria-describedby"
            | "aria-live" | "aria-current" | "aria-pressed" | "aria-expanded" | "aria-selected"
            | "aria-hidden" | "aria-busy" | "role" | "lang" | "dir" | "tabIndex" => {}
            // given their 3D meaning by canvas3d_props (owner ruling 2026-11-06), which validates them
            "isLoading" | "editable" | "showMinimap" | "showCoordinates" | "showTileInfo"
            | "fogOfWar" | "backgroundImage" | "worldWidth" | "worldHeight" | "unitScale" => {}
            "fit" => {
                if opt_bool(fields, key, "canvas")? == Some(true) {
                    return Err(bad(
                        &field,
                        "fits a 2D grid to the viewport; a 3D canvas frames with its camera",
                    ));
                }
            }
            "projection" | "tileWidth" => {
                if !value.is_null() {
                    return Err(bad(&field, "a 2D grid projection; a 3D canvas has none"));
                }
            }
            _ => return Err(bad(&field, "not a declared canvas prop")),
        }
    }
    Ok(())
}

mod fields;
mod flat;
mod geometry_cache;
mod held;
mod material;
mod particles;
mod models;
mod stage;
mod walk;
use self::fields::*;
use self::flat::*;
use self::held::*;
pub use self::held::{HeldMeshes, HeldScene};
use self::material::*;
use self::models::*;
use self::particles::*;
use self::stage::*;
use self::walk::*;

#[cfg(test)]
mod tests;
