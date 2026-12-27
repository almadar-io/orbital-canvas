//! `draw-scene3d`: a lit 3D scene drawn into one rect of a 2D canvas. The scene is mapped by the 3D canvas's own
//! mapper, painted into a render target (a [`DrawCommand::Target`]) sized to the rect, and shown by a sprite over
//! the rect, so it keeps its place in the paint order and moves with the page like any unpinned command.

use super::*;
use crate::canvas_scene3d::{scene_from_canvas_node_live, HeldMeshes, HeldScene, SceneTheme, StillMeshes};
use orbital_canvas_base::scene3d::ScenePicker;
use std::sync::{Arc, Mutex};

/// Texture pixels per drawable pixel when the drawable declares no `pixelRatio`.
const DEFAULT_PIXEL_RATIO: f64 = 2.0;

/// The scene clock wraps so a shader material's `f32` seconds keep their precision on the epoch clock.
const SHADER_CLOCK_PERIOD_MS: f64 = 1_000_000.0;

/// What the still drawables of each embedded 3D scene drew, by the scene's id: a memory of the walk, never its output.
#[derive(Debug, Clone, Default)]
pub(super) struct HeldScenes {
    kept: Arc<Mutex<std::collections::HashMap<String, Arc<Mutex<HeldMeshes>>>>>,
    /// The asset and font generations the scenes are mapped under.
    generations: (u64, u64),
}

impl PartialEq for HeldScenes {
    fn eq(&self, _: &Self) -> bool {
        true
    }
}

impl HeldScenes {
    fn scenes(&self) -> std::sync::MutexGuard<'_, std::collections::HashMap<String, Arc<Mutex<HeldMeshes>>>> {
        self.kept.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// The same memory, for a mapping under `generations`.
    pub(super) fn under(&self, generations: (u64, u64)) -> Self {
        Self { kept: Arc::clone(&self.kept), generations }
    }

    fn of(&self, id: &str) -> Arc<Mutex<HeldMeshes>> {
        Arc::clone(self.scenes().entry(id.to_string()).or_default())
    }

    /// Lets go of every scene that `shown`, the page's drawables, no longer holds at any depth of their groups.
    pub(super) fn keep<'a>(&self, shown: impl Iterator<Item = &'a Value>) {
        let mut scenes = self.scenes();
        if scenes.is_empty() {
            return;
        }
        let mut ids = std::collections::HashSet::new();
        shown.for_each(|node| scene_ids(node, &mut ids));
        scenes.retain(|id, _| ids.contains(id.as_str()));
    }

    /// Drawables of the kept scenes the last mapping drew from what is kept (observability).
    pub(super) fn reused(&self) -> usize {
        self.scenes().values().map(|scene| scene.lock().unwrap_or_else(std::sync::PoisonError::into_inner).reused).sum()
    }
}

fn scene_ids<'a>(node: &'a Value, ids: &mut std::collections::HashSet<&'a str>) {
    match node.get("type").and_then(Value::as_str) {
        Some("draw-scene3d") => ids.extend(node.get("id").and_then(Value::as_str)),
        Some("draw-group") => node
            .get("items")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
            .for_each(|item| scene_ids(item, ids)),
        _ => {}
    }
}

pub(super) fn paint_scene3d_gathering(
    node: &Value,
    projector: &Projector,
    to_screen: &dyn Fn(f32, f32) -> (f32, f32),
    zoom: f32,
    epoch_now_ms: f64,
    gathered: &mut Gathered,
    out: &mut Vec<DrawCommand>,
) -> Result<(), CanvasSceneError> {
    let start = out.len();
    let picker = paint_scene3d(
        node,
        projector,
        to_screen,
        zoom,
        epoch_now_ms,
        gathered,
        out,
    )?;
    let Some(picker) = picker.filter(|_| out.len() > start) else {
        return Ok(());
    };
    if node.get("id").and_then(Value::as_str).is_none() {
        gathered.scene3d_count += 1;
    }
    if let Some(id) = hit_id(node) {
        let placed = out[start..].iter().find_map(|command| match command {
            DrawCommand::Sprite { dst, rotation, .. } => Some((*dst, *rotation)),
            _ => None,
        });
        if let Some((rect, rotation)) = placed {
            gathered.regions.push(Region {
                hit_text: hit_text(node),
                origin: None,
                picker: Some(picker),
                id: id.to_string(),
                rect,
                rotation,
                wheel: takes_wheel(node),
                zoom_wheel: takes_zoom_wheel(node),
                fixed: false,
                drag: takes_drag(node),
            });
        }
    }
    Ok(())
}

/// A scene's `glide { ms, ids, camera, lights }`: the host moves what it names (`orbital_canvas_base::spring`), so the
/// mapper only refuses one that cannot be followed.
fn check_glide(glide: &Value) -> Result<(), CanvasSceneError> {
    let fields = glide
        .as_object()
        .ok_or_else(|| invalid("scene.glide", "an object: ms, ids, camera and lights"))?;
    for (key, value) in fields {
        let (field, ok, wants) = match key.as_str() {
            "ms" => (
                "scene.glide.ms",
                value.as_f64().is_some_and(|ms| ms.is_finite() && ms >= 0.0),
                "milliseconds, zero or more",
            ),
            "ids" => (
                "scene.glide.ids",
                value
                    .as_array()
                    .is_some_and(|ids| ids.iter().all(Value::is_string)),
                "the ids of the scene's drawables that glide",
            ),
            "camera" => ("scene.glide.camera", value.is_boolean(), "true or false"),
            "lights" => ("scene.glide.lights", value.is_boolean(), "true or false"),
            _ => return Err(invalid("scene.glide", "takes ms, ids, camera and lights")),
        };
        if !ok {
            return Err(invalid(field, wants));
        }
    }
    if !fields.contains_key("ms") {
        return Err(invalid(
            "scene.glide.ms",
            "how long a glide takes, in milliseconds",
        ));
    }
    Ok(())
}

fn paint_scene3d(
    node: &Value,
    projector: &Projector,
    to_screen: &dyn Fn(f32, f32) -> (f32, f32),
    zoom: f32,
    epoch_now_ms: f64,
    gathered: &mut Gathered,
    out: &mut Vec<DrawCommand>,
) -> Result<Option<Arc<ScenePicker>>, CanvasSceneError> {
    let Some(position) = node.get("position").and_then(parse_scene_pos) else {
        gap_once("scene3d-position", "draw-scene3d without position");
        return Ok(None);
    };
    for key in ["width", "height"] {
        if !node
            .get(key)
            .and_then(Value::as_f64)
            .is_some_and(|v| v.is_finite() && v > 0.0)
        {
            return Err(invalid(key, "a 3D scene needs its own size above zero"));
        }
    }
    let Some(Value::Object(scene)) = node.get("scene") else {
        return Err(invalid(
            "scene",
            "a 3D scene: drawables, lighting, camera and backgroundColor, as a 3D canvas reads them",
        ));
    };
    let ratio = match node.get("pixelRatio").filter(|r| !r.is_null()) {
        None => DEFAULT_PIXEL_RATIO,
        Some(r) => r
            .as_f64()
            .filter(|r| r.is_finite() && *r > 0.0)
            .ok_or_else(|| invalid("pixelRatio", "a number above zero"))?,
    };

    let animation = node
        .get("animation")
        .filter(|a| orbital_canvas_base::animate::plays_at(a, epoch_now_ms));
    let track = |key: &str| {
        animation
            .and_then(|a| orbital_canvas_base::animate::drawable_track(a, epoch_now_ms, key))
            .and_then(|value| value.as_f64())
            .map(|value| value as f32)
    };

    let rest = sprite_dst(node, position, projector, to_screen, zoom, Rect::default());
    let (zero_x, zero_y) = to_screen(0.0, 0.0);
    let tw = projector.tile_width;
    let shift_x = track("offsetX").map_or(0.0, |x| to_screen(x * tw, 0.0).0 - zero_x);
    let shift_y = track("offsetY").map_or(0.0, |y| to_screen(0.0, y * tw).1 - zero_y);
    let scale = track("scale").unwrap_or(1.0);
    let (w, h) = (rest.w * scale, rest.h * scale);
    let dst = Rect {
        x: rest.x + rest.w / 2.0 - w / 2.0 + shift_x,
        y: rest.y + rest.h / 2.0 - h / 2.0 + shift_y,
        w,
        h,
    };

    let mut canvas = scene.clone();
    if let Some(glide) = canvas.remove("glide").filter(|glide| !glide.is_null()) {
        check_glide(&glide)?;
    }
    canvas
        .entry("mode")
        .or_insert_with(|| Value::String("3d".into()));
    canvas.entry("showGrid").or_insert(Value::Bool(false));
    let canvas = Value::Object(canvas);
    let id = match node.get("id").and_then(Value::as_str) {
        Some(id) => format!("scene3d:{id}"),
        None => format!("scene3d:#{}", gathered.scene3d_count),
    };
    let mut recipe = LiveScene3d {
        id: id.clone(),
        canvas,
        width: rest.w,
        height: rest.h,
        still: Arc::new(Mutex::new(StillMeshes::holding(HeldScene {
            parts: Arc::clone(&gathered.materials),
            theme: gathered.theme.clone(),
            generations: gathered.held_scenes.generations,
            // an unnamed scene keeps nothing between mappings: only its place in the page tells it from another
            meshes: node.get("id").and_then(Value::as_str).map(|id| gathered.held_scenes.of(id)).unwrap_or_default(),
        }))),
        picker: None,
    };
    let scene3d = recipe.scene_at(epoch_now_ms)?;
    let picker = Arc::new(ScenePicker::new(&scene3d));
    recipe.picker = Some(Arc::clone(&picker));
    if node.get("scene").is_some_and(scene_moves) {
        gathered.live_scenes3d.push(recipe);
    }
    let pixels = |extent: f32| ((f64::from(extent) * ratio).ceil() as u32).max(1);
    out.push(DrawCommand::Target {
        id: id.clone(),
        width: pixels(rest.w),
        height: pixels(rest.h),
        live: false,
        commands: vec![DrawCommand::Scene3D {
            scene: Box::new(scene3d),
        }]
        .into(),
        content: None,
    });
    out.push(DrawCommand::Sprite {
        texture: format!("{}{id}", orbital_canvas_base::targets::TARGET_PREFIX),
        src: Rect::default(),
        dst,
        rotation: get_f32(node, "rotation", 0.0) + track("rotateZ").unwrap_or(0.0),
        opacity: get_f32(node, "opacity", 1.0) * track("opacity").unwrap_or(1.0),
        flip_x: false,
        flip_y: false,
        tint: None,
    });
    Ok(Some(picker))
}

/// Whether a drawable's `scene` plays by itself: a mesh or group `animation`, a shader material, an fx layer, or
/// memory that a program fills.
pub(super) fn scene_moves(scene: &Value) -> bool {
    crate::canvas_scene3d::drawable_moves(scene) || crate::canvas_scene3d::program_moves(scene)
}

/// What rebuilds one embedded 3D scene at another clock: the prepared scene node the 3D mapper reads and the rect
/// it is laid out in. A host re-maps just this for a frame, never the page around it.
#[derive(Debug, Clone)]
pub struct LiveScene3d {
    /// The id of the [`DrawCommand::Target`] holding the scene.
    pub id: String,
    canvas: Value,
    width: f32,
    height: f32,
    /// The still drawables' meshes, mapped on the first frame and shared by every later one.
    still: Arc<Mutex<StillMeshes>>,
    /// What the page picks this scene with, aimed at each frame's camera.
    picker: Option<Arc<ScenePicker>>,
}

impl PartialEq for LiveScene3d {
    fn eq(&self, other: &Self) -> bool {
        self.id == other.id
            && self.canvas == other.canvas
            && self.width == other.width
            && self.height == other.height
    }
}

impl LiveScene3d {
    /// The id the page gave the scene.
    pub fn scene_id(&self) -> &str {
        self.id.strip_prefix("scene3d:").unwrap_or(&self.id)
    }

    /// The camera the next frame is drawn from, as the scene declares one.
    pub fn camera_mut(&mut self) -> Option<&mut Value> {
        self.canvas.get_mut("camera")
    }

    /// The scene as it draws at an epoch paint clock; zero is the rest pose.
    pub fn scene_at(
        &self,
        epoch_now_ms: f64,
    ) -> Result<orbital_canvas_base::scene3d::Scene3D, CanvasSceneError> {
        let theme = SceneTheme::default();
        let clock = (epoch_now_ms > 0.0).then_some(epoch_now_ms);
        let mut still = self
            .still
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut scene3d = scene_from_canvas_node_live(
            &self.canvas,
            self.width,
            self.height,
            &theme,
            clock,
            &mut still,
        )?;
        if scene3d.time != 0.0 {
            scene3d.time = (epoch_now_ms.rem_euclid(SHADER_CLOCK_PERIOD_MS) / 1000.0) as f32;
        }
        if let Some(picker) = &self.picker {
            picker.aim(scene3d.camera);
        }
        Ok(scene3d)
    }
}
