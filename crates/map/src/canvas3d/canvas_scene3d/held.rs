//! The still drawables of a 3D scene that the canvas holds apart: each is read, themed and walked once, and what it drew
//! is drawn again in every later scene that names it, so a scene costs what changed in it and not all it shows.

use super::*;
use orbital_canvas_base::scene_doc::{HeldPart, HeldParts, HELD_DRAWABLE};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

/// What a scene's held drawables are read from, and the memory of what they drew.
#[derive(Debug, Clone, Default)]
pub struct HeldScene {
    pub parts: Arc<HeldParts>,
    /// The theme the held drawables are read under; the scene's other drawables were themed with their page.
    pub theme: Option<Arc<Value>>,
    /// The asset and font generations the scene is mapped under: a landed asset makes every kept drawable stale.
    pub generations: (u64, u64),
    pub meshes: Arc<Mutex<HeldMeshes>>,
}

impl HeldScene {
    pub(super) fn meshes(&self) -> MutexGuard<'_, HeldMeshes> {
        self.meshes.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

/// All a still drawable's meshes depend on besides the drawable itself.
#[derive(Debug, Clone, PartialEq)]
pub(super) struct HeldContext {
    pub(super) cell: f64,
    pub(super) off_x: f64,
    pub(super) off_z: f64,
    pub(super) unit_scale: f64,
    pub(super) fog_of_war: Option<crate::canvas3d_props::FogOfWar>,
    pub(super) generations: (u64, u64),
}

/// One held drawable as the mapper reads it, and what walking it gave.
#[derive(Debug)]
pub(super) struct HeldMesh {
    /// Kept, so its allocation names no other drawable meanwhile.
    _source: Arc<Value>,
    node: Arc<Value>,
    pub(super) drawn: Vec<DrawnItem>,
    /// `None` until it is walked, and for good when a later drawable reads a bone or skin it leaves.
    pub(super) meshes: Option<Vec<MeshInstance>>,
    /// The assets it asked for, asked for again wherever it is drawn again.
    pub(super) assets: Vec<String>,
}

/// The held drawables of one 3D scene, by the allocation of each.
#[derive(Debug, Default)]
pub struct HeldMeshes {
    theme: Option<Arc<Value>>,
    context: Option<HeldContext>,
    pub(super) entries: HashMap<usize, HeldMesh>,
    /// Drawables of the last scene drawn from what is kept (observability).
    pub reused: usize,
}

impl HeldMeshes {
    /// How many drawables are kept with what they drew.
    pub fn len(&self) -> usize {
        self.entries.values().filter(|e| e.meshes.is_some()).count()
    }

    /// Whether none is kept.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Forget what was drawn in another context than `context`.
    pub(super) fn drawn_in(&mut self, context: HeldContext) {
        self.reused = 0;
        if self.context.as_ref() != Some(&context) {
            self.entries.values_mut().for_each(|e| e.meshes = None);
            self.context = Some(context);
        }
    }
}

/// A top-level drawable of a scene as the mapper reads it.
#[derive(Debug, Clone)]
pub(super) struct Listed {
    pub(super) path: String,
    pub(super) node: Arc<Value>,
    /// Its entry in the scene's [`HeldMeshes`], when it is held.
    pub(super) held: Option<usize>,
}

impl Listed {
    pub(super) fn own(path: String, node: Value) -> Self {
        Self { path, node: Arc::new(node), held: None }
    }
}

/// The scene's `drawables` in order, each reference read from `held`; entries this list does not name are let go.
pub(super) fn list_drawables(
    drawables: &Value,
    held: &HeldScene,
    kept: &mut HeldMeshes,
) -> Result<Vec<Listed>, CanvasSceneError> {
    let items = drawables.as_array().map(Vec::as_slice).unwrap_or_default();
    let same_theme = match (&kept.theme, &held.theme) {
        (Some(a), Some(b)) => Arc::ptr_eq(a, b) || a == b,
        (a, b) => a.is_none() && b.is_none(),
    };
    if !same_theme {
        kept.entries.clear();
    }
    kept.theme = held.theme.clone();
    let mut before = std::mem::take(&mut kept.entries);
    let mut listed = Vec::with_capacity(items.len());
    for (i, item) in items.iter().enumerate() {
        let path = format!("drawables[{i}]");
        let Some(id) = item.get(HELD_DRAWABLE).and_then(Value::as_u64) else {
            let own = one_drawable(item, &path)?;
            listed.push(Listed::own(path, own));
            continue;
        };
        let Some(HeldPart::Drawable(source)) = held.parts.get(&id) else {
            return Err(bad(&path, format!("names held drawable {id}, which the canvas does not hold")));
        };
        let at = Arc::as_ptr(source) as *const () as usize;
        let entry = match kept.entries.entry(at) {
            std::collections::hash_map::Entry::Occupied(entry) => entry.into_mut(),
            std::collections::hash_map::Entry::Vacant(slot) => slot.insert(match before.remove(&at) {
                Some(entry) => entry,
                None => read_held(source, held.theme.as_deref(), &path)?,
            }),
        };
        listed.push(Listed { path, node: Arc::clone(&entry.node), held: Some(at) });
    }
    Ok(listed)
}

fn one_drawable(item: &Value, path: &str) -> Result<Value, CanvasSceneError> {
    if !item.get("type").is_some_and(Value::is_string) {
        return Err(bad(path, "not a drawable node"));
    }
    to_drawable_nodes(item)
        .pop()
        .ok_or_else(|| bad(path, "not a drawable node"))
}

fn read_held(source: &Arc<Value>, theme: Option<&Value>, path: &str) -> Result<HeldMesh, CanvasSceneError> {
    let mut node = one_drawable(source, path)?;
    if let Some(theme) = theme {
        crate::theme_refs::apply_with(&mut node, theme, &crate::theme_refs::families(theme));
    }
    let drawn = drawn_items([(path, &node)])?;
    Ok(HeldMesh { _source: Arc::clone(source), node: Arc::new(node), drawn, meshes: None, assets: Vec::new() })
}
