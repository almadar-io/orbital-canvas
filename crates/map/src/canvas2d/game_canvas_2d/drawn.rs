//! Where a frame shows a drawable, a 3D figure or a 3D camera: the numbers a movement check reads frame by frame.

use super::origin::{placement_of, resolve_origins};
use super::*;

const AXES: [&str; 3] = ["x", "y", "z"];

fn point(node: &Value, key: &str) -> Option<[f64; 3]> {
    let at = node.get(key)?;
    Some(AXES.map(|axis| at.get(axis).and_then(Value::as_f64).unwrap_or(0.0)))
}

/// The point of `id` under `item`, whose own space sits at `offset` and `scale`: a group's items move and scale with it
/// (its rotation is not followed).
fn find(item: &Value, id: &str, offset: [f64; 3], scale: f64) -> Option<[f64; 3]> {
    let own = point(item, "position").unwrap_or_default();
    let at = [0, 1, 2].map(|i| offset[i] + scale * own[i]);
    if item.get("id").and_then(Value::as_str) == Some(id) {
        return Some(at);
    }
    let inner = scale * item.get("scale").and_then(Value::as_f64).unwrap_or(1.0);
    item.get("items")?.as_array()?.iter().find_map(|child| find(child, id, at, inner))
}

/// `id` in the 3D scenes at or under `item`: a scene's own camera (eye, target), or a figure's place in its world.
fn find_in_scenes(item: &Value, id: &str) -> Option<Vec<f64>> {
    let Some(scene) = item.get("scene") else {
        return item.get("items")?.as_array()?.iter().find_map(|child| find_in_scenes(child, id));
    };
    if item.get("id").and_then(Value::as_str) == Some(id) {
        let camera = scene.get("camera")?;
        return Some([point(camera, "pos")?, point(camera, "target")?].concat());
    }
    scene.get("drawables")?.as_array()?.iter().find_map(|d| find(d, id, [0.0; 3], 1.0)).map(Vec::from)
}

/// Where the scene `shown` puts `id`: a 3D scene's figure at its world `[x, y, z]`, for the id of a `draw-scene3d` its
/// camera's eye and target (also when a group around it has the same id), or else a 2D drawable's `[x, y]` on the page
/// before it scrolls. `None` when nothing has the id.
pub fn drawn_at(shown: &SceneDoc, id: &str) -> Result<Option<Vec<f64>>, CanvasSceneError> {
    let root = shown.root();
    let listed = shown.drawables.iter().flat_map(|list| list.iter().map(|d| &**d));
    let kept = ["drawables", "children"].into_iter().filter_map(|key| root.get(key)?.as_array()).flatten();
    let items: Vec<&Value> = listed.chain(kept).collect();
    if let Some(at) = items.iter().find_map(|item| find_in_scenes(item, id)) {
        return Ok(Some(at));
    }
    let origins = resolve_origins(root)?;
    for item in items {
        let (offset, scale) = placement_of(item, &origins)?.map_or(((0.0, 0.0), 1.0), |p| (p.offset, p.scale));
        if let Some(at) = find(item, id, [f64::from(offset.0), f64::from(offset.1), 0.0], f64::from(scale)) {
            return Ok(Some(at[..2].to_vec()));
        }
    }
    Ok(None)
}
