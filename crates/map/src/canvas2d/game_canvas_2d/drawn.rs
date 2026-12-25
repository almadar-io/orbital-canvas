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

/// Where the scene `shown` puts `id`: a 2D drawable's `[x, y]` on the page before it scrolls, a 3D scene's figure at its
/// world `[x, y, z]`, or, for the id of a `draw-scene3d`, its camera's eye and target. `None` when nothing has the id.
pub fn drawn_at(shown: &SceneDoc, id: &str) -> Result<Option<Vec<f64>>, CanvasSceneError> {
    let root = shown.root();
    let origins = resolve_origins(root)?;
    let listed = shown.drawables.iter().flat_map(|list| list.iter().map(|d| &**d));
    let kept = ["drawables", "children"].into_iter().filter_map(|key| root.get(key)?.as_array()).flatten();
    for item in listed.chain(kept) {
        let found = match item.get("scene") {
            Some(scene) if item.get("id").and_then(Value::as_str) == Some(id) => scene
                .get("camera")
                .and_then(|camera| Some([point(camera, "pos")?, point(camera, "target")?].concat())),
            Some(scene) => scene
                .get("drawables")
                .and_then(Value::as_array)
                .and_then(|items| items.iter().find_map(|d| find(d, id, [0.0; 3], 1.0)))
                .map(Vec::from),
            None => {
                let (offset, scale) = placement_of(item, &origins)?.map_or(((0.0, 0.0), 1.0), |p| (p.offset, p.scale));
                find(item, id, [f64::from(offset.0), f64::from(offset.1), 0.0], f64::from(scale)).map(|at| at[..2].to_vec())
            }
        };
        if found.is_some() {
            return Ok(found);
        }
    }
    Ok(None)
}
