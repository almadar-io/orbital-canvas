//! Frame origins: a top-level drawable that names an `origin` is placed in that origin's space, and moves with it as a
//! `draw-group` at the origin's offset would. An origin may carry a `clip`, a rect in the space it sits in, that cuts
//! its drawables as a clipped group there would. A moved origin replays its drawables' kept output at the new offset.

use super::*;
use std::collections::HashMap;

/// Where an origin places its drawables: its offset from the page and the page-space rect clip that cuts them.
#[derive(Debug, Clone, PartialEq)]
pub(super) struct Placement {
    pub offset: (f32, f32),
    pub clip: Option<serde_json::Map<String, Value>>,
}

/// The frame's `origins` (`{ <id>: { x, y, origin?, clip? } }`), each resolved to its offset from the page through its
/// `origin` chain. A chain that names a missing origin or returns to itself is refused.
pub(super) fn resolve_origins(props: &Value) -> Result<HashMap<String, Placement>, CanvasSceneError> {
    let Some(table) = props.get("origins").filter(|o| !o.is_null()) else {
        return Ok(HashMap::new());
    };
    let table = table
        .as_object()
        .ok_or_else(|| invalid("origins", "origins is an object of { x, y, origin?, clip? } by id"))?;
    let mut resolved = HashMap::with_capacity(table.len());
    for (id, own) in table {
        let mut at = (0.0f32, 0.0f32);
        let mut seen: Vec<&str> = Vec::new();
        let mut current = id.as_str();
        loop {
            if seen.contains(&current) {
                return Err(invalid("origins", format!("`{id}` reaches `{current}` again through its origins")));
            }
            seen.push(current);
            let entry = table
                .get(current)
                .ok_or_else(|| invalid("origins", format!("`{}` names origin `{current}`, which the frame does not list", seen[seen.len().saturating_sub(2)])))?;
            at.0 += get_f32(entry, "x", 0.0);
            at.1 += get_f32(entry, "y", 0.0);
            match entry.get("origin").and_then(Value::as_str).filter(|o| !o.is_empty()) {
                Some(parent) => current = parent,
                None => break,
            }
        }
        let clip = match own.get("clip").filter(|c| !c.is_null()) {
            None => None,
            Some(Value::Object(spec)) => {
                let parent = (at.0 - get_f32(own, "x", 0.0), at.1 - get_f32(own, "y", 0.0));
                let mut spec = spec.clone();
                for (key, by) in [("x", parent.0), ("y", parent.1)] {
                    let own_at = spec.get(key).and_then(Value::as_f64).unwrap_or(0.0);
                    spec.insert(key.to_string(), Value::from(own_at + f64::from(by)));
                }
                Some(spec)
            }
            Some(_) => return Err(invalid("clip", format!("origin `{id}`'s clip is a rect {{ x, y, width, height }}"))),
        };
        resolved.insert(id.clone(), Placement { offset: at, clip });
    }
    Ok(resolved)
}

/// Where the origin `node` names places it, `None` for a drawable on the page.
pub(super) fn placement_of<'a>(node: &Value, origins: &'a HashMap<String, Placement>) -> Result<Option<&'a Placement>, CanvasSceneError> {
    match node.get("origin").and_then(Value::as_str).filter(|o| !o.is_empty()) {
        None => Ok(None),
        Some(id) => origins
            .get(id)
            .map(Some)
            .ok_or_else(|| invalid("origin", format!("names `{id}`, which the frame's origins do not list"))),
    }
}

/// Place what one top-level drawable walked or replayed (from `out_start` and `starts`) in its origin: move it to the
/// origin's offset, then cut it to the origin's clip.
#[allow(clippy::too_many_arguments)]
pub(super) fn place(
    placement: &Placement,
    projector: &Projector,
    to_screen: &dyn Fn(f32, f32) -> (f32, f32),
    zoom: f32,
    gathered: &mut Gathered,
    out: &mut Vec<DrawCommand>,
    out_start: usize,
    starts: (usize, usize, usize, usize),
) -> Result<(), CanvasSceneError> {
    move_to_origin(placement.offset, projector, to_screen, gathered, out, out_start, starts);
    let Some(spec) = &placement.clip else {
        return Ok(());
    };
    let clip = group::rect_clip_segments(spec, projector, to_screen, zoom)?;
    let bounds = path_bounds(&clip);
    let end = out.len();
    for range in gathered.pinned.iter_mut().filter(|(from, to)| *from >= out_start && to > from) {
        if *range != (out_start, end) {
            return Err(invalid("clip", "a clipped origin pins its drawables whole: a fixed group inside one cannot be pinned apart"));
        }
        *range = (out_start, out_start + 1);
    }
    let commands = out.drain(out_start..).collect();
    out.push(DrawCommand::ClipGroup { clip, commands });
    group::fold_animations(gathered, out_start, None);
    if let Some(bounds) = bounds {
        group::cut_regions_to(&mut gathered.regions, starts.0, bounds);
    }
    Ok(())
}

/// Move what one top-level drawable walked (from `out_start` and `starts`: regions, measured, text hits, semantic) to
/// its origin's `offset`, as a `draw-group` at that position moves its items, and mark its regions with the offset.
pub(super) fn move_to_origin(
    offset: (f32, f32),
    projector: &Projector,
    to_screen: &dyn Fn(f32, f32) -> (f32, f32),
    gathered: &mut Gathered,
    out: &mut [DrawCommand],
    out_start: usize,
    starts: (usize, usize, usize, usize),
) {
    let (region_start, measured_start, hits_start, semantic_start) = starts;
    let (gx, gy) = projector.project(ScenePos { x: offset.0, y: offset.1 });
    let (zero_x, zero_y) = to_screen(0.0, 0.0);
    let (x, y) = to_screen(gx, gy);
    group::transform_walked(
        gathered,
        out,
        group::Walked {
            commands: out_start,
            regions: region_start,
            measured: measured_start,
            hits: hits_start,
            semantic: semantic_start,
        },
        Vec2 { x: zero_x, y: zero_y },
        Vec2 { x: x - zero_x, y: y - zero_y },
        1.0,
        0.0,
        1.0,
    );
    for region in &mut gathered.regions[region_start..] {
        region.origin.get_or_insert(offset);
    }
}
