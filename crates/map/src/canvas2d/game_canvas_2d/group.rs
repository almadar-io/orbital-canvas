//! `draw-group`: a group's transform, opacity, clip and smooth unions, and the bounds of what it paints.

use super::*;

pub(super) fn paint_group<C: std::borrow::Borrow<Value>>(
    node: &Value,
    children: &[C],
    view: View,
    epoch_now_ms: f64,
    gathered: &mut Gathered,
    out: &mut Vec<DrawCommand>,
) -> Result<(), CanvasSceneError> {
    let View { projector, to_screen, zoom } = view;
    let Some(position) = node.get("position").and_then(parse_scene_pos) else {
        gap_once("group-position", "draw-group without position");
        return Ok(());
    };
    let (gx, gy) = projector.project(position);
    let (zero_x, zero_y) = to_screen(0.0, 0.0);
    let animation = node
        .get("animation")
        .filter(|a| orbital_canvas_base::animate::plays_at(a, epoch_now_ms));
    let animated_number = |key: &str, default: f32| {
        animation
            .and_then(|animation| {
                orbital_canvas_base::animate::drawable_track(animation, epoch_now_ms, key)
            })
            .and_then(|value| value.as_f64())
            .map(|value| value as f32)
            .unwrap_or(default)
    };
    let (group_x, group_y) = to_screen(
        gx + (get_f32(node, "offsetX", 0.0) + animated_number("offsetX", 0.0))
            * projector.tile_width,
        gy + (get_f32(node, "offsetY", 0.0) + animated_number("offsetY", 0.0))
            * projector.tile_width,
    );
    let rotation_z = node
        .get("rotation")
        .and_then(Value::as_array)
        .and_then(|angles| angles.get(2))
        .and_then(Value::as_f64)
        .unwrap_or(0.0) as f32;
    let radians = get_f32(node, "rotate", 0.0) + rotation_z + animated_number("rotateZ", 0.0);
    let start = out.len();
    let (region_start, measured_start, hits_start) = (
        gathered.regions.len(),
        gathered.measured.len(),
        gathered.text_hits.len(),
    );
    let semantic_start = gathered.semantic.len();
    let walked = Walked {
        commands: start,
        regions: region_start,
        measured: measured_start,
        hits: hits_start,
        semantic: semantic_start,
    };
    for index in z_order(children.iter().map(<C as std::borrow::Borrow<Value>>::borrow)) {
        let child: &Value = children[index].borrow();
        super::drawable_cache::paint_child(child, index, gathered, out, &mut |gathered, out| {
            walk(child, projector, to_screen, zoom, epoch_now_ms, gathered, out)
        })?;
    }
    if let Some(spec) = node.get("target").filter(|t| !t.is_null()) {
        gathered.regions.truncate(region_start);
        gathered.text_hits.truncate(hits_start);
        crate::layer_props::collect_target(spec, (zero_x, zero_y), out, start)?;
        fold_animations(gathered, start, Some((zero_x, zero_y)));
        return Ok(());
    }
    if let Some(radius) = node.get("smoothUnion").filter(|r| !r.is_null()) {
        blend_group_shapes(radius, projector.tile_width * zoom, out, start)?;
        fold_animations(gathered, start, None);
    }
    let mut rect_clip = false;
    let clip = match node.get("clip").filter(|clip| !clip.is_null()) {
        Some(Value::String(clip)) if !clip.is_empty() => {
            let parsed = parse_path_data(
                clip,
                Xf {
                    s: projector.tile_width * zoom,
                    ox: zero_x,
                    oy: zero_y,
                },
            );
            if parsed.is_none() {
                drop_walked(gathered, out, walked);
                gap_once("group-clip-path", "malformed draw-group SVG clip path");
                return Ok(());
            }
            parsed
        }
        Some(Value::Object(spec)) => match rect_clip_segments(spec, projector, to_screen, zoom) {
            Ok(segments) => {
                rect_clip = true;
                Some(segments)
            }
            Err(error) => {
                drop_walked(gathered, out, walked);
                gap_once("group-clip-rect", &format!("draw-group dropped, its clip cannot be built: {error}"));
                return Ok(());
            }
        },
        _ => None,
    };
    if let Some(segments) = clip {
        let commands = out.drain(start..).collect();
        out.push(DrawCommand::ClipGroup {
            clip: segments,
            commands,
        });
        fold_animations(gathered, start, None);
    }
    let origin = Vec2 {
        x: zero_x,
        y: zero_y,
    };
    let translation = Vec2 {
        x: group_x - zero_x,
        y: group_y - zero_y,
    };
    let scale = get_f32(node, "scale", 1.0) * animated_number("scale", 1.0);
    let opacity = get_f32(node, "opacity", 1.0) * animated_number("opacity", 1.0);
    transform_walked(
        gathered,
        out,
        walked,
        GroupTransform {
            origin,
            translation,
            scale,
            radians,
            opacity,
        },
    );
    if rect_clip {
        if let Some(DrawCommand::ClipGroup { clip, .. }) = out.get(start) {
            if let Some(bounds) = path_bounds(clip) {
                cut_regions_to(&mut gathered.regions, region_start, bounds);
            }
        }
    }
    Ok(())
}

/// Drop everything a group walked: a group whose clip cannot be built draws nothing and answers no hit, and the
/// rest of the scene still paints (G-CROSS-1158).
fn drop_walked(gathered: &mut Gathered, out: &mut Vec<DrawCommand>, walked: Walked) {
    out.truncate(walked.commands);
    gathered
        .animations
        .retain(|a| a.path.first().unwrap_or(&a.first) < &walked.commands);
    gathered.regions.truncate(walked.regions);
    gathered.measured.truncate(walked.measured);
    gathered.text_hits.truncate(walked.hits);
    gathered.semantic.truncate(walked.semantic);
}

/// Where a walk began in each list it appends to, so what it walked can be moved as one.
#[derive(Clone, Copy)]
pub(super) struct Walked {
    pub commands: usize,
    pub regions: usize,
    pub measured: usize,
    pub hits: usize,
    pub semantic: usize,
}

impl Walked {
    /// Where a walk appending to `gathered` and `commands` commands begins.
    pub(super) fn at(gathered: &Gathered, commands: usize) -> Self {
        Walked {
            commands,
            regions: gathered.regions.len(),
            measured: gathered.measured.len(),
            hits: gathered.text_hits.len(),
            semantic: gathered.semantic.len(),
        }
    }
}

/// A `draw-group`'s move of what it walked.
#[derive(Clone, Copy)]
pub(super) struct GroupTransform {
    pub origin: Vec2,
    pub translation: Vec2,
    pub scale: f32,
    pub radians: f32,
    pub opacity: f32,
}

/// Move everything walked since `from` by a group's transform: its commands, hit regions, semantic boxes, text hits
/// and measured sizes.
pub(super) fn transform_walked(
    gathered: &mut Gathered,
    out: &mut [DrawCommand],
    from: Walked,
    transform: GroupTransform,
) {
    let GroupTransform { origin, translation, scale, radians, opacity } = transform;
    let (start, region_start, measured_start, hits_start, semantic_start) =
        (from.commands, from.regions, from.measured, from.hits, from.semantic);
    orbital_canvas_base::animate::transform_group_commands(
        &mut out[start..],
        origin,
        translation,
        scale,
        radians,
        opacity,
    );
    // regions ride the group transform as sprites, which turn about their own centre like the group's marks
    let mut carriers: Vec<DrawCommand> = gathered.regions[region_start..]
        .iter()
        .map(|region| DrawCommand::Sprite {
            texture: String::new(),
            src: Rect::default(),
            dst: region.rect,
            rotation: region.rotation,
            opacity: 1.0,
            flip_x: false,
            flip_y: false,
            tint: None,
        })
        .collect();
    orbital_canvas_base::animate::transform_group_commands(
        &mut carriers,
        origin,
        translation,
        scale,
        radians,
        1.0,
    );
    for (region, carrier) in gathered.regions[region_start..].iter_mut().zip(&carriers) {
        if let DrawCommand::Sprite { dst, rotation, .. } = carrier {
            region.rect = *dst;
            region.rotation = *rotation;
        }
    }
    // a semantic node's overlay rect rides the same transform as its hit region
    let mut boxes: Vec<DrawCommand> = gathered.semantic[semantic_start..]
        .iter()
        .map(|node| DrawCommand::Sprite {
            texture: String::new(),
            src: Rect::default(),
            dst: node.rect,
            rotation: 0.0,
            opacity: 1.0,
            flip_x: false,
            flip_y: false,
            tint: None,
        })
        .collect();
    orbital_canvas_base::animate::transform_group_commands(
        &mut boxes,
        origin,
        translation,
        scale,
        radians,
        1.0,
    );
    for (node, carrier) in gathered.semantic[semantic_start..].iter_mut().zip(&boxes) {
        if let DrawCommand::Sprite { dst, .. } = carrier {
            node.rect = *dst;
        }
    }
    // a text hit's lines ride the same transform; a rotated line's hit box is the bounding box of its rotated rectangle
    for hit in &mut gathered.text_hits[hits_start..] {
        for line in &mut hit.lines {
            let (x0, x1) = (
                line.edges.iter().copied().fold(f32::INFINITY, f32::min),
                line.edges.iter().copied().fold(f32::NEG_INFINITY, f32::max),
            );
            let before = Rect {
                x: x0,
                y: line.top,
                w: (x1 - x0).max(f32::EPSILON),
                h: (line.bottom - line.top).max(f32::EPSILON),
            };
            let corner = |x: f32, y: f32| Vec2 { x, y };
            let mut carrier = vec![DrawCommand::Poly {
                points: vec![
                    corner(before.x, before.y),
                    corner(before.x + before.w, before.y),
                    corner(before.x + before.w, before.y + before.h),
                    corner(before.x, before.y + before.h),
                ],
                color: [0.0; 4],
            }];
            orbital_canvas_base::animate::transform_group_commands(
                &mut carrier,
                origin,
                translation,
                scale,
                radians,
                1.0,
            );
            if let Some(DrawCommand::Poly { points, .. }) = carrier.first() {
                let low =
                    |pick: fn(&Vec2) -> f32| points.iter().map(pick).fold(f32::INFINITY, f32::min);
                let high = |pick: fn(&Vec2) -> f32| {
                    points.iter().map(pick).fold(f32::NEG_INFINITY, f32::max)
                };
                let (x, y) = (low(|p| p.x), low(|p| p.y));
                let (w, h) = (high(|p| p.x) - x, high(|p| p.y) - y);
                for edge in &mut line.edges {
                    *edge = x + (*edge - before.x) * w / before.w;
                }
                line.top = y;
                line.bottom = y + h;
            }
        }
    }
    for entry in &mut gathered.measured[measured_start..] {
        entry.width *= scale.abs();
        entry.height *= scale.abs();
    }
    // a packet animation over what this group moved runs in the group's local units: its offsets scale and turn
    // with the group, and its origin rides the group's transform
    let (sin, cos) = radians.sin_cos();
    for animation in &mut gathered.animations {
        if *animation.path.first().unwrap_or(&animation.first) < start {
            continue;
        }
        let (dx, dy) = (
            (animation.origin.x - origin.x) * scale,
            (animation.origin.y - origin.y) * scale,
        );
        animation.origin = Vec2 {
            x: origin.x + dx * cos - dy * sin + translation.x,
            y: origin.y + dx * sin + dy * cos + translation.y,
        };
        for frame in &mut animation.keyframes {
            if frame.offset_x.is_none() && frame.offset_y.is_none() {
                continue;
            }
            let (x, y) = (
                frame.offset_x.unwrap_or(0.0) * scale,
                frame.offset_y.unwrap_or(0.0) * scale,
            );
            frame.offset_x = Some(x * cos - y * sin);
            frame.offset_y = Some(x * sin + y * cos);
        }
    }
}

/// Replace the two SDF shapes a `smoothUnion` group painted by one [`DrawCommand::SdfBlend`] (contract 14.4).
pub(super) fn blend_group_shapes(
    radius: &Value,
    unit: f32,
    out: &mut Vec<DrawCommand>,
    start: usize,
) -> Result<(), CanvasSceneError> {
    let radius = radius
        .as_f64()
        .filter(|r| r.is_finite() && *r > 0.0)
        .ok_or_else(|| {
            invalid(
                "smoothUnion",
                "a smooth union radius is a number above zero",
            )
        })?;
    if !matches!(
        &out[start..],
        [DrawCommand::Sdf { .. }, DrawCommand::Sdf { .. }]
    ) {
        return Err(invalid(
            "smoothUnion",
            "a smooth union group holds exactly two SDF draw-shape children and nothing else",
        ));
    }
    let second = out.pop();
    let first = out.pop();
    let (Some(first), Some(second)) = (first, second) else {
        return Err(invalid(
            "smoothUnion",
            "a smooth union group holds two SDF shapes",
        ));
    };
    let compatible = match (&first, &second) {
        (
            DrawCommand::Sdf {
                stroke: first_stroke,
                opacity: first_opacity,
                material: first_material,
                ..
            },
            DrawCommand::Sdf {
                stroke,
                shadow,
                opacity,
                material,
                ..
            },
        ) => {
            if first_stroke.is_some_and(|s| s.dash != [0.0, 0.0]) {
                Err("a blended union draws a solid stroke, not a dashed one")
            } else if stroke.is_some() || shadow.is_some() {
                Err("the second shape carries no stroke and no shadow")
            } else if opacity != first_opacity {
                Err("both shapes carry the same opacity")
            } else if material != first_material {
                Err("both shapes carry the same material, or none")
            } else {
                Ok(())
            }
        }
        _ => Err("a smooth union group holds two SDF shapes"),
    };
    compatible.map_err(|detail| invalid("smoothUnion", detail))?;
    out.push(DrawCommand::SdfBlend {
        first: Box::new(first),
        second: Box::new(second),
        radius: radius as f32 * unit,
    });
    Ok(())
}

/// The box of an authored rect clip: `x`, `y`, `width`, `height` in group units, `radius` one number or four.
pub(super) fn rect_clip_segments(
    spec: &serde_json::Map<String, Value>,
    projector: &Projector,
    to_screen: &dyn Fn(f32, f32) -> (f32, f32),
    zoom: f32,
) -> Result<Vec<PathSegment>, CanvasSceneError> {
    let number = |key: &str| {
        spec.get(key)
            .and_then(Value::as_f64)
            .filter(|v| v.is_finite())
    };
    let size = |key: &str| {
        number(key)
            .filter(|v| *v > 0.0)
            .ok_or_else(|| invalid("clip", format!("a rect clip needs `{key}` above zero")))
    };
    let (width, height) = (size("width")?, size("height")?);
    let origin = ScenePos {
        x: number("x").unwrap_or(0.0) as f32,
        y: number("y").unwrap_or(0.0) as f32,
    };
    let (px, py) = projector.project(origin);
    let (x, y) = to_screen(px, py);
    let unit = projector.tile_width * zoom;
    let (w, h) = (width as f32 * unit, height as f32 * unit);
    let radii = match spec.get("radius").filter(|r| !r.is_null()) {
        None => [0.0; 4],
        Some(Value::Number(n)) => [n.as_f64().unwrap_or(-1.0) as f32; 4],
        Some(Value::Array(items)) if items.len() == 4 => {
            let mut radii = [0.0; 4];
            for (slot, item) in radii.iter_mut().zip(items) {
                *slot = item.as_f64().unwrap_or(-1.0) as f32;
            }
            radii
        }
        Some(_) => {
            return Err(invalid(
                "clip",
                "`radius` is one number or four (tl, tr, br, bl)",
            ));
        }
    };
    if radii.iter().any(|r| !r.is_finite() || *r < 0.0) {
        return Err(invalid("clip", "`radius` values are zero or more"));
    }
    let limit = w.min(h) / 2.0;
    let [tl, tr, br, bl] = radii.map(|r| (r * unit).min(limit));
    const KAPPA: f32 = 0.552_284_8;
    let corner = |c1: (f32, f32), c2: (f32, f32), to: (f32, f32)| PathSegment::CubicTo {
        x1: c1.0,
        y1: c1.1,
        x2: c2.0,
        y2: c2.1,
        x: to.0,
        y: to.1,
    };
    let mut path = vec![PathSegment::MoveTo { x: x + tl, y }];
    path.push(PathSegment::LineTo { x: x + w - tr, y });
    if tr > 0.0 {
        path.push(corner(
            (x + w - tr + tr * KAPPA, y),
            (x + w, y + tr - tr * KAPPA),
            (x + w, y + tr),
        ));
    }
    path.push(PathSegment::LineTo {
        x: x + w,
        y: y + h - br,
    });
    if br > 0.0 {
        path.push(corner(
            (x + w, y + h - br + br * KAPPA),
            (x + w - br + br * KAPPA, y + h),
            (x + w - br, y + h),
        ));
    }
    path.push(PathSegment::LineTo {
        x: x + bl,
        y: y + h,
    });
    if bl > 0.0 {
        path.push(corner(
            (x + bl - bl * KAPPA, y + h),
            (x, y + h - bl + bl * KAPPA),
            (x, y + h - bl),
        ));
    }
    path.push(PathSegment::LineTo { x, y: y + tl });
    if tl > 0.0 {
        path.push(corner(
            (x, y + tl - tl * KAPPA),
            (x + tl - tl * KAPPA, y),
            (x + tl, y),
        ));
    }
    path.push(PathSegment::Close);
    Ok(path)
}

/// Cut the regions a clipped group gathered to the clip's bounds: one wholly outside is dropped, a straddling
/// one is intersected, a rotated one stays whole.
pub(super) fn cut_regions_to(regions: &mut Vec<Region>, from: usize, bounds: Rect) {
    let mut kept: Vec<Region> = Vec::new();
    for mut region in regions.drain(from..) {
        if region.rotation == 0.0 {
            let x0 = region.rect.x.max(bounds.x);
            let y0 = region.rect.y.max(bounds.y);
            let x1 = (region.rect.x + region.rect.w).min(bounds.x + bounds.w);
            let y1 = (region.rect.y + region.rect.h).min(bounds.y + bounds.h);
            if x1 <= x0 || y1 <= y0 {
                continue;
            }
            region.rect = Rect {
                x: x0,
                y: y0,
                w: x1 - x0,
                h: y1 - y0,
            };
        }
        kept.push(region);
    }
    regions.extend(kept);
}

/// Axis-aligned bounds of the marks a shape painted, in packet coordinates.
pub(super) fn commands_bounds(commands: &[DrawCommand]) -> Option<Rect> {
    let mut bounds: Option<(f32, f32, f32, f32)> = None;
    let mut add = |x0: f32, y0: f32, x1: f32, y1: f32| {
        bounds = Some(match bounds {
            None => (x0, y0, x1, y1),
            Some((a, b, c, d)) => (a.min(x0), b.min(y0), c.max(x1), d.max(y1)),
        });
    };
    fn walk_commands(commands: &[DrawCommand], add: &mut dyn FnMut(f32, f32, f32, f32)) {
        for command in commands {
            match command {
                DrawCommand::Quad { rect, .. } => {
                    add(rect.x, rect.y, rect.x + rect.w, rect.y + rect.h)
                }
                DrawCommand::Sdf { rect, .. } => {
                    add(rect.x, rect.y, rect.x + rect.w, rect.y + rect.h)
                }
                DrawCommand::SdfBackdrop { shape, .. } => {
                    walk_commands(std::slice::from_ref(shape.as_ref()), add)
                }
                DrawCommand::SdfBlend { first, second, .. } => {
                    walk_commands(std::slice::from_ref(first.as_ref()), add);
                    walk_commands(std::slice::from_ref(second.as_ref()), add);
                }
                DrawCommand::Poly { points, .. } => {
                    for p in points {
                        add(p.x, p.y, p.x, p.y);
                    }
                }
                DrawCommand::Path { segments, .. }
                | DrawCommand::GradientPath { segments, .. }
                | DrawCommand::PatternPath { segments, .. } => {
                    for segment in segments {
                        match segment {
                            PathSegment::MoveTo { x, y } | PathSegment::LineTo { x, y } => {
                                add(*x, *y, *x, *y)
                            }
                            PathSegment::Arc { cx, cy, rx, ry, .. } => {
                                add(cx - rx, cy - ry, cx + rx, cy + ry)
                            }
                            PathSegment::CubicTo {
                                x1,
                                y1,
                                x2,
                                y2,
                                x,
                                y,
                            } => {
                                add(*x1, *y1, *x1, *y1);
                                add(*x2, *y2, *x2, *y2);
                                add(*x, *y, *x, *y);
                            }
                            PathSegment::Close => {}
                        }
                    }
                }
                DrawCommand::Blurred { command, .. } => {
                    walk_commands(std::slice::from_ref(command.as_ref()), add)
                }
                DrawCommand::AdditiveGroup { commands } => walk_commands(commands, add),
                DrawCommand::Sprite { texture, dst, .. }
                    if texture.starts_with(orbital_canvas_base::targets::TARGET_PREFIX) =>
                {
                    add(dst.x, dst.y, dst.x + dst.w, dst.y + dst.h)
                }
                DrawCommand::Text { .. } => {
                    if let orbital_canvas_paint::vector::RunBounds::Box { x0, y0, x1, y1 } =
                        orbital_canvas_paint::vector::command_bounds(command)
                    {
                        add(x0, y0, x1, y1)
                    }
                }
                _ => {}
            }
        }
    }
    walk_commands(commands, &mut add);
    bounds.map(|(x0, y0, x1, y1)| Rect {
        x: x0,
        y: y0,
        w: x1 - x0,
        h: y1 - y0,
    })
}

/// Re-address the packet animations recorded inside a group that just folded `out[start..]` into one command; a
/// render target also moves its children by `-zero`, so their transform origins move with them.
pub(super) fn fold_animations(gathered: &mut Gathered, start: usize, target_zero: Option<(f32, f32)>) {
    for animation in &mut gathered.animations {
        let inside = animation.path.first().unwrap_or(&animation.first) >= &start;
        animation.folded_under(start);
        if let (true, Some((zx, zy))) = (inside, target_zero) {
            animation.origin.x -= zx;
            animation.origin.y -= zy;
        }
    }
}
