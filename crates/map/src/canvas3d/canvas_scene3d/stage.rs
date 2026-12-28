//! The stage a 3D canvas sets: its camera and orbit pose, lights, grid, post-processing, bounds and interaction.

use super::*;

/// `post`: Effects3D mounts bloom and vignette with these defaults when the key is present.
/// `post.air`, `post.focus`, `post.grade` and `post.ink`: what lies between the scene and the eye.
#[allow(clippy::type_complexity)]
fn seen_through(
    post: &Fields,
    cell: f64,
) -> Result<
    (
        Option<orbital_canvas_base::scene3d::model::AirSettings>,
        Option<orbital_canvas_base::scene3d::model::FocusSettings>,
        Option<orbital_canvas_base::scene3d::model::GradeSettings>,
        Option<orbital_canvas_base::scene3d::model::InkSettings>,
    ),
    CanvasSceneError,
> {
    use orbital_canvas_base::scene3d::model::{AirSettings, FocusSettings, GradeSettings, InkSettings};
    let least = |f: &Fields, key: &str, path: &str, unset: Option<f64>, above: bool| {
        let value = match (opt_number(f, key, path)?, unset) {
            (Some(value), _) | (None, Some(value)) => value,
            (None, None) => return Err(bad(&join(path, key), "is required")),
        };
        if value < 0.0 || (above && value == 0.0) {
            return Err(bad(
                &join(path, key),
                if above { "must be above 0" } else { "must not be below 0" },
            ));
        }
        Ok(value)
    };
    let air = match opt_object(post, "air", "canvas.post")? {
        Some(a) => {
            let path = "canvas.post.air";
            check_keys(a, &["color", "dense", "base", "height", "shafts", "reach"], path)?;
            Some(AirSettings {
                color: opt_rgb(a, "color", path)?.ok_or_else(|| bad(&join(path, "color"), "is required"))?,
                dense: (least(a, "dense", path, None, false)? / cell) as f32,
                base: (opt_number(a, "base", path)?.unwrap_or(0.0) * cell) as f32,
                height: (least(a, "height", path, None, true)? * cell) as f32,
                shafts: least(a, "shafts", path, Some(0.0), false)? as f32,
                reach: (least(a, "reach", path, Some(120.0), true)? * cell) as f32,
            })
        }
        None => None,
    };
    let focus = match opt_object(post, "focus", "canvas.post")? {
        Some(f) => {
            let path = "canvas.post.focus";
            check_keys(f, &["at", "range", "blur"], path)?;
            Some(FocusSettings {
                at: (least(f, "at", path, None, true)? * cell) as f32,
                range: (least(f, "range", path, Some(0.0), false)? * cell) as f32,
                blur: least(f, "blur", path, None, false)? as f32,
            })
        }
        None => None,
    };
    let grade = match opt_object(post, "grade", "canvas.post")? {
        Some(g) => {
            let path = "canvas.post.grade";
            check_keys(g, &["exposure", "contrast", "saturation", "shade", "light"], path)?;
            Some(GradeSettings {
                exposure: least(g, "exposure", path, Some(1.0), true)? as f32,
                contrast: least(g, "contrast", path, Some(1.0), true)? as f32,
                saturation: least(g, "saturation", path, Some(1.0), false)? as f32,
                shade: opt_rgb(g, "shade", path)?.unwrap_or([1.0; 3]),
                light: opt_rgb(g, "light", path)?.unwrap_or([1.0; 3]),
            })
        }
        None => None,
    };
    let ink = match opt_object(post, "ink", "canvas.post")? {
        Some(i) => {
            let path = "canvas.post.ink";
            check_keys(i, &["color", "width", "detail", "paint", "tones", "hatch", "wgsl"], path)?;
            let share = |key: &str| match least(i, key, path, Some(0.0), false)? {
                value if value > 1.0 => Err(bad(&join(path, key), "must be from 0 to 1")),
                value => Ok(value as f32),
            };
            let tones = least(i, "tones", path, Some(0.0), false)?;
            if tones.fract() != 0.0 || tones == 1.0 {
                return Err(bad(&join(path, "tones"), "must be 0 or a whole number from 2"));
            }
            Some(InkSettings {
                color: opt_rgb(i, "color", path)?.ok_or_else(|| bad(&join(path, "color"), "is required"))?,
                width: least(i, "width", path, None, false)? as f32,
                detail: share("detail")?,
                paint: least(i, "paint", path, Some(0.0), false)? as f32,
                tones: tones as f32,
                hatch: share("hatch")?,
            })
        }
        None => None,
    };
    if ink.is_some() && focus.is_some() {
        return Err(bad("canvas.post.ink", "cannot stand beside focus: a drawing has no lens"));
    }
    Ok((air, focus, grade, ink))
}

/// The WGSL of `post.ink`, checked with the helpers it is appended to.
pub(super) fn drawing(post: Option<&Fields>) -> Result<Option<orbital_canvas_base::shaders::Wgsl>, CanvasSceneError> {
    let Some(ink) = post.map(|p| opt_object(p, "ink", "canvas.post")).transpose()?.flatten() else { return Ok(None) };
    let Some(wgsl) = opt_str(ink, "wgsl", "canvas.post.ink")? else { return Ok(None) };
    orbital_canvas_base::shaders::check_drawing(wgsl).map_err(|e| bad("canvas.post.ink.wgsl", e))?;
    Ok(Some(orbital_canvas_base::shaders::held_material(wgsl)))
}

pub(super) fn post_settings(
    post: Option<&Fields>,
    cell: f64,
) -> Result<Option<orbital_canvas_base::scene3d::model::PostSettings>, CanvasSceneError> {
    use orbital_canvas_base::scene3d::model::{
        BloomSettings, OcclusionSettings, PostSettings, VignetteSettings,
    };
    let Some(post) = post else { return Ok(None) };
    check_keys(post, &["bloom", "vignette", "occlusion", "air", "focus", "grade", "ink", "steady"], "canvas.post")?;
    let bloom = match opt_object(post, "bloom", "canvas.post")? {
        Some(b) => {
            check_keys(
                b,
                &["intensity", "threshold", "smoothing"],
                "canvas.post.bloom",
            )?;
            Some(BloomSettings {
                intensity: opt_number(b, "intensity", "canvas.post.bloom")?.unwrap_or(1.0) as f32,
                threshold: opt_number(b, "threshold", "canvas.post.bloom")?.unwrap_or(0.9) as f32,
                smoothing: opt_number(b, "smoothing", "canvas.post.bloom")?.unwrap_or(0.3) as f32,
            })
        }
        None => None,
    };
    let vignette = match opt_object(post, "vignette", "canvas.post")? {
        Some(v) => {
            check_keys(v, &["offset", "darkness"], "canvas.post.vignette")?;
            Some(VignetteSettings {
                offset: opt_number(v, "offset", "canvas.post.vignette")?.unwrap_or(0.3) as f32,
                darkness: opt_number(v, "darkness", "canvas.post.vignette")?.unwrap_or(0.6) as f32,
            })
        }
        None => None,
    };
    let occlusion = match opt_object(post, "occlusion", "canvas.post")? {
        Some(o) => {
            let path = "canvas.post.occlusion";
            check_keys(o, &["radius", "strength"], path)?;
            let radius = opt_number(o, "radius", path)?.unwrap_or(0.5);
            let strength = opt_number(o, "strength", path)?.unwrap_or(1.0);
            if radius <= 0.0 {
                return Err(bad(&join(path, "radius"), "must be above 0"));
            }
            if strength < 0.0 {
                return Err(bad(&join(path, "strength"), "must not be below 0"));
            }
            Some(OcclusionSettings {
                radius: radius as f32,
                strength: strength as f32,
            })
        }
        None => None,
    };
    let (air, focus, grade, ink) = seen_through(post, cell)?;
    let steady = above_zero(post, "steady", "canvas.post")?;
    if steady.is_some_and(|s| s >= 1.0) {
        return Err(bad("canvas.post.steady", "must be under 1, or a picture never changes"));
    }
    let settings = PostSettings { bloom, vignette, occlusion, air, focus, grade, ink, steady };
    Ok((settings != PostSettings::default()).then_some(settings))
}

/// OrbitControls are on unless `camera.controls` is false or the camera follows; the cell index is the host's
/// `buildHitIndex`, whose keys only an integral position can match.
pub(super) fn interaction(
    fields: &Fields,
    drawn: &[DrawnItem],
    bounds: &Bounds,
    cell: f64,
) -> Result<Interaction, CanvasSceneError> {
    let camera = opt_object(fields, "camera", "canvas")?;
    let controls = match camera {
        Some(c) => opt_bool(c, "controls", "canvas.camera")?.unwrap_or(true),
        None => true,
    };
    let follows = camera
        .and_then(|c| c.get("mode"))
        .and_then(Value::as_str)
        .is_some_and(|m| m == "follow" || m == "chase");
    let mut cells = Vec::new();
    for (pos, id) in drawn {
        let Some(id) = id else { continue };
        if pos[0].fract() == 0.0 && pos[1].fract() == 0.0 {
            cells.push(CellId {
                x: pos[0] as i64,
                y: pos[1] as i64,
                id: id.clone(),
            });
        }
    }
    Ok(Interaction {
        orbit: controls && !follows,
        cell: cell as f32,
        min_x: bounds.min_x as f32,
        min_z: bounds.min_z as f32,
        cells,
        ..Default::default()
    })
}

/// The host's drei `Grid`: sized to the scene bounds plus a cell on each side (at least 10), centered on them.
pub(super) fn grid(
    bounds: &Bounds,
    cell: f64,
    theme: &SceneTheme,
) -> Result<Grid, CanvasSceneError> {
    let tone = |name: &str| -> Result<[f32; 4], CanvasSceneError> {
        match theme.tones.get(name) {
            Some(css) => rgba(&Value::String(css.clone()), &format!("theme tone {name}")),
            None => Ok([1.0; 4]),
        }
    };
    let (span_x, span_z) = (bounds.max_x - bounds.min_x, bounds.max_z - bounds.min_z);
    Ok(Grid {
        center: [
            (span_x / 2.0 * cell - cell / 2.0) as f32,
            0.0,
            (span_z / 2.0 * cell - cell / 2.0) as f32,
        ],
        size: [
            ((span_x + 2.0) * cell).max(10.0) as f32,
            ((span_z + 2.0) * cell).max(10.0) as f32,
        ],
        cell_size: 1.0,
        cell_thickness: 1.0,
        cell_color: tone("grid")?,
        section_size: 5.0,
        section_thickness: 1.5,
        section_color: tone("axis")?,
        fade_distance: 50.0,
        fade_strength: 1.0,
        fade_from: 1.0,
    })
}

#[derive(Debug, Clone, Copy)]
pub(super) struct Bounds {
    pub(super) min_x: f64,
    pub(super) max_x: f64,
    pub(super) min_z: f64,
    pub(super) max_z: f64,
}

/// `collectDrawnItems` over the top-level list: scene `x` spans world X, scene `y` spans world Z.
pub(super) fn scene_bounds(drawn: &[DrawnItem]) -> Bounds {
    let mut bounds: Option<Bounds> = None;
    for (pos, _) in drawn {
        let b = bounds.get_or_insert(Bounds {
            min_x: pos[0],
            max_x: pos[0],
            min_z: pos[1],
            max_z: pos[1],
        });
        b.min_x = b.min_x.min(pos[0]);
        b.max_x = b.max_x.max(pos[0]);
        b.min_z = b.min_z.min(pos[1]);
        b.max_z = b.max_z.max(pos[1]);
    }
    bounds.unwrap_or(Bounds {
        min_x: 0.0,
        max_x: 10.0,
        min_z: 0.0,
        max_z: 10.0,
    })
}

pub(super) fn camera(
    fields: Option<&Fields>,
    b: &Bounds,
    cell: f64,
) -> Result<Camera, CanvasSceneError> {
    let empty = Fields::new();
    let c = fields.unwrap_or(&empty);
    let path = "canvas.camera";
    check_keys(
        c,
        &[
            "pos",
            "target",
            "zoom",
            "fov",
            "mode",
            "azimuth",
            "elevation",
            "controls",
            "projection",
            "height",
            "roll",
        ],
        path,
    )?;
    let pos = present(c, "pos")
        .map(|v| scene_pos(v, "canvas.camera.pos"))
        .transpose()?;
    opt_bool(c, "controls", path)?;
    let mode = match present(c, "mode") {
        None => "isometric",
        Some(value) => match value.as_str() {
            Some(m @ ("isometric" | "perspective" | "top-down" | "front" | "follow" | "chase")) => {
                m
            }
            _ => return Err(bad("canvas.camera.mode", "not a declared camera mode")),
        },
    };
    let zoom = opt_number(c, "zoom", path)?;
    if let Some(z) = zoom.filter(|z| *z <= 0.0) {
        return Err(bad(
            "canvas.camera.zoom",
            format!("{z} must be above zero (the three host ignores it otherwise)"),
        ));
    }
    let projection = projection(c, cell, path)?;
    let roll = opt_number(c, "roll", path)?.unwrap_or(0.0);
    let azimuth = opt_number(c, "azimuth", path)?;
    let elevation = opt_number(c, "elevation", path)?;
    let target = present(c, "target")
        .map(|v| scene_pos(v, "canvas.camera.target"))
        .transpose()?;
    let follow = matches!(mode, "follow" | "chase");
    let world = |t: [f64; 3]| {
        DVec3::new(
            t[0] * cell - b.min_x * cell,
            t[2],
            t[1] * cell - b.min_z * cell,
        )
    };
    let (span_x, span_z) = (b.max_x - b.min_x, b.max_z - b.min_z);
    let scene_center = DVec3::new(span_x / 2.0 * cell, 0.0, span_z / 2.0 * cell);
    // `target` replaces the scene center as the point a mode frames (and a follow camera follows).
    let center = target.map(world).unwrap_or(scene_center);
    let (eye, look) = if follow {
        let base = if mode == "chase" {
            DVec3::new(0.0, 4.0, -7.0)
        } else {
            DVec3::new(0.0, 12.0, 14.0)
        };
        let horizontal = base.x.hypot(base.z);
        let lifted = match elevation {
            Some(el) => DVec3::new(
                base.x,
                horizontal * el.clamp(-FRAC_PI_2 + 0.1, FRAC_PI_2 - 0.1).tan(),
                base.z,
            ),
            None => base,
        };
        let turned = match azimuth.filter(|a| *a != 0.0) {
            Some(a) => {
                let (s, c) = a.sin_cos();
                DVec3::new(
                    lifted.x * c - lifted.z * s,
                    lifted.y,
                    lifted.x * s + lifted.z * c,
                )
            }
            None => lifted,
        };
        // three's follow and chase offsets are fixed; zoom frames the other modes (G-ORBITAL-GAME-RENDERER-011)
        (center + turned, center)
    } else {
        let size = (span_x * cell).max(span_z * cell).max(4.0);
        let d = size / zoom.unwrap_or(1.0);
        let (cx, cz) = (center.x, center.z);
        let framed = match mode {
            "isometric" => DVec3::new(cx + d, d * 0.8, cz + d),
            "top-down" => DVec3::new(cx, d * 2.0, cz + d * 0.35),
            "front" => DVec3::new(cx, d * 0.32, cz + d * 1.15),
            _ => DVec3::new(cx + d, d, cz + d),
        };
        let base = match elevation.map(|el| el.clamp(0.0, FRAC_PI_2 - 0.1)) {
            None => framed,
            // three's perspective formula; the other modes keep their horizontal offset and take the angle over it
            Some(el) if mode == "perspective" => DVec3::new(cx + d, d * el.tan(), cz + d),
            Some(el) => {
                let horizontal = (framed.x - cx).hypot(framed.z - cz);
                DVec3::new(framed.x, horizontal * el.tan(), framed.z)
            }
        };
        let posed = match azimuth.filter(|a| *a != 0.0) {
            None => base,
            Some(a) => {
                let (ox, oz) = (base.x - cx, base.z - cz);
                let (s, c) = a.sin_cos();
                DVec3::new(cx + ox * c - oz * s, base.y, cz + ox * s + oz * c)
            }
        };
        (orbit_controls_pose(posed, center), center)
    };
    // an authored `pos` places the eye itself, looking at the framed point
    let eye = pos.map(world).unwrap_or(eye);
    Ok(Camera {
        eye: eye.as_vec3().to_array(),
        target: look.as_vec3().to_array(),
        up: camera_up(look - eye, roll).as_vec3().to_array(),
        projection,
        near: 0.1,
        far: 1000.0,
    })
}

fn projection(c: &Fields, cell: f64, path: &str) -> Result<Projection, CanvasSceneError> {
    let fov = opt_number(c, "fov", path)?;
    let height = opt_number(c, "height", path)?;
    match present(c, "projection").map(Value::as_str) {
        None | Some(Some("perspective")) => {
            if height.is_some() {
                return Err(bad(
                    "canvas.camera.height",
                    "only an orthographic camera spans a height",
                ));
            }
            let fov = fov.unwrap_or(45.0);
            if !(fov > 0.0 && fov < 180.0) {
                return Err(bad(
                    "canvas.camera.fov",
                    format!("{fov} is outside (0, 180)"),
                ));
            }
            Ok(Projection::Perspective {
                fov_y_degrees: fov as f32,
            })
        }
        Some(Some("orthographic")) => {
            if fov.is_some() {
                return Err(bad(
                    "canvas.camera.fov",
                    "an orthographic camera has no field of view",
                ));
            }
            match height {
                Some(h) if h > 0.0 => Ok(Projection::Orthographic {
                    height: (h * cell) as f32,
                }),
                _ => Err(bad(
                    "canvas.camera.height",
                    "an orthographic camera needs the height it spans, above zero",
                )),
            }
        }
        Some(_) => Err(bad(
            "canvas.camera.projection",
            "not a declared projection (perspective, orthographic)",
        )),
    }
}

/// The view's up: the sky, or the far side of the ground for a camera looking straight down (up for one looking
/// straight up is the near side), leaned to the right by `roll` radians.
fn camera_up(forward: DVec3, roll: f64) -> DVec3 {
    let forward = forward.normalize_or_zero();
    let upright = if forward.cross(DVec3::Y).length() < 1e-6 && forward != DVec3::ZERO {
        DVec3::new(0.0, 0.0, forward.y.signum())
    } else {
        DVec3::Y
    };
    if roll == 0.0 {
        return upright;
    }
    let (sin, cos) = roll.sin_cos();
    upright * cos + forward.cross(upright) * sin + forward * (forward.dot(upright) * (1.0 - cos))
}

/// `OrbitControls.update()` at rest (three-stdlib): polar angle capped at π/2 − 0.1, `makeSafe`, distance in [2, 100].
pub(super) fn orbit_controls_pose(position: DVec3, target: DVec3) -> DVec3 {
    const EPS: f64 = 0.000001;
    let offset = position - target;
    let radius = offset.length();
    let (theta, phi) = if radius == 0.0 {
        (0.0, 0.0)
    } else {
        (
            offset.x.atan2(offset.z),
            (offset.y / radius).clamp(-1.0, 1.0).acos(),
        )
    };
    let phi = phi
        .clamp(0.0, FRAC_PI_2 - 0.1)
        .clamp(EPS, std::f64::consts::PI - EPS);
    let radius = radius.clamp(2.0, 100.0);
    let ring = phi.sin() * radius;
    target + DVec3::new(ring * theta.sin(), phi.cos() * radius, ring * theta.cos())
}

pub(super) fn fog(fields: Option<&Fields>, cell: f64) -> Result<Option<Fog>, CanvasSceneError> {
    let Some(f) = fields else { return Ok(None) };
    let path = "canvas.fog";
    check_keys(f, &["color", "near", "far"], path)?;
    let number = |key: &str| -> Result<f64, CanvasSceneError> {
        opt_number(f, key, path)?.ok_or_else(|| bad(&join(path, key), "is required"))
    };
    let (near, far) = (number("near")?, number("far")?);
    if near < 0.0 {
        return Err(bad("canvas.fog.near", format!("{near} is negative")));
    }
    if far <= near {
        return Err(bad("canvas.fog.far", format!("{far} is not beyond near {near}")));
    }
    let color = opt_rgb(f, "color", path)?.ok_or_else(|| bad("canvas.fog.color", "is required"))?;
    Ok(Some(Fog {
        color,
        near: (near * cell) as f32,
        far: (far * cell) as f32,
    }))
}

/// `lighting.environment`: "room", "none", or a picture of all directions.
pub(super) fn environment(lighting: &Fields) -> Result<Option<EnvironmentKind>, CanvasSceneError> {
    let path = "canvas.lighting.environment";
    if let Some(Value::Object(e)) = present(lighting, "environment") {
        check_keys(e, &["map", "strength", "turn"], path)?;
        let map = match opt_str(e, "map", path)? {
            Some(url) if !url.is_empty() => url.to_owned(),
            _ => return Err(bad(&join(path, "map"), "is required")),
        };
        let strength = opt_number(e, "strength", path)?.unwrap_or(1.0);
        if strength <= 0.0 {
            return Err(bad(&join(path, "strength"), "must be above 0"));
        }
        return Ok(Some(EnvironmentKind::Picture {
            map,
            strength: strength as f32,
            turn: opt_number(e, "turn", path)?.unwrap_or(0.0) as f32,
        }));
    }
    match opt_str(lighting, "environment", "canvas.lighting")? {
        None | Some("none") => Ok(None),
        Some("room") => Ok(Some(EnvironmentKind::Room)),
        Some(_) => Err(bad(path, "must be room, none or a picture { map, strength, turn }")),
    }
}

pub(super) fn sky(fields: Option<&Fields>) -> Result<Option<Sky>, CanvasSceneError> {
    let Some(f) = fields else { return Ok(None) };
    let path = "canvas.background";
    check_keys(f, &["top", "bottom"], path)?;
    let colour = |key: &str| -> Result<[f32; 4], CanvasSceneError> {
        let value = present(f, key).ok_or_else(|| bad(&join(path, key), "is required"))?;
        rgba(value, &join(path, key))
    };
    Ok(Some(Sky {
        top: colour("top")?,
        bottom: colour("bottom")?,
    }))
}

pub(super) fn lights(
    fields: Option<&Fields>,
    shadows: bool,
    theme: &SceneTheme,
    place: Placement,
) -> Result<(Lights, ToneMapping), CanvasSceneError> {
    let empty = Fields::new();
    let l = fields.unwrap_or(&empty);
    let path = "canvas.lighting";
    check_keys(
        l,
        &[
            "ambient",
            "directional",
            "hemisphere",
            "points",
            "bounce",
            "environment",
            "toneMapping",
        ],
        path,
    )?;
    let tone_mapping = match opt_str(l, "toneMapping", path)? {
        None | Some("aces") => ToneMapping::Aces,
        Some("none") => ToneMapping::None,
        Some(_) => return Err(bad("canvas.lighting.toneMapping", "must be aces or none")),
    };

    let ambient = opt_object(l, "ambient", path)?.unwrap_or(&empty);
    let ambient_path = "canvas.lighting.ambient";
    check_keys(ambient, &["intensity", "color", "position"], ambient_path)?;
    if present(ambient, "position").is_some() {
        return Err(bad(
            "canvas.lighting.ambient.position",
            "an ambient light has no position (the three host ignores it)",
        ));
    }
    let ambient = AmbientLight {
        color: opt_rgb(ambient, "color", ambient_path)?.unwrap_or([1.0; 3]),
        intensity: opt_number(ambient, "intensity", ambient_path)?
            .map_or(theme.ambient, |v| v as f32),
    };

    let directional = opt_object(l, "directional", path)?.unwrap_or(&empty);
    let dir_path = "canvas.lighting.directional";
    check_keys(
        directional,
        &["intensity", "color", "position", "target", "shadowExtent"],
        dir_path,
    )?;
    let extent = match opt_number(directional, "shadowExtent", dir_path)? {
        None => 5.0,
        Some(e) if e > 0.0 => (e * place.cell) as f32,
        Some(e) => {
            return Err(bad(
                "canvas.lighting.directional.shadowExtent",
                format!("{e} must be above zero"),
            ))
        }
    };
    let directional = DirectionalLight {
        position: match present(directional, "position") {
            Some(v) => f32x3(triple(v, "canvas.lighting.directional.position")?),
            None => [10.0, 20.0, 10.0],
        },
        // the same space as `position`
        target: match present(directional, "target") {
            Some(v) => f32x3(triple(v, "canvas.lighting.directional.target")?),
            None => [0.0; 3],
        },
        color: match opt_rgb(directional, "color", dir_path)? {
            Some(color) => color,
            None => rgb(
                &Value::String(theme.key_color.clone()),
                "theme --light-key-color",
            )?,
        },
        intensity: opt_number(directional, "intensity", dir_path)?.map_or(theme.key, |v| v as f32),
        shadow: shadows.then_some(ShadowSettings {
            map_size: 2048,
            bias: -0.0004,
            normal_bias: 0.04,
            extent,
            near: 0.5,
            far: 500.0,
        }),
    };

    let hemisphere = opt_object(l, "hemisphere", path)?.unwrap_or(&empty);
    let hemi_path = "canvas.lighting.hemisphere";
    check_keys(
        hemisphere,
        &["intensity", "color", "groundColor"],
        hemi_path,
    )?;
    let hemisphere = HemisphereLight {
        sky: match opt_rgb(hemisphere, "color", hemi_path)? {
            Some(c) => c,
            None => rgb(&Value::String("#87ceeb".into()), "hemisphere default")?,
        },
        ground: match opt_rgb(hemisphere, "groundColor", hemi_path)? {
            Some(c) => c,
            None => rgb(&Value::String("#362d1d".into()), "hemisphere default")?,
        },
        intensity: opt_number(hemisphere, "intensity", hemi_path)?.map_or(0.3, |v| v as f32),
    };

    let mut points = Vec::new();
    if let Some(list) = present(l, "points") {
        let list = list
            .as_array()
            .ok_or_else(|| bad("canvas.lighting.points", "must be an array"))?;
        for (i, point) in list.iter().enumerate() {
            let p_path = format!("canvas.lighting.points[{i}]");
            let p = point
                .as_object()
                .ok_or_else(|| bad(&p_path, "must be an object"))?;
            check_keys(
                p,
                &["intensity", "color", "position", "distance", "decay", "castShadow", "shadowSize", "lightSize"],
                &p_path,
            )?;
            let position = present(p, "position")
                .ok_or_else(|| bad(&join(&p_path, "position"), "is required"))?;
            let distance = opt_number(p, "distance", &p_path)?.map_or(0.0, |v| (v * place.cell) as f32);
            let casts = opt_bool(p, "castShadow", &p_path)?.unwrap_or(false);
            let size = opt_number(p, "shadowSize", &p_path)?;
            if size.is_some_and(|v| !(64.0..=4096.0).contains(&v) || v.fract() != 0.0) {
                return Err(bad(&join(&p_path, "shadowSize"), "must be a whole number from 64 to 4096"));
            }
            if casts && (size.is_none() || distance <= 0.0) {
                return Err(bad(&p_path, "casts shadows, so it needs a shadowSize and a distance above 0"));
            }
            let light_size = above_zero(p, "lightSize", &p_path)?;
            if light_size.is_some() && !casts {
                return Err(bad(&join(&p_path, "lightSize"), "softens shadows, so it needs castShadow"));
            }
            let cell = place.cell as f32;
            points.push(PointLight {
                position: f32x3(
                    place
                        .world(triple(position, &join(&p_path, "position"))?)
                        .to_array(),
                ),
                color: opt_rgb(p, "color", &p_path)?.unwrap_or([1.0; 3]),
                intensity: opt_number(p, "intensity", &p_path)?.map_or(1.0, |v| v as f32),
                distance,
                decay: opt_number(p, "decay", &p_path)?.map_or(2.0, |v| v as f32),
                shadow: size.filter(|_| casts && shadows).map(|size| PointShadow {
                    map_size: size as u32,
                    light_size: light_size.unwrap_or(0.0) * cell,
                    bias: 0.015 * cell,
                    near: 0.05 * cell,
                    far: distance,
                }),
            });
        }
    }
    let bounce = match opt_object(l, "bounce", path)? {
        None => None,
        Some(b) => {
            let path = "canvas.lighting.bounce";
            check_keys(b, &["from", "to", "points"], path)?;
            let three = |key: &str| -> Result<[f64; 3], CanvasSceneError> {
                let value = present(b, key).ok_or_else(|| bad(&join(path, key), "is required"))?;
                triple(value, &join(path, key))
            };
            let (from, to) = (place.world(three("from")?).to_array(), place.world(three("to")?).to_array());
            let (low, high): ([f32; 3], [f32; 3]) =
                (std::array::from_fn(|i| from[i].min(to[i]) as f32), std::array::from_fn(|i| from[i].max(to[i]) as f32));
            if (0..3).any(|i| high[i] <= low[i]) {
                return Err(bad(&join(path, "to"), "must lie apart from `from` along every edge"));
            }
            let along = three("points")?;
            if along.iter().any(|n| n.fract() != 0.0 || *n < 2.0) || along.iter().product::<f64>() > 256.0 {
                return Err(bad(&join(path, "points"), "must be whole numbers from 2 up, at most 256 points in all"));
            }
            Some(Bounce { low, high, points: along.map(|n| n as u32) })
        }
    };
    Ok((
        Lights {
            bounce,
            ambient: Some(ambient),
            hemisphere: Some(hemisphere),
            directional: Some(directional),
            points,
        },
        tone_mapping,
    ))
}
