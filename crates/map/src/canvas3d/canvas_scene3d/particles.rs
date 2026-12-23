//! `draw-emitter` in a 3D scene: the 2D emitter's particles, each painting its flat template around a point in the
//! world, turned to the camera or laid on the floor. Lengths are scene units.

use super::*;
use glam::DMat3;

const EMITTER_KEYS: &[&str] = &[
    "type",
    "id",
    "position",
    "orientation",
    "template",
    "area",
    "ease",
    "sizeJitter",
    "align",
    "stretch",
    "rate",
    "burst",
    "lifetime",
    "spread",
    "speed",
    "gravity",
    "seed",
    "startMs",
    "over",
];

/// The rotation that carries local X/Y onto the camera's right and up.
pub(super) fn facing(camera: &Camera) -> DMat4 {
    let v = |a: [f32; 3]| DVec3::new(a[0].into(), a[1].into(), a[2].into());
    let forward = (v(camera.target) - v(camera.eye)).normalize_or_zero();
    let right = forward.cross(v(camera.up)).normalize_or_zero();
    DMat4::from_mat3(DMat3::from_cols(right, right.cross(forward), -forward))
}

impl Walk<'_> {
    pub(super) fn emitter(
        &mut self,
        node: &Value,
        f: &Fields,
        path: &str,
        parent: DMat4,
        place: Placement,
        opacity: f64,
    ) -> Result<(), CanvasSceneError> {
        check_keys(f, EMITTER_KEYS, path)?;
        let flat = match opt_str(f, "orientation", path)? {
            None | Some("camera") => false,
            Some("floor") => true,
            Some(_) => return Err(bad(&join(path, "orientation"), "must be camera or floor")),
        };
        let origin = required_pos(f, path)?;
        let now = self.paint_clock();
        let particles = crate::emitter::expand(node, now)
            .map_err(|e| bad(&join(path, e.field), e.detail))?;
        self.animated |= crate::emitter::any_live(node, now);
        let cell = place.cell;
        let scale_of_parent = parent.x_axis.truncate().length();
        for (i, particle) in particles.iter().enumerate() {
            let at = format!("{path}.particles[{i}]");
            let num = |key: &str| {
                particle
                    .group
                    .get(key)
                    .and_then(Value::as_f64)
                    .ok_or_else(|| bad(&join(&at, key), "is not a number"))
            };
            let axis = |key: &str| {
                particle
                    .group
                    .get("position")
                    .and_then(|p| p.get(key))
                    .and_then(Value::as_f64)
                    .ok_or_else(|| bad(&join(&at, "position"), "is not {x, y}"))
            };
            // across and down from the emitter, as the 2D painter reads them
            let (u, v) = (axis("x")? - origin[0], axis("y")? - origin[1]);
            let (center, orient) = if flat {
                let p = place.world(origin) + DVec3::new(u * cell, 0.0, v * cell);
                (parent.transform_point3(p), lay_flat())
            } else {
                let offset = self
                    .facing
                    .transform_vector3(DVec3::new(u * cell, -v * cell, 0.0));
                (
                    parent.transform_point3(place.world(origin)) + offset * scale_of_parent,
                    self.facing,
                )
            };
            // template items are placed on the ground around the particle; `lay_flat` undone, they lie in local XY
            let model = DMat4::from_translation(center)
                * orient
                * DMat4::from_rotation_z(-num("rotate")?)
                * DMat4::from_scale(DVec3::splat(num("scale")? * scale_of_parent))
                * lay_flat().inverse();
            let first = self.meshes.len();
            let opacity = num("opacity")? * opacity;
            for (k, item) in particle.items.iter().enumerate() {
                let item_path = format!("{path}.template[{k}]");
                self.drawable(item, &item_path, model, place.inner(), opacity)?;
            }
            if self.meshes[first..]
                .iter()
                .any(|m| !matches!(m.material.kind, MaterialKind::Flat(_)))
            {
                return Err(bad(
                    &join(path, "template"),
                    "a particle paints flat drawables (shapes, sprites, text)",
                ));
            }
        }
        Ok(())
    }
}
