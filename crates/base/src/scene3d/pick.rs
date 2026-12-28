//! Which drawable of an embedded 3D scene lies under a point of its rect: the pointer's ray against each mesh's
//! world-space bounding box, and where the same ray meets the ground. A snapshot of one frame's scene, kept by the
//! pointer region that shows it.

use super::camera::camera_view_projection;
use super::model::{Camera, MaterialKind, MeshInstance, Scene3D};
use glam::{Mat4, Vec3};
use std::sync::{Arc, Mutex, PoisonError};

#[derive(Debug, Clone, PartialEq)]
struct PickBox {
    id: Option<String>,
    min: Vec3,
    max: Vec3,
}

fn turns_to_camera(mesh: &MeshInstance) -> bool {
    matches!(mesh.material.kind, MaterialKind::Flat(flat) if flat.billboard)
}

/// One frame of a 3D scene reduced to what picking reads. The boxes are measured at the first pick: most frames are
/// never pointed at.
#[derive(Debug)]
pub struct ScenePicker {
    camera: Mutex<Camera>,
    cell: f32,
    min_x: f32,
    min_z: f32,
    meshes: Vec<MeshInstance>,
    /// Whether a mesh turns to the camera, so its box does too.
    turns: bool,
    boxes: Mutex<Option<Arc<Vec<PickBox>>>>,
}

impl PartialEq for ScenePicker {
    fn eq(&self, other: &Self) -> bool {
        (self.camera(), self.cell, self.min_x, self.min_z)
            == (other.camera(), other.cell, other.min_x, other.min_z)
            && self.meshes == other.meshes
    }
}

/// What lies under the point: the id of the nearest drawable (`None` when the ray meets none, or the one it meets
/// carries no id and has no enclosing id) and where the ray meets the ground, in the scene's authored units.
#[derive(Debug, Clone, PartialEq)]
pub struct Picked {
    pub id: Option<String>,
    pub ground: Option<[f32; 2]>,
}

impl ScenePicker {
    pub fn new(scene: &Scene3D) -> Self {
        Self {
            camera: Mutex::new(scene.camera),
            cell: scene.interaction.cell.max(f32::EPSILON),
            min_x: scene.interaction.min_x,
            min_z: scene.interaction.min_z,
            meshes: scene.meshes.clone(),
            turns: scene.meshes.iter().any(turns_to_camera),
            boxes: Mutex::new(None),
        }
    }

    fn camera(&self) -> Camera {
        *self.camera.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// The scene is drawn from `camera` now: a later pick looks from there.
    pub fn aim(&self, camera: Camera) {
        let mut held = self.camera.lock().unwrap_or_else(PoisonError::into_inner);
        if *held != camera {
            *held = camera;
            if self.turns {
                *self.boxes.lock().unwrap_or_else(PoisonError::into_inner) = None;
            }
        }
    }

    fn boxes(&self, camera: Camera) -> Arc<Vec<PickBox>> {
        let mut boxes = self.boxes.lock().unwrap_or_else(PoisonError::into_inner);
        Arc::clone(boxes.get_or_insert_with(|| Arc::new(self.measure(camera))))
    }

    fn measure(&self, camera: Camera) -> Vec<PickBox> {
        let eye_view = Mat4::look_at_rh(
            Vec3::from(camera.eye),
            Vec3::from(camera.target),
            Vec3::from(camera.up),
        );
        let (right, up) = (eye_view.row(0).truncate(), eye_view.row(1).truncate());
        self.meshes
            .iter()
            .filter_map(|mesh| {
                let model = Mat4::from_cols_array(&mesh.transform);
                let billboard = turns_to_camera(mesh);
                let (origin, sx, sy) = (
                    model.w_axis.truncate(),
                    model.x_axis.truncate().length(),
                    model.y_axis.truncate().length(),
                );
                let mut bounds: Option<(Vec3, Vec3)> = None;
                // a skin that cannot be posed is refused where the frame is drawn, and nothing is there to pick
                let shape = mesh.posed().ok()?;
                for position in &shape.positions {
                    let local = Vec3::from(*position);
                    let world = if billboard {
                        origin + right * (local.x * sx) + up * (local.y * sy)
                    } else {
                        model.transform_point3(local)
                    };
                    bounds = Some(match bounds {
                        None => (world, world),
                        Some((lo, hi)) => (lo.min(world), hi.max(world)),
                    });
                }
                bounds.map(|(min, max)| PickBox {
                    id: mesh.id.clone(),
                    min,
                    max,
                })
            })
            .collect()
    }

    /// The pick at (`x`, `y`) inside a rect of `width` by `height`, measured from the rect's top-left.
    pub fn pick(&self, width: f32, height: f32, x: f32, y: f32) -> Option<Picked> {
        if !(width > 0.0 && height > 0.0) {
            return None;
        }
        let camera = self.camera();
        let inverse = camera_view_projection(&camera, width / height).inverse();
        let ndc = (2.0 * x / width - 1.0, 1.0 - 2.0 * y / height);
        let near = inverse.project_point3(Vec3::new(ndc.0, ndc.1, 0.0));
        let far = inverse.project_point3(Vec3::new(ndc.0, ndc.1, 1.0));
        let direction = (far - near).normalize_or_zero();
        if direction == Vec3::ZERO {
            return None;
        }
        let boxes = self.boxes(camera);
        let nearest = boxes
            .iter()
            .filter_map(|b| ray_box(near, direction, b.min, b.max).map(|t| (t, b)))
            .min_by(|a, b| a.0.total_cmp(&b.0));
        let ground = (direction.y.abs() > 1e-6)
            .then(|| -near.y / direction.y)
            .filter(|t| *t > 0.0)
            .map(|t| {
                let p = near + direction * t;
                [p.x / self.cell + self.min_x, p.z / self.cell + self.min_z]
            });
        Some(Picked {
            id: nearest.and_then(|(_, b)| b.id.clone()),
            ground,
        })
    }
}

/// Slab test; the distance along the ray to where it enters the box (zero from inside).
fn ray_box(origin: Vec3, direction: Vec3, min: Vec3, max: Vec3) -> Option<f32> {
    let (mut near, mut far) = (0.0_f32, f32::INFINITY);
    for axis in 0..3 {
        let (o, d, lo, hi) = (origin[axis], direction[axis], min[axis], max[axis]);
        if d.abs() < 1e-9 {
            if o < lo || o > hi {
                return None;
            }
            continue;
        }
        let (t0, t1) = ((lo - o) / d, (hi - o) / d);
        near = near.max(t0.min(t1));
        far = far.min(t0.max(t1));
        if near > far {
            return None;
        }
    }
    Some(near)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scene3d::geometry;
    use crate::scene3d::model::*;

    fn boxes_in_a_line() -> Scene3D {
        let boxed = |z: f32, id: &str| MeshInstance {
            mesh: geometry::cuboid(2.0, 2.0, 2.0).unwrap().into(),
            pose: Vec::new(),
            transform: Mat4::from_translation(Vec3::new(0.0, 1.0, z)).to_cols_array(),
            material: Material::default(),
            cast_shadow: false,
            receive_shadow: false,
            id: Some(id.into()),
            glow: None,
            bones: None,
            copies: None,
            points: None,
        };
        Scene3D {
            camera: Camera {
                eye: [0.0, 1.0, 20.0],
                target: [0.0, 1.0, 0.0],
                up: [0.0, 1.0, 0.0],
                projection: Projection::Perspective {
                    fov_y_degrees: 45.0,
                },
                near: 0.1,
                far: 1000.0,
            },
            background: [0.0; 4],
            lights: Lights::default(),
            shadows: false,
            tone_mapping: ToneMapping::None,
            meshes: vec![boxed(-6.0, "far"), boxed(4.0, "near")],
            grid: None,
            interaction: Interaction {
                cell: 1.0,
                ..Default::default()
            },
            animated: false,
            environment: None,
            post: None,
            time: 0.0,
            fog: None,
            sky: None,
            drawing: None,
        }
    }

    #[test]
    fn of_two_boxes_in_a_line_along_the_view_the_nearer_wins() {
        let picker = ScenePicker::new(&boxes_in_a_line());
        let at_centre = picker.pick(400.0, 400.0, 200.0, 200.0).unwrap();
        assert_eq!(at_centre.id.as_deref(), Some("near"));
        let past_the_edge = picker.pick(400.0, 400.0, 5.0, 200.0).unwrap();
        assert_eq!(past_the_edge.id, None);
    }
}
