//! Geometry made once and drawn many times: every copy shares it, and what a renderer or a picker needs to know about
//! it (its identity, centre and extent) is read from the vertices once, not on every frame.

use super::model::MeshData;
use super::skin::{self, SkinError};
use glam::{Mat4, Vec3, Vec4};
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use std::hash::Hasher;
use std::ops::Deref;
use std::sync::{Arc, OnceLock};

/// Which bones move each vertex, and how much: four per vertex, the weights summing to one.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Influences {
    pub joints: Vec<[u16; 4]>,
    pub weights: Vec<[f32; 4]>,
}

/// An axis-aligned box in the mesh's local space.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Extent {
    pub min: Vec3,
    pub max: Vec3,
}

impl Extent {
    pub fn of(points: impl IntoIterator<Item = Vec3>) -> Option<Self> {
        points.into_iter().fold(None, |acc: Option<Self>, p| {
            Some(acc.map_or(Self { min: p, max: p }, |e| Self {
                min: e.min.min(p),
                max: e.max.max(p),
            }))
        })
    }

    pub fn corners(&self) -> [Vec3; 8] {
        std::array::from_fn(|i| {
            Vec3::new(
                if i & 1 == 0 { self.min.x } else { self.max.x },
                if i & 2 == 0 { self.min.y } else { self.max.y },
                if i & 4 == 0 { self.min.z } else { self.max.z },
            )
        })
    }
}

/// What one bone moves: the box of its vertices as modelled, and its share of the mesh's centre.
#[derive(Debug, Clone, Copy)]
struct BoneReach {
    extent: Option<Extent>,
    centre: Vec4,
}

struct Facts {
    key: u64,
    centre: Vec3,
    extent: Option<Extent>,
    bones: Vec<BoneReach>,
}

struct Shared {
    data: MeshData,
    influences: Option<Influences>,
    facts: OnceLock<Facts>,
}

/// A mesh every copy shares. It reads as its [`MeshData`]; a changed mesh is a new one.
#[derive(Clone)]
pub struct SharedMesh(Arc<Shared>);

impl SharedMesh {
    fn make(data: MeshData, influences: Option<Influences>) -> Self {
        Self(Arc::new(Shared {
            data,
            influences,
            facts: OnceLock::new(),
        }))
    }

    /// A mesh whose vertices follow bones; [`super::model::MeshInstance::pose`] places them.
    pub fn skinned(data: MeshData, influences: Influences) -> Result<Self, SkinError> {
        skin::check_counts(&data, &influences.joints, &influences.weights)?;
        Ok(Self::make(data, Some(influences)))
    }

    pub fn influences(&self) -> Option<&Influences> {
        self.0.influences.as_ref()
    }

    /// The identity of the mesh's content: equal meshes made apart have the same one.
    pub fn key(&self) -> u64 {
        self.facts().key
    }

    /// The mean of the vertices, posed by `pose` when the mesh has bones.
    pub fn centre(&self, pose: &[Mat4]) -> Vec3 {
        let facts = self.facts();
        if pose.is_empty() || facts.bones.is_empty() {
            return facts.centre;
        }
        facts
            .bones
            .iter()
            .zip(pose)
            .fold(Vec3::ZERO, |sum, (bone, m)| {
                sum + (*m * bone.centre).truncate()
            })
    }

    /// A box no vertex leaves, posed by `pose` when the mesh has bones; `None` for a mesh without vertices. A posed
    /// vertex is a weighted mean of its bones' placements, so it stays within the box of all of them.
    pub fn extent(&self, pose: &[Mat4]) -> Option<Extent> {
        let facts = self.facts();
        if pose.is_empty() || facts.bones.is_empty() {
            return facts.extent;
        }
        Extent::of(facts.bones.iter().zip(pose).flat_map(|(bone, m)| {
            bone.extent
                .into_iter()
                .flat_map(|e| e.corners())
                .map(|c| m.transform_point3(c))
        }))
    }

    /// How many bones its weighted joints reach; a pose holds at least as many.
    pub fn bones(&self) -> usize {
        self.facts().bones.len()
    }

    fn facts(&self) -> &Facts {
        self.0
            .facts
            .get_or_init(|| read_facts(&self.0.data, self.0.influences.as_ref()))
    }
}

fn read_facts(data: &MeshData, influences: Option<&Influences>) -> Facts {
    let mut hasher = crate::targets::ContentHasher::new();
    for (count, bytes) in [
        (
            data.positions.len(),
            bytemuck::cast_slice::<[f32; 3], u8>(&data.positions),
        ),
        (data.normals.len(), bytemuck::cast_slice(&data.normals)),
        (data.uvs.len(), bytemuck::cast_slice(&data.uvs)),
        (data.indices.len(), bytemuck::cast_slice(&data.indices)),
    ] {
        hasher.write_usize(count);
        hasher.write(bytes);
    }
    let points = || data.positions.iter().map(|p| Vec3::from(*p));
    let share = 1.0 / data.positions.len().max(1) as f32;
    let mut bones = Vec::new();
    if let Some(Influences { joints, weights }) = influences {
        hasher.write(bytemuck::cast_slice(joints));
        hasher.write(bytemuck::cast_slice(weights));
        let weighted = joints
            .iter()
            .flatten()
            .zip(weights.iter().flatten())
            .filter(|(_, w)| **w != 0.0);
        let last = weighted.map(|(j, _)| *j as usize + 1).max().unwrap_or(0);
        bones = vec![
            BoneReach {
                extent: None,
                centre: Vec4::ZERO
            };
            last
        ];
        for ((p, joints), weights) in points().zip(joints).zip(weights) {
            for (joint, weight) in joints.iter().zip(weights).filter(|(_, w)| **w != 0.0) {
                let bone = &mut bones[*joint as usize];
                bone.centre += p.extend(1.0) * *weight * share;
                bone.extent = Extent::of(
                    bone.extent
                        .into_iter()
                        .flat_map(|e| [e.min, e.max])
                        .chain([p]),
                );
            }
        }
    }
    Facts {
        key: hasher.finish(),
        centre: points().sum::<Vec3>() * share,
        extent: Extent::of(points()),
        bones,
    }
}

impl From<MeshData> for SharedMesh {
    fn from(data: MeshData) -> Self {
        Self::make(data, None)
    }
}

impl Deref for SharedMesh {
    type Target = MeshData;
    fn deref(&self) -> &MeshData {
        &self.0.data
    }
}

impl std::fmt::Debug for SharedMesh {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.0.data.fmt(f)
    }
}

impl PartialEq for SharedMesh {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
            || (self.0.data == other.0.data && self.0.influences == other.0.influences)
    }
}

#[derive(Serialize, Deserialize)]
struct Wire<D> {
    #[serde(flatten)]
    data: D,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    influences: Option<Influences>,
}

impl Serialize for SharedMesh {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        Wire {
            data: &self.0.data,
            influences: self.0.influences.clone(),
        }
        .serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for SharedMesh {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let Wire { data, influences } = Wire::<MeshData>::deserialize(deserializer)?;
        match influences {
            Some(influences) => Self::skinned(data, influences).map_err(serde::de::Error::custom),
            None => Ok(data.into()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scene3d::geometry;

    /// A bar of two boxes: the left follows bone 0, the right bone 1, one shared edge half and half.
    fn arm() -> SharedMesh {
        let data = MeshData {
            positions: vec![
                [-1.0, 0.0, 0.0],
                [0.0, 0.5, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, -0.5, 0.0],
            ],
            normals: vec![[0.0, 0.0, 1.0]; 4],
            uvs: vec![[0.0, 0.0]; 4],
            indices: vec![0, 1, 3, 1, 2, 3],
        };
        let joints = vec![[0, 0, 0, 0], [0, 1, 0, 0], [1, 0, 0, 0], [0, 1, 0, 0]];
        let weights = vec![
            [1.0, 0.0, 0.0, 0.0],
            [0.5, 0.5, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0],
            [0.5, 0.5, 0.0, 0.0],
        ];
        SharedMesh::skinned(data, Influences { joints, weights }).unwrap()
    }

    #[test]
    fn a_copy_shares_the_geometry_and_its_facts() {
        let mesh: SharedMesh = geometry::sphere(1.0, 16, 16).unwrap().into();
        let copy = mesh.clone();
        assert!(std::ptr::eq(
            mesh.positions.as_ptr(),
            copy.positions.as_ptr()
        ));
        assert!(
            mesh.0.facts.get().is_none(),
            "nothing is read before it is asked for"
        );
        let key = mesh.key();
        assert!(
            copy.0.facts.get().is_some(),
            "the copy reads what the first one worked out"
        );
        assert_eq!(copy.key(), key);
    }

    #[test]
    fn equal_meshes_made_apart_have_one_identity_and_a_changed_one_another() {
        let made = || geometry::cuboid(1.0, 2.0, 3.0).unwrap();
        let (a, b): (SharedMesh, SharedMesh) = (made().into(), made().into());
        assert_eq!(a.key(), b.key());
        assert_eq!(a, b);
        let mut moved = made();
        moved.positions[0][0] += 0.25;
        let moved = SharedMesh::from(moved);
        assert_ne!(
            a.key(),
            moved.key(),
            "control: one moved vertex is another mesh"
        );
        assert_ne!(a, moved);
    }

    #[test]
    fn a_posed_meshs_centre_is_its_posed_vertices_mean_and_none_leaves_its_extent() {
        let mesh = arm();
        let pose = [
            Mat4::from_rotation_z(0.4),
            Mat4::from_translation(Vec3::new(2.0, 1.0, -1.0)),
        ];
        let bend = mesh.influences().unwrap();
        let posed = skin::skin_mesh(
            &mesh,
            &bend.joints,
            &bend.weights,
            &pose,
            Mat4::IDENTITY,
            Mat4::IDENTITY,
        )
        .unwrap();
        let mean = posed.positions.iter().map(|p| Vec3::from(*p)).sum::<Vec3>() / 4.0;
        assert!(
            (mesh.centre(&pose) - mean).length() < 1e-5,
            "{} is not {mean}",
            mesh.centre(&pose)
        );
        let extent = mesh.extent(&pose).unwrap();
        for p in &posed.positions {
            let p = Vec3::from(*p);
            assert!(
                p.cmpge(extent.min - 1e-5).all() && p.cmple(extent.max + 1e-5).all(),
                "{p} left {extent:?}"
            );
        }
        assert!(
            extent.max.x > 2.5,
            "control: the pose moved the box: {extent:?}"
        );
        assert_eq!(mesh.extent(&[]).unwrap().max.x, 1.0);
    }

    #[test]
    fn a_mesh_survives_the_wire_with_its_bones() {
        for mesh in [arm(), geometry::cuboid(1.0, 1.0, 1.0).unwrap().into()] {
            let text = serde_json::to_string(&mesh).unwrap();
            assert_eq!(serde_json::from_str::<SharedMesh>(&text).unwrap(), mesh);
        }
    }

    #[test]
    fn influences_that_miss_a_vertex_are_refused() {
        let data = geometry::cuboid(1.0, 1.0, 1.0).unwrap();
        let short = Influences {
            joints: vec![[0; 4]],
            weights: vec![[1.0, 0.0, 0.0, 0.0]],
        };
        assert!(matches!(
            SharedMesh::skinned(data, short),
            Err(SkinError::Count { .. })
        ));
    }
}
