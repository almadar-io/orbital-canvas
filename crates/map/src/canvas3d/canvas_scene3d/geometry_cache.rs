//! Generated mesh geometry kept across scene builds, keyed by the shape and the numbers that make it.

use super::*;
use std::cell::RefCell;
use std::sync::Arc;

/// Scene builds an unused geometry stays cached for.
pub(super) const KEEP_BUILDS: u64 = 120;

#[derive(Clone, PartialEq, Eq, Hash)]
pub(super) struct GeometryKey {
    shape: &'static str,
    params: Vec<u32>,
}

impl GeometryKey {
    pub(super) fn floats(shape: &'static str, params: &[f32]) -> Self {
        Self {
            shape,
            params: params.iter().map(|p| p.to_bits()).collect(),
        }
    }

    pub(super) fn polyhedron(
        positions: &[[f32; 3]],
        indices: &[[u32; 3]],
        uvs: Option<&[[f32; 2]]>,
    ) -> Self {
        let mut params = vec![positions.len() as u32, indices.len() as u32];
        params.extend(positions.iter().flatten().map(|p| p.to_bits()));
        params.extend(indices.iter().flatten());
        params.extend(uvs.into_iter().flatten().flatten().map(|p| p.to_bits()));
        Self {
            shape: "polyhedron",
            params,
        }
    }
}

#[derive(Default)]
pub(super) struct GeometryCache {
    entries: HashMap<GeometryKey, (Arc<MeshData>, u64)>,
    clock: u64,
    #[cfg(test)]
    builds: usize,
}

impl GeometryCache {
    /// Starts a scene build and drops what the last `KEEP_BUILDS` builds did not use.
    pub(super) fn begin_build(&mut self) {
        self.clock += 1;
        let clock = self.clock;
        self.entries
            .retain(|_, (_, used)| clock - *used <= KEEP_BUILDS);
    }

    pub(super) fn get_or_build<E>(
        &mut self,
        key: GeometryKey,
        build: impl FnOnce() -> Result<MeshData, E>,
    ) -> Result<Arc<MeshData>, E> {
        if let Some((mesh, used)) = self.entries.get_mut(&key) {
            *used = self.clock;
            return Ok(mesh.clone());
        }
        let mesh = Arc::new(build()?);
        #[cfg(test)]
        {
            self.builds += 1;
        }
        self.entries.insert(key, (mesh.clone(), self.clock));
        Ok(mesh)
    }

    #[cfg(test)]
    pub(super) fn len(&self) -> usize {
        self.entries.len()
    }

    #[cfg(test)]
    pub(super) fn builds(&self) -> usize {
        self.builds
    }
}

thread_local! {
    static CACHE: RefCell<GeometryCache> = RefCell::new(GeometryCache::default());
}

pub(super) fn with_cache<R>(f: impl FnOnce(&mut GeometryCache) -> R) -> R {
    CACHE.with(|cache| f(&mut cache.borrow_mut()))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cuboid(w: f32) -> Result<MeshData, geometry::GeometryError> {
        geometry::cuboid(w, 1.0, 1.0)
    }

    #[test]
    fn same_dims_share_one_entry() {
        let mut cache = GeometryCache::default();
        let a = cache
            .get_or_build(GeometryKey::floats("box", &[1.0, 1.0, 1.0]), || cuboid(1.0))
            .unwrap();
        let b = cache
            .get_or_build(GeometryKey::floats("box", &[1.0, 1.0, 1.0]), || cuboid(1.0))
            .unwrap();
        assert!(Arc::ptr_eq(&a, &b));
        assert_eq!((cache.len(), cache.builds()), (1, 1));
    }

    #[test]
    fn different_dims_make_a_second_entry() {
        let mut cache = GeometryCache::default();
        cache
            .get_or_build(GeometryKey::floats("box", &[1.0, 1.0, 1.0]), || cuboid(1.0))
            .unwrap();
        cache
            .get_or_build(GeometryKey::floats("box", &[2.0, 1.0, 1.0]), || cuboid(2.0))
            .unwrap();
        assert_eq!((cache.len(), cache.builds()), (2, 2));
    }

    #[test]
    fn building_the_same_scene_twice_generates_once() {
        let scene = serde_json::json!({
            "mode": "3d",
            "drawables": [
                {"type": "draw-mesh", "position": {"x": 0, "y": 0}, "shape": "sphere", "radius": 0.5, "segments": 8},
                {"type": "draw-mesh", "position": {"x": 1, "y": 0}, "shape": "sphere", "radius": 0.5, "segments": 8}
            ]
        });
        let theme = SceneTheme::default();
        scene_from_canvas_node_themed(&scene, 100.0, 100.0, &theme).unwrap();
        let first = with_cache(|c| (c.len(), c.builds()));
        scene_from_canvas_node_themed(&scene, 100.0, 100.0, &theme).unwrap();
        assert_eq!(with_cache(|c| (c.len(), c.builds())), first);
        assert_eq!(first.1, 1);
    }

    #[test]
    fn unused_entry_is_evicted_and_used_one_stays() {
        let mut cache = GeometryCache::default();
        let kept = GeometryKey::floats("box", &[1.0, 1.0, 1.0]);
        let idle = GeometryKey::floats("box", &[2.0, 1.0, 1.0]);
        cache.begin_build();
        cache.get_or_build(kept.clone(), || cuboid(1.0)).unwrap();
        cache.get_or_build(idle, || cuboid(2.0)).unwrap();
        for _ in 0..=KEEP_BUILDS {
            cache.begin_build();
            cache.get_or_build(kept.clone(), || cuboid(1.0)).unwrap();
        }
        assert_eq!((cache.len(), cache.builds()), (1, 2));
    }
}
