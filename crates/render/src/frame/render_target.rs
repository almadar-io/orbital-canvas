//! Render targets (rasm floor contract 14.7): a [`DrawCommand::Target`] paints its children into an offscreen
//! texture, a `Sprite` with `texture: "target:<id>"` paints it, and an SDF material samples it as `target_a`.
//!
//! A target is painted where it stands in the command list. A reader resolved before its writer reads the texture
//! the writer left in the previous frame (the store keeps two textures per target and flips on each repaint); a
//! reader after it reads this frame's. A cycle of readers is refused when the scene is mapped.

use orbital_canvas_base::packet::DrawCommand;
use orbital_canvas_base::targets::{has_live_material, hash_commands, reads};
use std::collections::HashMap;
use std::hash::{Hash, Hasher};

/// The pixel density a texture of logical size `points` is painted at within the device's `limit` per side: `density`,
/// lowered until the longest side fits, never below one pixel per point.
pub fn density_within(points: (u32, u32), density: f32, limit: u32) -> f32 {
    let density = if density.is_finite() && density > 0.0 { density } else { 1.0 };
    let longest = points.0.max(points.1).max(1) as f32;
    density.min((limit as f32 / longest).max(1.0))
}

/// The pixel density a picture laid out in `points` is painted at on a surface of `size` pixels: its pixels per point. A
/// picture whose shape is not the surface's (the last layout, drawn once on a surface that was just turned) is
/// stretched over it and painted no denser than its tighter side.
pub fn density_on(size: (u32, u32), points: (f32, f32)) -> f32 {
    let (across, down) = (size.0 as f32 / points.0.max(1.0), size.1 as f32 / points.1.max(1.0));
    if (across - down).abs() * points.1.max(1.0) <= across.max(down) { across } else { across.min(down) }
}

/// A hash of what a target paints: its size, its commands (or the key the walk took of them), the clock when it is live or holds a live material, the
/// font and asset generations, and the version of every target its children read.
pub(crate) fn content_hash(
    width: u32,
    height: u32,
    live: bool,
    commands: &[DrawCommand],
    content: Option<u64>,
    time_ms: f64,
    version_of: &dyn Fn(&str) -> u64,
) -> Option<u64> {
    let mut hasher = orbital_canvas_base::targets::ContentHasher::new();
    (width, height).hash(&mut hasher);
    orbital_canvas_paint::vector::font_generation().hash(&mut hasher);
    orbital_canvas_paint::asset::generation().hash(&mut hasher);
    if live || has_live_material(commands) {
        time_ms.to_bits().hash(&mut hasher);
    }
    for id in reads(commands) {
        (&id, version_of(&id)).hash(&mut hasher);
    }
    match content {
        Some(key) => key.hash(&mut hasher),
        None => hash_commands(commands, &mut hasher).ok()?,
    }
    Some(hasher.finish())
}

/// One texture of a target, with the serial that tells apart two texture generations of the same id.
#[derive(Clone)]
pub(crate) struct TargetTexture {
    pub(crate) texture: wgpu::Texture,
    pub(crate) view: wgpu::TextureView,
    pub(crate) serial: u64,
    pub(crate) width: u32,
    pub(crate) height: u32,
    /// The size the target was declared at, in points; `width`/`height` are its device pixels.
    pub(crate) points: (u32, u32),
}

struct Entry {
    slots: [Option<TargetTexture>; 2],
    current: usize,
    painted_frame: u64,
    hash: u64,
    version: u64,
}

impl Entry {
    fn textures(&self) -> impl Iterator<Item = &wgpu::Texture> {
        self.slots.iter().flatten().map(|slot| &slot.texture)
    }
}

/// A device texture or buffer whose owner let it go. The web backend frees nothing on drop (it waits for the
/// garbage collector), so every owner hands its handles here and [`destroy_retired`] destroys them.
enum Retired {
    Texture(wgpu::Texture),
    Buffer(wgpu::Buffer),
}

struct RetiredList(Vec<Retired>);

// Only reached when a thread ends with handles no renderer swept. wgpu's own thread state may already be gone then,
// and dropping a handle without it aborts the process.
impl Drop for RetiredList {
    fn drop(&mut self) {
        self.0.drain(..).for_each(std::mem::forget);
    }
}

thread_local! {
    // One list for the thread: a picture is built and sent inside one synchronous call, so when the next one
    // begins (on this canvas or another) nothing unsent still names what is here.
    static RETIRED: std::cell::RefCell<RetiredList> = const { std::cell::RefCell::new(RetiredList(Vec::new())) };
}

fn retire(handle: Retired) {
    // a thread that is ending has no list left; its handles drop with it
    let _ = RETIRED.try_with(|list| list.borrow_mut().0.push(handle));
}

pub(crate) fn retire_texture(texture: &wgpu::Texture) {
    retire(Retired::Texture(texture.clone()));
}

pub(crate) fn retire_view(view: &wgpu::TextureView) {
    retire_texture(view.texture());
}

pub(crate) fn retire_buffer(buffer: &wgpu::Buffer) {
    retire(Retired::Buffer(buffer.clone()));
}

/// Call only where every picture built so far has been sent: before a new one, or when a renderer is gone.
pub(crate) fn destroy_retired() {
    let _ = RETIRED.try_with(|list| {
        for handle in list.borrow_mut().0.drain(..) {
            match handle {
                Retired::Texture(texture) => texture.destroy(),
                Retired::Buffer(buffer) => buffer.destroy(),
            }
        }
    });
}

#[cfg(test)]
pub(crate) fn retired_len() -> usize {
    RETIRED.with(|list| list.borrow().0.len())
}

/// The last field of a renderer: destroys what the fields before it retired as they dropped.
#[derive(Default)]
pub(crate) struct Sweep;

impl Drop for Sweep {
    fn drop(&mut self) {
        destroy_retired();
    }
}

/// The targets of one renderer: two textures each, so a reader that resolves before its writer keeps last frame's.
#[derive(Default)]
pub(crate) struct TargetStore {
    entries: HashMap<String, Entry>,
    frame: u64,
    serial: u64,
    /// Textures made so far.
    created: u64,
}

impl TargetStore {
    /// Start a frame: targets the last frame did not paint are dropped.
    pub(crate) fn begin_frame(&mut self) {
        self.frame += 1;
        let frame = self.frame;
        destroy_retired();
        self.entries.retain(|_, e| {
            let kept = e.painted_frame + 1 >= frame;
            if !kept {
                e.textures().for_each(wgpu::Texture::destroy);
            }
            kept
        });
    }

    pub(crate) fn version(&self, id: &str) -> u64 {
        self.entries.get(id).map_or(0, |e| e.version)
    }

    /// The texture a reader resolving now sees: this frame's if the writer already painted, else the last one's.
    pub(crate) fn read(&self, id: &str) -> Option<TargetTexture> {
        let entry = self.entries.get(id)?;
        entry.slots[entry.current].clone()
    }

    /// Whether `id` already holds `hash` at `size`, so it need not repaint; marks it painted this frame if so.
    pub(crate) fn keep(&mut self, id: &str, size: (u32, u32), hash: u64) -> bool {
        let frame = self.frame;
        match self.entries.get_mut(id) {
            Some(e)
                if e.hash == hash
                    && e.slots[e.current]
                        .as_ref()
                        .is_some_and(|t| (t.width, t.height) == size) =>
            {
                e.painted_frame = frame;
                true
            }
            _ => false,
        }
    }

    /// The texture to paint `id` into now: the slot that does not hold what readers resolved earlier saw.
    pub(crate) fn writer(
        &mut self,
        device: &wgpu::Device,
        format: wgpu::TextureFormat,
        id: &str,
        size: (u32, u32),
        points: (u32, u32),
    ) -> TargetTexture {
        let entry = self.entries.entry(id.to_owned()).or_insert(Entry {
            slots: [None, None],
            current: 1,
            painted_frame: 0,
            hash: 0,
            version: 0,
        });
        entry.current ^= 1;
        let slot = entry.current;
        let target = match entry.slots[slot].take() {
            Some(mut kept) if (kept.width, kept.height) == size => {
                self.serial += 1;
                kept.serial = self.serial;
                kept.points = points;
                kept
            }
            stale => {
                self.serial += 1;
                self.created += 1;
                if let Some(old) = stale {
                    retire_texture(&old.texture);
                }
                let texture = device.create_texture(&wgpu::TextureDescriptor {
                    label: Some("render target"),
                    size: wgpu::Extent3d {
                        width: size.0,
                        height: size.1,
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format,
                    usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                        | wgpu::TextureUsages::TEXTURE_BINDING,
                    view_formats: &[],
                });
                let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
                TargetTexture {
                    texture,
                    view,
                    serial: self.serial,
                    width: size.0,
                    height: size.1,
                    points,
                }
            }
        };
        entry.slots[slot] = Some(target.clone());
        target
    }

    #[cfg(test)]
    pub(crate) fn entry_count(&self) -> usize {
        self.entries.len()
    }

    #[cfg(test)]
    pub(crate) fn textures_created(&self) -> u64 {
        self.created
    }

    /// Record that `id` was painted this frame with `hash`.
    pub(crate) fn painted(&mut self, id: &str, hash: u64) {
        if let Some(e) = self.entries.get_mut(id) {
            e.painted_frame = self.frame;
            e.hash = hash;
            e.version += 1;
        }
    }
}

// The web backend frees nothing on drop.
impl Drop for TargetStore {
    fn drop(&mut self) {
        self.entries
            .values()
            .flat_map(Entry::textures)
            .for_each(wgpu::Texture::destroy);
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn a_picture_laid_out_for_the_other_way_up_is_painted_no_denser_than_its_tighter_side() {
        // the phone of 2026-12-28: an upright layout on a surface just turned; 6.09 asked 7800x4875 of a 1280x800 box
        assert_eq!(super::density_on((2340, 1080), (384.0, 750.0)), 1.44);
        assert_eq!(super::density_on((1080, 2340), (832.0, 384.0)), 1080.0 / 832.0);
    }

    #[test]
    fn control_a_picture_of_the_surfaces_shape_keeps_its_exact_width_density() {
        assert_eq!(super::density_on((2340, 1080), (832.0, 384.0)), 2340.0 / 832.0);
        // points are whole, so the sides differ by up to a point
        assert_eq!(super::density_on((1080, 2108), (384.0, 750.0)), 1080.0 / 384.0);
        assert_eq!(super::density_on((64, 64), (0.0, 0.0)), 64.0);
    }

    #[test]
    fn a_texture_that_fits_keeps_its_density() {
        assert_eq!(super::density_within((400, 300), 2.0, 2048), 2.0);
    }

    #[test]
    fn a_texture_too_long_for_the_device_is_painted_at_a_density_that_fits() {
        let density = super::density_within((383, 834), 2.625, 2048);
        assert!((834.0 * density).round() <= 2048.0, "{density}");
        assert!(density > 2.4, "control: no lower than it must be ({density})");
    }

    #[test]
    fn edge_density_never_drops_below_one_pixel_per_point_and_a_bad_density_is_one() {
        assert_eq!(super::density_within((5000, 10), 2.0, 2048), 1.0);
        assert_eq!(super::density_within((10, 10), f32::NAN, 2048), 1.0);
        assert_eq!(super::density_within((10, 10), 0.0, 2048), 1.0);
    }

    use super::*;
    use orbital_canvas_base::targets::fixtures::*;

    #[test]
    fn the_content_hash_follows_children_size_clock_and_read_versions() {
        let kids = vec![sprite("target:x")];
        let v0 = |_: &str| 0u64;
        let base = content_hash(8, 8, false, &kids, None, 0.0, &v0).unwrap();
        assert_eq!(
            base,
            content_hash(8, 8, false, &kids, None, 99.0, &v0).unwrap(),
            "control: a still target ignores the clock"
        );
        assert_ne!(
            base,
            content_hash(9, 8, false, &kids, None, 0.0, &v0).unwrap(),
            "size"
        );
        assert_ne!(
            base,
            content_hash(8, 8, true, &kids, None, 99.0, &v0).unwrap(),
            "live reads the clock"
        );
        assert_ne!(
            base,
            content_hash(8, 8, false, &kids, None, 0.0, &|_: &str| 1u64).unwrap(),
            "a read target's version"
        );
        let live_kids = vec![material_shape(&[], true)];
        assert_ne!(
            content_hash(8, 8, false, &live_kids, None, 1.0, &v0).unwrap(),
            content_hash(8, 8, false, &live_kids, None, 2.0, &v0).unwrap(),
            "a live material reads the clock"
        );
    }

    #[test]
    fn a_content_key_the_walk_computed_stands_for_the_children_without_hashing_them_again() {
        let v0 = |_: &str| 0u64;
        let one = vec![sprite("tile-a")];
        let other = vec![sprite("tile-b")];
        assert_eq!(
            content_hash(8, 8, false, &one, Some(7), 0.0, &v0).unwrap(),
            content_hash(8, 8, false, &other, Some(7), 0.0, &v0).unwrap(),
            "the key stands for the children"
        );
        assert_ne!(
            content_hash(8, 8, false, &one, Some(7), 0.0, &v0).unwrap(),
            content_hash(8, 8, false, &one, Some(8), 0.0, &v0).unwrap(),
            "another key is other content"
        );
        assert_ne!(
            content_hash(8, 8, false, &one, None, 0.0, &v0).unwrap(),
            content_hash(8, 8, false, &other, None, 0.0, &v0).unwrap(),
            "control: with no key the children are hashed"
        );
        let live_kids = vec![material_shape(&[], true)];
        assert_ne!(
            content_hash(8, 8, false, &live_kids, Some(7), 1.0, &v0).unwrap(),
            content_hash(8, 8, false, &live_kids, Some(7), 2.0, &v0).unwrap(),
            "a live material still reads the clock"
        );
        assert_ne!(
            content_hash(8, 8, false, &[sprite("target:x")], Some(7), 0.0, &v0).unwrap(),
            content_hash(
                8,
                8,
                false,
                &[sprite("target:x")],
                Some(7),
                0.0,
                &|_: &str| 1u64
            )
            .unwrap(),
            "a read target's version still counts"
        );
    }
}
