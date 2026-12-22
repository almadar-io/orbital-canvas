//! Real 3D: the retained scene as data ([`model`], [`geometry`], the camera and its input) from
//! `orbital-canvas-base`, glTF models and labels from `orbital-canvas-paint`, and the GPU renderer ([`render`]) from
//! `orbital-canvas-render`.

pub use orbital_canvas_base::scene3d::*;
pub use orbital_canvas_paint::scene3d::{gltf, label};
pub use orbital_canvas_render::scene3d::{
    environment, glow, mipmap, post, render, transmission, Render3DError, Renderer3D,
};

#[cfg(any(target_arch = "wasm32", test))]
pub(crate) fn pointer_release(pick: Pick) -> orbital_core_base::canvas_wire::PointerRelease {
    use orbital_core_base::canvas_wire::PointerRelease;
    match pick {
        Pick::Unit { id, x, z } => PointerRelease::Unit { id, x: f64::from(x), z: f64::from(z) },
        Pick::Tile { x, z } => PointerRelease::Tile { x, z },
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use orbital_core_base::canvas_wire::{PointerRelease, ShapeClick};

    #[test]
    fn a_release_answer_keeps_its_wire_bytes() {
        let cases: [(Option<PointerRelease>, &str); 7] = [
            (
                Some(pointer_release(Pick::Unit { id: "u".into(), x: 0.1, z: 2.0 })),
                r#"{"unit":{"id":"u","x":0.10000000149011612,"z":2.0}}"#,
            ),
            (Some(pointer_release(Pick::Tile { x: 3, z: -4 })), r#"{"tile":{"x":3,"z":-4}}"#),
            (Some(PointerRelease::Select { id: Some("a".into()) }), r#"{"select":{"id":"a"}}"#),
            (Some(PointerRelease::Select { id: None }), r#"{"select":{"id":null}}"#),
            (Some(PointerRelease::Move { id: "a".into(), x: 1, y: 2 }), r#"{"move":{"id":"a","x":1,"y":2}}"#),
            (
                Some(PointerRelease::Shape(ShapeClick { id: "n".into(), index: 0 })),
                r#"{"shape":{"id":"n","index":0}}"#,
            ),
            (None, "null"),
        ];
        for (released, wire) in cases {
            assert_eq!(serde_json::to_string(&released).unwrap(), wire);
        }
    }
}
