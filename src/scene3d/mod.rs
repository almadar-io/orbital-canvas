//! Real 3D: the retained scene as data ([`model`], [`geometry`], the camera and its input) from
//! `orbital-canvas-base`, glTF models and labels from `orbital-canvas-paint`, and the GPU renderer ([`render`]) from
//! `orbital-canvas-render`.

pub use orbital_canvas_base::scene3d::*;
pub use orbital_canvas_paint::scene3d::{gltf, label};
pub use orbital_canvas_render::scene3d::{
    environment, glow, mipmap, post, render, transmission, Render3DError, Renderer3D,
};

/// What a pointer release did, for the host to emit.
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Released {
    // `f64`: the wire has always carried the `f32` position widened.
    Unit { id: String, x: f64, z: f64 },
    Tile { x: i64, z: i64 },
    Select { id: Option<String> },
    Move { id: String, x: i64, y: i64 },
    /// A click on a learning canvas's mesh: the pattern's `{ id, index }` payload.
    Shape(serde_json::Value),
}

impl From<Pick> for Released {
    fn from(pick: Pick) -> Self {
        match pick {
            Pick::Unit { id, x, z } => Released::Unit { id, x: f64::from(x), z: f64::from(z) },
            Pick::Tile { x, z } => Released::Tile { x, z },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_release_answer_keeps_its_wire_bytes() {
        let cases: [(Option<Released>, &str); 7] = [
            (
                Some(Pick::Unit { id: "u".into(), x: 0.1, z: 2.0 }.into()),
                r#"{"unit":{"id":"u","x":0.10000000149011612,"z":2.0}}"#,
            ),
            (Some(Pick::Tile { x: 3, z: -4 }.into()), r#"{"tile":{"x":3,"z":-4}}"#),
            (Some(Released::Select { id: Some("a".into()) }), r#"{"select":{"id":"a"}}"#),
            (Some(Released::Select { id: None }), r#"{"select":{"id":null}}"#),
            (Some(Released::Move { id: "a".into(), x: 1, y: 2 }), r#"{"move":{"id":"a","x":1,"y":2}}"#),
            (
                Some(Released::Shape(serde_json::json!({ "id": "n", "index": 0 }))),
                r#"{"shape":{"id":"n","index":0}}"#,
            ),
            (None, "null"),
        ];
        for (released, wire) in cases {
            assert_eq!(serde_json::to_string(&released).unwrap(), wire);
        }
    }
}
