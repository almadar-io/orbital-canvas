//! The 3D scene as data: the model a canvas maps to, its meshes, skins and animation, the camera and its input.

pub mod animation;
pub mod camera;
pub mod geometry;
pub mod mesh;
pub mod model;
pub mod pick;
pub mod skin;
pub mod tessellate;
pub mod view;

pub use camera::{camera_view_projection, view_projection};
pub use mesh::{Extent, Influences, SharedMesh};
pub use model::*;
pub use pick::{Picked, ScenePicker};
pub use view::{Button, Pick, Scene3DView};
