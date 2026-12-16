//! WGSL a canvas assembles from parts: the SDF material prelude every 2D material is appended to, and the lit 3D
//! pass (with its image-based lighting and transmission) every 3D surface shader is appended to. The mappers check
//! a program's WGSL against these modules before a scene is accepted; the GPU passes compile the same text.

/// The SDF pass's prelude: the `Pixel` a material's `shade` reads.
pub const SDF_PRELUDE: &str = include_str!("sdf.wgsl");
/// The 3D prelude every 3D pass starts with.
pub const PRELUDE_3D: &str = include_str!("prelude.wgsl");
/// The cube-map helpers the environment and its image-based lighting share.
pub const CUBE_UV: &str = include_str!("cube_uv.wgsl");
/// Three's image-based lighting, appended to the lit pass.
pub const IBL: &str = concat!(
    include_str!("cube_uv.wgsl"),
    include_str!("environment_ibl.wgsl")
);
/// Three's transmission, appended after the image-based lighting.
pub const TRANSMISSION: &str = include_str!("transmission.wgsl");

const LIT: &str = include_str!("lit.wgsl");
const SURFACE: &str = include_str!("surface.wgsl");
const PLAIN_SHADE: &str = "\nfn shade(px: Pixel) -> vec4<f32> { return px.color; }\n";

/// A 2D material's whole module: the prelude and the program's WGSL that declares `shade`.
pub fn material_source(wgsl: &str) -> String {
    [SDF_PRELUDE, wgsl].concat()
}

/// The module of an SDF shape without a material.
pub fn plain_material_source() -> String {
    [SDF_PRELUDE, PLAIN_SHADE].concat()
}

/// The lit shader's source: the shared prelude, the lit pass, three's IBL and its transmission.
pub fn lit_source() -> String {
    [PRELUDE_3D, LIT, IBL, TRANSMISSION].concat()
}

/// A 3D shader material's whole module: the lit source (its vertex stage and bindings), the fragment stage that
/// calls `shade`, and the program's WGSL that declares it.
pub fn surface_source(wgsl: &str) -> String {
    [lit_source().as_str(), SURFACE, wgsl].concat()
}

/// The identity of a program's WGSL, read for every material a canvas maps or paints each frame.
pub fn wgsl_key(wgsl: &str) -> u64 {
    xxhash_rust::xxh3::xxh3_64(wgsl.as_bytes())
}

/// A material's WGSL: one text every copy of a command shares, with its [`wgsl_key`] read once when it is made.
#[derive(Clone)]
pub struct Wgsl {
    text: std::sync::Arc<str>,
    key: u64,
}

impl Wgsl {
    pub fn new(text: &str) -> Self {
        Self { key: wgsl_key(text), text: text.into() }
    }

    pub fn key(&self) -> u64 {
        self.key
    }

    pub fn as_str(&self) -> &str {
        &self.text
    }
}

impl std::ops::Deref for Wgsl {
    type Target = str;
    fn deref(&self) -> &str {
        &self.text
    }
}

impl PartialEq for Wgsl {
    fn eq(&self, other: &Self) -> bool {
        self.key == other.key && (std::sync::Arc::ptr_eq(&self.text, &other.text) || self.text == other.text)
    }
}

impl std::fmt::Debug for Wgsl {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        std::fmt::Debug::fmt(&*self.text, f)
    }
}

impl From<&str> for Wgsl {
    fn from(text: &str) -> Self {
        Self::new(text)
    }
}

impl serde::Serialize for Wgsl {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(&self.text)
    }
}

impl<'de> serde::Deserialize<'de> for Wgsl {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let text = String::deserialize(deserializer)?;
        Ok(Self::new(&text))
    }
}

/// Whether a 2D material's WGSL makes a module every host runs.
pub fn check_material(wgsl: &str) -> Result<(), String> {
    crate::shader_check::check_module("material", wgsl, || material_source(wgsl))
}

/// Whether a 3D surface shader's WGSL makes a module every host runs: the mapper refuses a scene whose shader does
/// not, so the device never sees it.
pub fn check_surface(wgsl: &str) -> Result<(), String> {
    crate::shader_check::check_module("surface", wgsl, || surface_source(wgsl))
}

#[cfg(test)]
mod wgsl_tests {
    use super::*;

    #[test]
    fn a_wgsl_is_shared_by_its_copies_and_keyed_once() {
        let made = Wgsl::new("fn shade() {}");
        let copy = made.clone();
        assert!(std::sync::Arc::ptr_eq(&made.text, &copy.text), "a copy shares the text");
        assert_eq!(made.key(), wgsl_key("fn shade() {}"));
        assert_eq!(made, Wgsl::new("fn shade() {}"), "equal texts made apart are equal");
        assert_ne!(made, Wgsl::new("fn other() {}"), "control: other text is not");
        let json = serde_json::to_value(&made).unwrap();
        assert_eq!(json, serde_json::json!("fn shade() {}"), "it is written as its text");
        let read: Wgsl = serde_json::from_value(json).unwrap();
        assert_eq!(read.key(), made.key());
    }
}
