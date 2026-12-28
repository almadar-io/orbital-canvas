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

/// What a finished 3D picture is seen through: haze, a lens, a grade, and the picture as a drawing.
pub const LENS: &str = include_str!("lens.wgsl");
const DRAWING: &str = "
@fragment
fn fs_drawing(@builtin(position) clip: vec4<f32>) -> @location(0) vec4<f32> {
  return draw(clip.xy);
}
";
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

/// The module that draws a whole picture its own way: the lens, whose helpers it may call, and the program's WGSL that
/// declares `draw`, the colour of the picture at a pixel.
pub fn drawing_source(wgsl: &str) -> String {
    [LENS, DRAWING, wgsl].concat()
}

/// Whether the WGSL of a drawing makes a module every host runs.
pub fn check_drawing(wgsl: &str) -> Result<(), String> {
    crate::shader_check::check_module("drawing", wgsl, || drawing_source(wgsl))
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
    reads_clock: bool,
}

impl Wgsl {
    pub fn new(text: &str) -> Self {
        Self { key: wgsl_key(text), reads_clock: reads_clock(text), text: text.into() }
    }

    /// Whether the text can draw differently at another instant; see [`reads_clock`].
    pub fn reads_clock(&self) -> bool {
        self.reads_clock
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

/// A 2D material's WGSL keyed once and held once however often equal text arrives: a scene maps every frame, and
/// each node of a changed drawable carries its material's text anew. The renderer checks it ([`check_material`]) when
/// it first draws it, so a scene pays only for the materials it shows.
pub fn held_material(wgsl: &str) -> Wgsl {
    static HELD: std::sync::OnceLock<std::sync::Mutex<std::collections::HashMap<u64, Wgsl>>> =
        std::sync::OnceLock::new();
    let key = wgsl_key(wgsl);
    let held = HELD.get_or_init(Default::default);
    let mut held = held.lock().unwrap_or_else(|p| p.into_inner());
    match held.get(&key) {
        Some(kept) if kept.as_str() == wgsl => kept.clone(),
        _ => {
            let made = Wgsl::new(wgsl);
            held.insert(key, made.clone());
            made
        }
    }
}

/// Whether a surface's WGSL can read the canvas clock: `px.time` and `px.since`, or the `frame.clock` and
/// `object.physical` they come from. One that names none of the four draws the same at every instant.
pub fn reads_clock(wgsl: &str) -> bool {
    wgsl.split(|c: char| !(c.is_alphanumeric() || c == '_'))
        .any(|word| matches!(word, "time" | "since" | "clock" | "physical"))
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
    fn a_surface_reads_the_clock_only_when_its_text_names_one() {
        for (body, moves) in [
            ("px.color", false),
            ("px.color * px.time", true),
            ("px.color * px.since", true),
            ("px.color * frame.clock.x", true),
            ("px.color * object.physical.w", true),
            ("px.color * sometimes", false),
        ] {
            assert_eq!(Wgsl::new(&format!("fn shade(px: Pixel) -> vec4<f32> {{ return {body}; }}")).reads_clock(), moves, "{body}");
        }
    }

    #[test]
    fn a_material_read_again_from_equal_text_shares_the_text_read_before() {
        let shade = "fn shade(px: Pixel) -> vec4<f32> { return px.color * 0.5; }";
        let first = held_material(&String::from(shade));
        let again = held_material(&String::from(shade));
        assert!(std::sync::Arc::ptr_eq(&first.text, &again.text), "equal text made apart is held once");
        assert_eq!(first.key(), wgsl_key(shade));
        let other = held_material("fn shade(px: Pixel) -> vec4<f32> { return px.color; }");
        assert!(!std::sync::Arc::ptr_eq(&first.text, &other.text), "control: other text is its own");
        assert_ne!(first, other);
        assert!(check_material("fn other() -> f32 { return 1.0; }").is_err(), "edge: a missing shade is refused where it draws");
        assert!(check_material("fn other() -> f32 { return 1.0; }").is_err(), "edge: and refused again");
    }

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
