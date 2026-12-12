//! Font families a theme names with a file: each family name is interned once to a [`TextFamily::Face`] id the
//! painter resolves to that file, falling back to the family's generic face until the file has loaded.

use crate::packet::TextFamily;
use std::sync::{OnceLock, RwLock};

/// One theme family: its CSS name (lower case), the font file URL, the italic file the theme declares for it, and the
/// generic face drawn until it loads.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FaceFile {
    pub name: String,
    pub url: String,
    pub italic_url: Option<String>,
    pub fallback: TextFamily,
}

fn registry() -> &'static RwLock<Vec<FaceFile>> {
    static FACES: OnceLock<RwLock<Vec<FaceFile>>> = OnceLock::new();
    FACES.get_or_init(|| RwLock::new(Vec::new()))
}

/// Register `name` as drawn from `url` (and its italic from `italic_url` when the theme declares one), returning its family. A name already registered keeps its id and takes
/// the new file and fallback, so a theme switch that reuses a family name points it at the new theme's file.
pub fn register_face(
    name: &str,
    url: &str,
    italic_url: Option<&str>,
    fallback: TextFamily,
) -> Option<TextFamily> {
    let name = name.trim().to_ascii_lowercase();
    if name.is_empty() || url.is_empty() {
        return None;
    }
    let mut faces = registry().write().ok()?;
    let entry = FaceFile {
        name: name.clone(),
        url: url.to_string(),
        italic_url: italic_url.filter(|u| !u.is_empty()).map(str::to_string),
        fallback: generic(fallback),
    };
    let id = match faces.iter().position(|f| f.name == name) {
        Some(i) => {
            faces[i] = entry;
            i
        }
        None => {
            faces.push(entry);
            faces.len() - 1
        }
    };
    u16::try_from(id).ok().map(TextFamily::Face)
}

/// The family registered under the CSS family `name`, if any.
pub fn face_named(name: &str) -> Option<TextFamily> {
    let name = name.to_ascii_lowercase();
    let faces = registry().read().ok()?;
    let id = faces.iter().position(|f| f.name == name)?;
    u16::try_from(id).ok().map(TextFamily::Face)
}

/// Every registered theme face file URL, italic files included.
pub fn face_urls() -> Vec<String> {
    registry()
        .read()
        .map(|faces| {
            faces
                .iter()
                .flat_map(|f| std::iter::once(f.url.clone()).chain(f.italic_url.clone()))
                .collect()
        })
        .unwrap_or_default()
}

/// The file behind a [`TextFamily::Face`] id.
pub fn face_file(id: u16) -> Option<FaceFile> {
    registry().read().ok()?.get(usize::from(id)).cloned()
}

/// The generic family a face falls back to; a face never falls back to another face.
fn generic(family: TextFamily) -> TextFamily {
    match family {
        TextFamily::Face(id) => face_file(id).map_or(TextFamily::Sans, |f| f.fallback),
        other => other,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_registered_name_is_one_face_id_and_takes_the_latest_file() {
        let first = register_face(
            "Faces Test Limelight",
            "https://a/one.ttf",
            None,
            TextFamily::Serif,
        )
        .unwrap();
        let again = register_face(
            "faces test limelight",
            "https://a/two.ttf",
            None,
            TextFamily::Sans,
        )
        .unwrap();
        assert_eq!(first, again);
        assert_eq!(face_named("FACES TEST LIMELIGHT"), Some(first));
        let TextFamily::Face(id) = first else {
            panic!("not a face: {first:?}")
        };
        let file = face_file(id).unwrap();
        assert_eq!(file.url, "https://a/two.ttf");
        assert_eq!(file.fallback, TextFamily::Sans);
    }

    #[test]
    fn an_empty_name_or_url_registers_nothing() {
        assert_eq!(register_face("", "https://a/x.ttf", None, TextFamily::Sans), None);
        assert_eq!(
            register_face("faces test empty", "", None, TextFamily::Sans),
            None
        );
        assert_eq!(face_named("faces test empty"), None);
    }

    #[test]
    fn a_declared_italic_file_is_kept_and_listed_with_the_upright_file() {
        let family = register_face(
            "Faces Test Italic",
            "https://a/upright.ttf",
            Some("https://a/italic.ttf"),
            TextFamily::Sans,
        )
        .unwrap();
        let TextFamily::Face(id) = family else {
            panic!("not a face: {family:?}")
        };
        assert_eq!(face_file(id).unwrap().italic_url.as_deref(), Some("https://a/italic.ttf"));
        let urls = face_urls();
        assert!(urls.contains(&"https://a/upright.ttf".to_string()));
        assert!(urls.contains(&"https://a/italic.ttf".to_string()));
    }

    #[test]
    fn a_family_without_an_italic_file_has_none_and_an_empty_one_counts_as_none() {
        let family = register_face("Faces Test Upright Only", "https://a/u.ttf", Some(""), TextFamily::Sans).unwrap();
        let TextFamily::Face(id) = family else {
            panic!("not a face: {family:?}")
        };
        assert_eq!(face_file(id).unwrap().italic_url, None);
    }
}
