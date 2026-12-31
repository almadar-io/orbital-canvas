//! URL-keyed asset byte cache — the Rust counterpart of `@almadar/ui`'s
//! `useImageCache` + the `fetch` half of `lib/atlasSlice.ts`.
//!
//! One static cache maps a URL to `InFlight | Ready(bytes) | Failed`. Fetches
//! run asynchronously so render paths never block: callers
//! `ensure_asset(url)` every frame and skip the drawable until
//! `asset_bytes(url)` returns `Some` — exactly the React "draw nothing until
//! loaded" contract (`DrawSprite.tsx:48-59`). Transports:
//!
//! - Browser URLs — `window.fetch` on wasm32.
//! - Native `http(s)://` — `ureq` (rustls), behind the `http` cargo feature.
//! - Native `file://`, absolute, and `asset_base_url`-relative paths — `fs::read`.
//! - `data:` URLs (base64 or percent-encoded) — decoded inline, no thread, so self-contained
//!   fixtures resolve on the first frame.
//!
//! SVG vs raster is decided here, once, per asset ([`AssetKind`]); SVG
//! dimensions come from the SVG's intrinsic size ([`crate::svg`]).
//!
//! Image *dimensions* are decoded lazily (`image_info`) so mappers can emit
//! concrete source rects for whole-image sprites; full RGBA decode happens at
//! GPU-upload time in the renderer, never here.

use std::collections::HashMap;
use std::io::Cursor;
use std::sync::{Arc, OnceLock, RwLock};

/// Log namespace — mirrors `@almadar/logger`'s `almadar:ui:game-canvas`.
const NS: &str = "almadar::game_renderer::asset";

/// How an asset's bytes are decoded. Decided once, at fetch time, from the
/// transport's declared content type (`image/svg+xml`) or the URL path's
/// extension (`.svg`) - never by sniffing the bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AssetKind {
    Raster,
    Svg,
}

impl AssetKind {
    pub fn classify(url: &str, content_type: Option<&str>) -> Self {
        let declared = content_type.map(|c| {
            c.split(';')
                .next()
                .unwrap_or("")
                .trim()
                .to_ascii_lowercase()
        });
        if declared.as_deref() == Some("image/svg+xml") {
            return AssetKind::Svg;
        }
        let path = url.split(['?', '#']).next().unwrap_or(url);
        if path.to_ascii_lowercase().ends_with(".svg") {
            AssetKind::Svg
        } else {
            AssetKind::Raster
        }
    }
}

/// Why raster bytes did not become pixels.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RasterRefusal {
    /// The format is real but this build carries no decoder for it; the host decodes it.
    HostDecoded(image::ImageFormat),
    Undecodable(String),
}

impl std::fmt::Display for RasterRefusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            RasterRefusal::HostDecoded(format) => write!(f, "format decoded by the host: {format:?}"),
            RasterRefusal::Undecodable(why) => f.write_str(why),
        }
    }
}

/// Decode raster bytes to RGBA; a format this build did not compile in is a declared refusal, never a panic.
pub fn decode_raster(bytes: &[u8]) -> Result<image::RgbaImage, RasterRefusal> {
    let reader = image::ImageReader::new(Cursor::new(bytes))
        .with_guessed_format()
        .map_err(|e| RasterRefusal::Undecodable(e.to_string()))?;
    if let Some(format) = reader.format() {
        if !format.reading_enabled() {
            return Err(RasterRefusal::HostDecoded(format));
        }
    }
    reader
        .decode()
        .map(|img| img.into_rgba8())
        .map_err(|e| RasterRefusal::Undecodable(e.to_string()))
}

enum State {
    InFlight,
    Ready(Arc<[u8]>, AssetKind),
    /// Fetch failed — the reason is logged at fetch time (see `ensure_asset`) and kept for [`failed_assets`].
    Failed(String),
}

static CACHE: OnceLock<RwLock<HashMap<String, State>>> = OnceLock::new();
/// Each image's decoded size, or `None` when it has none.
type Dims = RwLock<HashMap<String, Option<(u32, u32)>>>;
static DIMS: OnceLock<Dims> = OnceLock::new();
/// Monotonic counter bumped on every fetch completion (Ready or Failed).
/// Consumers that cache mapper output (e.g. the dioxus paint source) rebuild
/// when this changes — the Rust analogue of React's asset-store subscription
/// re-rendering the component once an image/atlas lands.
static GENERATION: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Current asset-cache generation; bumps on every fetch completion.
pub fn generation() -> u64 {
    GENERATION.load(std::sync::atomic::Ordering::Acquire)
}

fn cache() -> &'static RwLock<HashMap<String, State>> {
    CACHE.get_or_init(Default::default)
}

fn dims() -> &'static RwLock<HashMap<String, Option<(u32, u32)>>> {
    DIMS.get_or_init(Default::default)
}

thread_local! {
    /// Each open scope's assets with the place each was first asked in: a crowded scene asks for the same few hundred
    /// textures over and over in one picture.
    static ASKED: std::cell::RefCell<Vec<HashMap<String, usize>>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Run `f` and answer the assets it asked for, in order and once each: every [`ensure_asset`] made while it runs, and
/// every [`note_asked`] (a kept output replayed instead of walked). Scopes nest: an ask is noted in each open one.
pub fn record_asked<R>(f: impl FnOnce() -> R) -> (R, Vec<String>) {
    ASKED.with(|scopes| scopes.borrow_mut().push(HashMap::new()));
    let result = f();
    let asked = ASKED.with(|scopes| scopes.borrow_mut().pop().unwrap_or_default());
    let mut asked: Vec<(String, usize)> = asked.into_iter().collect();
    asked.sort_unstable_by_key(|(_, place)| *place);
    (result, asked.into_iter().map(|(url, _)| url).collect())
}

/// Note `urls` as asked for in every open [`record_asked`] scope, as walking their drawable again would.
pub fn note_asked(urls: &[String]) {
    urls.iter().for_each(|url| note(url));
}

fn note(url: &str) {
    ASKED.with(|scopes| {
        for scope in scopes.borrow_mut().iter_mut() {
            if !scope.contains_key(url) {
                let place = scope.len();
                scope.insert(url.to_string(), place);
            }
        }
    });
}

/// Where one asked-for asset stands.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AssetState {
    /// Its fetch has not completed.
    Pending,
    /// Fetched and paintable.
    Ready,
    /// Its fetch or image decode failed: it cannot paint.
    Failed,
}

/// Where `url` stands now.
pub fn asset_state(url: &str) -> AssetState {
    if fetch_failed(url) || image_failed(url) {
        AssetState::Failed
    } else if asset_bytes(url).is_some() {
        AssetState::Ready
    } else {
        AssetState::Pending
    }
}

/// Schedule a fetch for `url` if it is unknown to the cache. Idempotent and
/// cheap — intended to be called once per drawable per frame.
pub fn ensure_asset(url: &str) {
    if url.is_empty() {
        return;
    }
    note(url);
    {
        let map = cache().read().expect("asset cache poisoned");
        if map.contains_key(url) {
            return;
        }
    }
    let mut map = cache().write().expect("asset cache poisoned");
    if map.contains_key(url) {
        return;
    }
    if url.starts_with("data:") {
        let state = match decode_data_url(url) {
            Ok((bytes, content_type)) => {
                let kind = AssetKind::classify(url, content_type.as_deref());
                State::Ready(bytes.into(), kind)
            }
            Err(e) => {
                tracing::warn!(target: NS, error = %e, "data url rejected");
                State::Failed(e)
            }
        };
        map.insert(url.to_string(), state);
        GENERATION.fetch_add(1, std::sync::atomic::Ordering::Release);
        return;
    }
    #[cfg(target_arch = "wasm32")]
    {
        map.insert(url.to_string(), State::InFlight);
        drop(map);
        spawn_fetch(url.to_string());
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        map.insert(url.to_string(), State::InFlight);
        drop(map);
        spawn_fetch(url.to_string());
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn spawn_fetch(owned: String) {
    std::thread::spawn(move || {
        let outcome = fetch(&owned);
        complete_fetch(owned, outcome);
    });
}

#[cfg(target_arch = "wasm32")]
fn spawn_fetch(owned: String) {
    wasm_bindgen_futures::spawn_local(async move {
        complete_fetch(owned.clone(), fetch_browser(&owned).await);
    });
}

fn complete_fetch(url: String, outcome: Result<Fetched, String>) {
    let state = match outcome {
        Ok((bytes, content_type)) => {
            let kind = AssetKind::classify(&url, content_type.as_deref());
            tracing::info!(target: NS, url = %url, bytes = bytes.len(), ?kind, "asset fetched");
            State::Ready(bytes.into(), kind)
        }
        Err(error) => {
            tracing::warn!(target: NS, url = %url, %error, "asset fetch failed");
            State::Failed(error)
        }
    };
    cache()
        .write()
        .expect("asset cache poisoned")
        .insert(url, state);
    GENERATION.fetch_add(1, std::sync::atomic::Ordering::Release);
}

#[cfg(target_arch = "wasm32")]
async fn fetch_browser(url: &str) -> Result<Fetched, String> {
    use wasm_bindgen::JsCast;

    let window = web_sys::window().ok_or("browser fetch requires a window")?;
    let response = wasm_bindgen_futures::JsFuture::from(window.fetch_with_str(url))
        .await
        .map_err(|error| format!("fetch {url}: {error:?}"))?
        .dyn_into::<web_sys::Response>()
        .map_err(|_| format!("fetch {url}: response is not an HTTP response"))?;
    if !response.ok() {
        return Err(format!("fetch {url}: HTTP {}", response.status()));
    }
    let content_type = response
        .headers()
        .get("content-type")
        .map_err(|error| format!("fetch {url}: content-type: {error:?}"))?;
    let buffer = response
        .array_buffer()
        .map_err(|error| format!("fetch {url}: body: {error:?}"))?;
    let buffer = wasm_bindgen_futures::JsFuture::from(buffer)
        .await
        .map_err(|error| format!("fetch {url}: body: {error:?}"))?;
    Ok((js_sys::Uint8Array::new(&buffer).to_vec(), content_type))
}

/// Store bytes that arrived inside another asset (a GLB's embedded image) under `key`, so renderers resolve them like
/// any fetched URL. `mime` classifies the kind as a transport's content type would.
pub fn register_asset(key: &str, bytes: Arc<[u8]>, mime: Option<&str>) {
    let kind = AssetKind::classify(key, mime);
    cache()
        .write()
        .expect("asset cache poisoned")
        .insert(key.to_string(), State::Ready(bytes, kind));
    GENERATION.fetch_add(1, std::sync::atomic::Ordering::Release);
}

/// Drop everything kept for `url`; the next ask fetches it again.
pub(crate) fn forget_asset(url: &str) {
    cache().write().expect("asset cache poisoned").remove(url);
    dims().write().expect("dims cache poisoned").remove(url);
}

/// Whether a theme face file is still downloading, asking for every one first: text shaped now draws in the fallback
/// face. Like the web's `@font-face`, a theme's faces load before its text is measured, not when a text first draws.
pub fn faces_loading() -> bool {
    let urls = orbital_canvas_base::faces::face_urls();
    urls.iter().for_each(|url| ensure_asset(url));
    let map = cache().read().expect("asset cache poisoned");
    urls.iter().any(|url| matches!(map.get(url), Some(State::InFlight)))
}

/// Assets whose fetch has not completed.
pub fn pending() -> usize {
    cache()
        .read()
        .expect("asset cache poisoned")
        .values()
        .filter(|s| matches!(s, State::InFlight))
        .count()
}

/// A completed fetch or image decode that cannot paint; pending fetches stay false.
pub fn image_failed(url: &str) -> bool {
    ensure_asset(url);
    if fetch_failed(url) {
        return true;
    }
    dims()
        .read()
        .expect("dimension cache poisoned")
        .get(url)
        .is_some_and(Option::is_none)
}

pub use orbital_core_base::canvas_wire::FailedAsset;

/// Every asset whose fetch completed in failure, sorted by url: what a render probe reports as an image that could
/// not paint.
pub fn failed_assets() -> Vec<FailedAsset> {
    let mut failed: Vec<FailedAsset> = cache()
        .read()
        .expect("asset cache poisoned")
        .iter()
        .filter_map(|(url, state)| match state {
            State::Failed(reason) => Some(FailedAsset { url: url.clone(), reason: reason.clone() }),
            _ => None,
        })
        .collect();
    failed.sort();
    failed
}

/// A completed transport failure, independent of what kind of asset was requested.
pub fn fetch_failed(url: &str) -> bool {
    ensure_asset(url);
    matches!(
        cache().read().expect("asset cache poisoned").get(url),
        Some(State::Failed(_))
    )
}

fn percent_decode(s: &str) -> Result<Vec<u8>, String> {
    let b = s.as_bytes();
    let mut out = Vec::with_capacity(b.len());
    let mut i = 0;
    while i < b.len() {
        if b[i] == b'%' {
            let hex = s.get(i + 1..i + 3).ok_or("truncated %-escape")?;
            out.push(u8::from_str_radix(hex, 16).map_err(|_| format!("bad %-escape `%{hex}`"))?);
            i += 3;
        } else {
            out.push(b[i]);
            i += 1;
        }
    }
    Ok(out)
}

fn base64_decode(s: &str) -> Result<Vec<u8>, String> {
    let mut out = Vec::with_capacity(s.len() / 4 * 3);
    let (mut acc, mut bits) = (0u32, 0u32);
    for c in s.bytes().filter(|c| !c.is_ascii_whitespace()) {
        let v = match c {
            b'A'..=b'Z' => c - b'A',
            b'a'..=b'z' => c - b'a' + 26,
            b'0'..=b'9' => c - b'0' + 52,
            b'+' | b'-' => 62,
            b'/' | b'_' => 63,
            b'=' => break,
            other => return Err(format!("bad base64 byte {other:#x}")),
        };
        acc = (acc << 6) | v as u32;
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push((acc >> bits) as u8);
            acc &= (1 << bits) - 1;
        }
    }
    Ok(out)
}

/// `data:[<mime>][;base64],<payload>` -> bytes plus the declared mime type.
pub fn decode_data_url(url: &str) -> Result<Fetched, String> {
    let rest = url.strip_prefix("data:").ok_or("not a data url")?;
    let (meta, payload) = rest.split_once(',').ok_or("data url has no `,`")?;
    let mut parts = meta.split(';');
    let mime = parts.next().filter(|m| !m.is_empty()).map(str::to_string);
    let base64 = parts.any(|p| p == "base64");
    let bytes = if base64 {
        base64_decode(payload)?
    } else {
        percent_decode(payload)?
    };
    Ok((bytes, mime))
}

/// The fetched bytes for `url` once available (also schedules the fetch).
pub fn asset_bytes(url: &str) -> Option<Arc<[u8]>> {
    ensure_asset(url);
    let map = cache().read().expect("asset cache poisoned");
    match map.get(url) {
        Some(State::Ready(bytes, _)) => Some(bytes.clone()),
        _ => None,
    }
}

/// The decode kind of a fetched asset (`None` while in flight or failed).
pub fn asset_kind(url: &str) -> Option<AssetKind> {
    ensure_asset(url);
    match cache().read().expect("asset cache poisoned").get(url) {
        Some(State::Ready(_, kind)) => Some(*kind),
        _ => None,
    }
}

/// Decoded pixel dimensions for an image URL, decoded once on first request
/// and cached (decode failures are cached as `None`; an in-flight fetch is
/// NOT cached — the caller retries next frame, like React's image cache).
pub fn image_info(url: &str) -> Option<(u32, u32)> {
    ensure_asset(url);
    {
        let map = dims().read().expect("dims cache poisoned");
        if let Some(d) = map.get(url) {
            return *d;
        }
    }
    let bytes = asset_bytes(url)?; // in-flight → None, uncached
    let d = match asset_kind(url)? {
        AssetKind::Svg => crate::svg::intrinsic_size(url, &bytes),
        AssetKind::Raster => image::ImageReader::new(Cursor::new(&bytes))
            .with_guessed_format()
            .ok()
            .filter(|r| r.format().is_none_or(|f| f.reading_enabled()))
            .and_then(|r| r.into_dimensions().ok()),
    };
    dims()
        .write()
        .expect("dims cache poisoned")
        .insert(url.to_string(), d);
    d
}

/// Fetched bytes plus the transport's declared content type, when it has one.
type Fetched = (Vec<u8>, Option<String>);

/// Fetch raw bytes for a URL — the only place transports live.
#[cfg(not(target_arch = "wasm32"))]
fn fetch(url: &str) -> Result<Fetched, String> {
    if url.starts_with("http://") || url.starts_with("https://") {
        #[cfg(feature = "http")]
        {
            let response = ureq::get(url)
                .call()
                .map_err(|e| format!("http {url}: {e}"))?;
            let content_type = Some(response.content_type().to_string());
            let mut reader = response.into_reader();
            let mut buf = Vec::new();
            std::io::Read::read_to_end(&mut reader, &mut buf)
                .map_err(|e| format!("http {url}: read: {e}"))?;
            return Ok((buf, content_type));
        }
        #[cfg(not(feature = "http"))]
        {
            return Err(format!(
                "http transport disabled (feature `http` off): {url}"
            ));
        }
    }
    let path = url.strip_prefix("file://").unwrap_or(url);
    std::fs::read(path)
        .map(|bytes| (bytes, None))
        .map_err(|e| format!("fs {path}: {e}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn wait_bytes(url: &str) -> Option<Arc<[u8]>> {
        for _ in 0..200 {
            if let Some(b) = asset_bytes(url) {
                return Some(b);
            }
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        None
    }

    #[cfg(unix)]
    #[test]
    fn theme_faces_are_loading_until_every_face_file_has_landed_or_failed() {
        let _font = crate::vector::FONT_GENERATION_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let dir = std::env::temp_dir().join(format!("orbital-canvas-faces-loading-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let held = dir.join("held.ttf");
        let _ = std::fs::remove_file(&held);
        assert!(std::process::Command::new("mkfifo").arg(&held).status().unwrap().success(), "mkfifo");
        use orbital_canvas_base::faces::register_face;
        use orbital_canvas_base::packet::TextFamily;

        register_face("faces loading test inline", "data:font/ttf;base64,AAAA", None, TextFamily::Sans).unwrap();
        assert!(!faces_loading(), "control: a face whose file is already here is not loading");

        let held_url = held.display().to_string();
        register_face("faces loading test held", &held_url, None, TextFamily::Sans).unwrap();
        assert!(faces_loading(), "a face no text has drawn yet is asked for and loads, like an @font-face");

        let gone = dir.join("gone.ttf").display().to_string();
        register_face("faces loading test gone", &gone, None, TextFamily::Sans).unwrap();
        std::thread::spawn({
            let held = held.clone();
            move || std::fs::write(held, b"not a font").unwrap()
        })
        .join()
        .unwrap();
        assert!(wait_bytes(&held_url).is_some(), "the held file lands");
        for _ in 0..200 {
            if fetch_failed(&gone) {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        assert!(!faces_loading(), "a face that landed or failed is final: nothing is loading");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn untrimmed_png_decodes_and_a_format_without_a_decoder_is_refused_by_the_host() {
        let mut png = Vec::new();
        image::RgbaImage::from_pixel(2, 2, image::Rgba([1, 2, 3, 255]))
            .write_to(&mut Cursor::new(&mut png), image::ImageFormat::Png)
            .expect("png");
        assert_eq!(decode_raster(&png).expect("png decodes").dimensions(), (2, 2));
        assert_eq!(image::ImageFormat::Png.reading_enabled(), true);
        let refused = RasterRefusal::HostDecoded(image::ImageFormat::Tiff);
        assert_eq!(refused.to_string(), "format decoded by the host: Tiff");
        if !image::ImageFormat::Tiff.reading_enabled() {
            let mut tiff = b"II*\0".to_vec();
            tiff.extend_from_slice(&[8, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
            assert_eq!(decode_raster(&tiff), Err(refused));
        }
    }

    /// A file:// fixture round-trips through the cache: encode a 2×2 PNG with
    /// the `image` crate, fetch it as an asset, expect the bytes + dims back.
    #[test]
    fn file_asset_fetches_and_decodes_dimensions() {
        let dir = std::env::temp_dir().join("orbital-canvas-asset-test");
        std::fs::create_dir_all(&dir).expect("tempdir");
        let path = dir.join("fixture.png");
        let img = image::RgbaImage::from_pixel(2, 2, image::Rgba([255, 0, 0, 255]));
        img.save(&path).expect("write fixture png");
        let url = format!("file://{}", path.display());

        let bytes = wait_bytes(&url).expect("fixture must arrive within 2s");
        assert!(!bytes.is_empty(), "fetched bytes must be non-empty");

        let info = image_info(&url).expect("png dims must decode");
        assert_eq!(info, (2, 2), "fixture is 2x2");
    }

    const SVG_20X10: &str = r##"<svg xmlns="http://www.w3.org/2000/svg" width="20" height="10"><rect width="20" height="10" fill="#0000ff"/></svg>"##;

    #[test]
    fn svg_file_asset_is_classified_by_extension_and_reports_intrinsic_size() {
        let dir = std::env::temp_dir().join("orbital-canvas-asset-test-svg");
        std::fs::create_dir_all(&dir).expect("tempdir");
        let path = dir.join("sprite.svg");
        std::fs::write(&path, SVG_20X10).expect("write svg");
        let url = format!("file://{}", path.display());
        wait_bytes(&url).expect("svg fixture arrives");
        assert_eq!(asset_kind(&url), Some(AssetKind::Svg));
        assert_eq!(image_info(&url), Some((20, 10)));
    }

    /// Control: the same SVG bytes under a non-svg extension are NOT sniffed -
    /// the kind is declared by extension/content type, deterministically.
    #[test]
    fn svg_bytes_without_svg_extension_stay_raster() {
        let dir = std::env::temp_dir().join("orbital-canvas-asset-test-svg");
        std::fs::create_dir_all(&dir).expect("tempdir");
        let path = dir.join("sprite.bin");
        std::fs::write(&path, SVG_20X10).expect("write");
        let url = format!("file://{}", path.display());
        wait_bytes(&url).expect("arrives");
        assert_eq!(asset_kind(&url), Some(AssetKind::Raster));
        assert_eq!(
            image_info(&url),
            None,
            "image crate cannot decode svg bytes"
        );
        assert!(image_failed(&url));
    }

    #[test]
    fn data_urls_resolve_inline_in_base64_and_percent_forms_and_a_bad_one_fails() {
        let svg = "data:image/svg+xml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHdpZHRoPSIyMCIgaGVpZ2h0PSIxMCI+PC9zdmc+";
        let bytes = asset_bytes(svg).expect("a data url is ready on the first call, no thread");
        assert!(String::from_utf8_lossy(&bytes).starts_with("<svg"));
        assert_eq!(
            asset_kind(svg),
            Some(AssetKind::Svg),
            "the declared mime classifies it"
        );
        assert_eq!(image_info(svg), Some((20, 10)));
        let plain = "data:image/svg+xml;utf8,%3Csvg%20xmlns%3D%22http%3A%2F%2Fwww.w3.org%2F2000%2Fsvg%22%20width%3D%2230%22%20height%3D%2210%22%2F%3E";
        assert_eq!(image_info(plain), Some((30, 10)), "percent-encoded payload");
        assert_eq!(
            decode_data_url("data:text/plain;base64,aGk=").unwrap().0,
            b"hi"
        );
        assert!(decode_data_url("data:image/png;base64,@@@").is_err());
        assert!(decode_data_url("data:nocomma").is_err());
        let bad = "data:image/png;base64,@@@";
        ensure_asset(bad);
        assert!(
            asset_bytes(bad).is_none(),
            "control: a malformed data url never becomes bytes"
        );
        assert!(fetch_failed(bad));
        assert!(image_failed(bad));
    }

    #[test]
    fn kind_classification_rules() {
        use AssetKind::*;
        assert_eq!(AssetKind::classify("https://x/a.svg?v=2#f", None), Svg);
        assert_eq!(AssetKind::classify("https://x/a.SVG", None), Svg);
        assert_eq!(
            AssetKind::classify("https://x/render", Some("image/svg+xml; charset=utf-8")),
            Svg
        );
        assert_eq!(AssetKind::classify("https://x/a.png", None), Raster);
        assert_eq!(
            AssetKind::classify("https://x/a.png", Some("image/png")),
            Raster
        );
        assert_eq!(AssetKind::classify("https://x/svg", None), Raster);
    }

    /// ensure_asset is idempotent: a second call does not re-schedule or panic.
    #[test]
    fn asked_assets_come_back_once_each_in_the_order_first_asked_for_every_open_scope() {
        let url = |n: usize| format!("data:text/plain,asked-{n}");
        let ((_, inner), outer) = record_asked(|| {
            ensure_asset(&url(9));
            let inner = record_asked(|| {
                (0..40).rev().for_each(|n| ensure_asset(&url(n)));
                note_asked(&[url(3), url(41)]);
            });
            ensure_asset(&url(42));
            inner
        });
        let expected: Vec<String> = (0..40).rev().chain([41]).map(url).collect();
        assert_eq!(inner, expected);
        let mut whole = vec![url(9)];
        whole.extend(expected.into_iter().filter(|u| *u != url(9)));
        whole.push(url(42));
        assert_eq!(outer, whole);
    }

    #[test]
    fn ensure_asset_is_idempotent() {
        let url = "file:///nonexistent/orbital-canvas/nope.png";
        ensure_asset(url);
        ensure_asset(url);
        for _ in 0..200 {
            let map = cache().read().expect("poisoned");
            if matches!(map.get(url), Some(State::Failed(_))) {
                return;
            }
            drop(map);
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        panic!("missing file must resolve to Failed, not hang InFlight");
    }

    #[test]
    fn async_fetch_completion_updates_the_shared_cache_and_generation() {
        let svg_url = "https://example.invalid/asset-transport-test";
        let failed_url = "https://example.invalid/asset-transport-failure-test";
        let before = generation();
        complete_fetch(
            svg_url.into(),
            Ok((SVG_20X10.as_bytes().to_vec(), Some("image/svg+xml".into()))),
        );
        let after_ready = generation();
        assert!(after_ready > before);
        assert_eq!(asset_kind(svg_url), Some(AssetKind::Svg));
        assert_eq!(image_info(svg_url), Some((20, 10)));

        complete_fetch(failed_url.into(), Err("HTTP 404".into()));
        assert!(generation() > after_ready);
        assert!(fetch_failed(failed_url));
        assert!(failed_assets().contains(&FailedAsset { url: failed_url.into(), reason: "HTTP 404".into() }));
        assert!(failed_assets().iter().all(|asset| asset.url != svg_url));
    }

    #[test]
    fn a_failed_asset_keeps_its_wire_bytes() {
        let failed = vec![FailedAsset { url: "u".into(), reason: "HTTP 404".into() }];
        assert_eq!(
            serde_json::to_string(&failed).unwrap(),
            r#"[{"url":"u","reason":"HTTP 404"}]"#
        );
    }
}
