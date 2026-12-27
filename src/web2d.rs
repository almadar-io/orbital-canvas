//! A scene canvas in a browser page: orbital-canvas maps and draws any canvas-style render node (the learning
//! instruments, diagrams, game `canvas` in 2D) into an HTML `<canvas>`, with `SceneHost` keeping the layout, clock,
//! taps, drags and pan/zoom exactly as native shells keep them.

use crate::host::pictures::{CardFree, PicturesUnderWay};
use crate::web3d::open_canvas;
use crate::{AccessAction, KeyMods, SceneHost, SharedDeviceRenderer};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

pub struct WebSceneCanvas {
    surface: wgpu::Surface<'static>,
    config: wgpu::SurfaceConfiguration,
    device: Arc<wgpu::Device>,
    queue: Arc<wgpu::Queue>,
    renderer: SharedDeviceRenderer,
    host: SceneHost,
    webgpu: bool,
    probe: Option<FrameProbe>,
    pictures: PicturesUnderWay,
    /// The surface was laid out anew and shows nothing: the next picture does not wait its turn.
    blank: bool,
}

/// One frame's costs while measured: the wait for the canvas texture, the encode and submit, and how long after
/// the submit the GPU reported the frame done (the latest completion and how many have come back).
#[derive(Default)]
struct FrameProbe {
    acquire_ms: f64,
    encode_ms: f64,
    gpu_done: Arc<AtomicU64>,
    gpu_ms_bits: Arc<AtomicU64>,
    /// What the frame whose completion came back last did: 1 painted a render target, 2 made a material pipeline.
    gpu_kind: Arc<AtomicU64>,
}

fn page_now() -> f64 {
    web_sys::window()
        .and_then(|w| w.performance())
        .map_or(0.0, |p| p.now())
}

impl WebSceneCanvas {
    pub async fn new(canvas: web_sys::HtmlCanvasElement) -> Result<Self, String> {
        let (opened, config) = open_canvas(canvas).await?;
        // No viewport yet: the element's size until the page lays it out is the browser's default, not the
        // surface's. `resize` gives the measured one with its scale.
        let host = SceneHost::new();
        let mut renderer = SharedDeviceRenderer::new(opened.device.clone(), opened.queue.clone(), config.format);
        // a page opening on many materials makes one pipeline a frame and draws the rest as they are made
        renderer.set_new_materials_per_frame(Some(1));
        Ok(Self {
            renderer,
            surface: opened.surface,
            config,
            queue: opened.queue,
            device: opened.device,
            host,
            webgpu: opened.webgpu,
            probe: None,
            pictures: PicturesUnderWay::default(),
            blank: true,
        })
    }

    pub fn webgpu(&self) -> bool {
        self.webgpu
    }

    pub fn set_scene(&mut self, node: serde_json::Value) -> Result<(), String> {
        self.host.set_scene(node).map_err(|e| e.to_string())
    }

    /// [`Self::set_scene`] of the node `text` holds; a drawable whose text did not change since the last scene is
    /// not read again.
    pub fn set_scene_text(&mut self, text: &str) -> Result<(), String> {
        self.host.set_scene_text(text)
    }

    /// [`SceneHost::set_scene_kept`]: the node without its drawables as text, the kernel's drawables as values.
    pub fn set_scene_kept(&mut self, frame_text: &str, drawables: &orbital_core_base::value::Value) -> Result<(), String> {
        self.host.set_scene_kept(frame_text, drawables)
    }

    /// Drops the held values the page let go of.
    pub fn release_held(&mut self, ids: &[u64]) {
        self.host.release_held(ids);
    }

    /// The element's CSS size and the device pixel ratio: the scene lays out in CSS pixels on a surface of
    /// their product.
    pub fn resize(
        &mut self,
        css_width: f32,
        css_height: f32,
        pixel_ratio: f32,
    ) -> Result<(), String> {
        self.config.width = (css_width.max(1.0) * pixel_ratio).round().max(1.0) as u32;
        self.config.height = (css_height.max(1.0) * pixel_ratio).round().max(1.0) as u32;
        self.surface.configure(&self.device, &self.config);
        self.blank = true;
        self.host
            .set_surface(self.config.width, self.config.height, pixel_ratio)
    }

    pub fn set_motion(&mut self, enabled: bool) {
        self.host.set_motion(enabled);
    }

    /// Advances the scene clock to `now_ms` (`performance.now()`) with the page's `epoch_ms`
    /// (`performance.timeOrigin + now`); true while the host should keep drawing (an animated scene or assets
    /// still landing).
    pub fn frame(&mut self, now_ms: f64, epoch_ms: f64) -> bool {
        self.host.set_clock(now_ms);
        self.host.set_epoch_clock(epoch_ms);
        let landed = self.host.refresh_assets();
        let due = self.host.frame_due();
        landed || due || self.pictures.owed() || self.renderer.materials_pending()
    }

    /// When the page must call [`Self::frame`] again with nothing written ([`SceneHost::again_ms`]); asked after
    /// the frame is drawn, since drawing can leave a pipeline or an asset outstanding.
    pub fn again(&mut self) -> Option<f64> {
        let wait = self.host.again_ms();
        if self.pictures.owed() || self.renderer.materials_pending() {
            Some(0.0)
        } else {
            wait
        }
    }

    /// The moment a held-back picture may be drawn ([`PicturesUnderWay::card_free`]).
    pub fn card_free(&mut self) -> Option<CardFree> {
        self.pictures.card_free()
    }

    /// Material pipelines built so far: each is a shader compile on the GPU.
    pub fn materials_made(&self) -> u64 {
        self.renderer.materials_made()
    }

    /// Turns the per-frame cost probe on or off (`?perf=1`); off, a frame pays nothing for it.
    pub fn set_frame_probe(&mut self, on: bool) {
        self.probe = on.then(FrameProbe::default);
    }

    /// The probe's last frame: `[acquireMs, encodeMs, gpuDoneCount, lastGpuMs, materialsMade, targetsPainted,
    /// targetPixels, lastGpuKind]`; empty when off.
    pub fn frame_timings(&self) -> Vec<f64> {
        self.probe.as_ref().map_or_else(Vec::new, |p| {
            let (targets, pixels) = self.renderer.targets_painted();
            vec![
                p.acquire_ms,
                p.encode_ms,
                p.gpu_done.load(Ordering::Relaxed) as f64,
                f64::from_bits(p.gpu_ms_bits.load(Ordering::Relaxed)),
                self.renderer.materials_made() as f64,
                targets as f64,
                pixels as f64,
                p.gpu_kind.load(Ordering::Relaxed) as f64,
            ]
        })
    }

    /// Draws the frame, or keeps it for the next call while the card still draws the last one. WebGL reports no
    /// finished picture by itself, so nothing waits there.
    pub fn render(&mut self) -> Result<(), String> {
        if self.webgpu && !self.pictures.may_send() && !self.blank {
            return Ok(());
        }
        self.blank = false;
        let webgpu = self.webgpu;
        let (surface, renderer, queue, probe, pictures) = (
            &self.surface,
            &mut self.renderer,
            &self.queue,
            &mut self.probe,
            &mut self.pictures,
        );
        let drawn = self
            .host
            .with_frame_packet(|packet| {
                let start = probe.as_ref().map(|_| page_now());
                let frame = surface.get_current_texture().map_err(|e| e.to_string())?;
                let acquired = start.map(|_| page_now());
                let before = (renderer.targets_painted().0, renderer.materials_made());
                renderer.render_packet_to_texture(packet, &frame.texture);
                if webgpu {
                    queue.on_submitted_work_done(pictures.sent());
                }
                if let (Some(p), Some(start), Some(acquired)) = (probe.as_mut(), start, acquired) {
                    let submitted = page_now();
                    p.acquire_ms = acquired - start;
                    p.encode_ms = submitted - acquired;
                    let kind = u64::from(renderer.targets_painted().0 > before.0)
                        | (u64::from(renderer.materials_made() > before.1) << 1);
                    let (done, bits, last_kind) = (
                        p.gpu_done.clone(),
                        p.gpu_ms_bits.clone(),
                        p.gpu_kind.clone(),
                    );
                    queue.on_submitted_work_done(move || {
                        bits.store((page_now() - submitted).to_bits(), Ordering::Relaxed);
                        last_kind.store(kind, Ordering::Relaxed);
                        done.fetch_add(1, Ordering::Relaxed);
                    });
                }
                frame.present();
                match renderer.take_material_error() {
                    Some(error) => Err(format!("material not drawn: {error}")),
                    None => Ok(()),
                }
            })
            .unwrap_or(Ok(()));
        self.host.rendered();
        drawn
    }

    /// A pointer event in CSS pixels (`touch-down`, `touch-move`, `touch-up`, `touch-cancel`, `wheel`, …) as
    /// `SceneHost::input` reads it.
    pub fn input(&mut self, kind: &str, x: f32, y: f32, button: i32) {
        self.host.input(kind, x, y, button, None);
    }

    /// [`Self::input`] from one of several pointers (`PointerEvent.pointerId`): a further finger reaches the
    /// region that holds capture, and a multi-touch gesture's events carry `touches`.
    pub fn input_pointer(&mut self, kind: &str, x: f32, y: f32, button: i32, pointer_id: i32) {
        self.host
            .input_pointer(kind, x, y, button, None, i64::from(pointer_id));
    }

    /// [`Self::input_pointer`] from a pointer of a stated device (`PointerEvent.pointerType`): `touch` for a finger,
    /// else `mouse`; pointer-region payloads carry it as `pointerKind`.
    pub fn input_pointer_kind(&mut self, kind: &str, x: f32, y: f32, button: i32, pointer_id: i32, touch: bool) {
        let device = if touch {
            crate::host::PointerKind::Touch
        } else {
            crate::host::PointerKind::Mouse
        };
        let pointer = crate::host::PointerSource { id: i64::from(pointer_id), kind: device };
        self.host
            .input_pointer_of(kind, x, y, button, None, pointer);
    }

    /// The modifier keys held now (shift, alt, ctrl, meta); every later pointer event carries them.
    pub fn set_modifiers(&mut self, shift: bool, alt: bool, ctrl: bool, meta: bool) {
        self.host.set_modifiers(shift, alt, ctrl, meta);
    }

    /// The wheel at a point in CSS pixels with its pixel deltas; true when the canvas declares `wheelEvent`
    /// (the page must not take the wheel). `zoom` is a trackpad pinch or the wheel with Ctrl or Command held.
    pub fn wheel(&mut self, x: f32, y: f32, dx: f32, dy: f32, zoom: bool) -> bool {
        self.host.wheel(x, y, dx, dy, zoom)
    }

    pub fn zoom(&mut self, factor: f32, x: f32, y: f32) -> bool {
        self.host.zoom(factor, x, y)
    }

    pub fn double_tap(&mut self, x: f32, y: f32) {
        self.host.double_tap(x, y);
    }

    /// A number that moves exactly when [`Self::semantic_tree`] would answer differently (nodes replaced or the page
    /// scrolled): a shell parses the tree again only when it moves.
    pub fn semantic_revision(&self) -> u32 {
        self.host.semantic_revision()
    }

    /// The semantic tree as a JSON array in reading order, each node's rect in CSS pixels.
    pub fn semantic_tree(&self) -> String {
        self.host.semantic_tree_json()
    }

    /// Where the current frame shows a figure and a camera, by drawable id, as JSON ([`crate::SceneHost::drawn`]).
    pub fn drawn(&self, figure: &str, camera: &str) -> Result<String, String> {
        self.host.drawn(figure, camera).map_err(|e| e.to_string())
    }

    /// A contrast audit of the drawn frame, taken now and run later: it owns everything it needs, so the canvas keeps
    /// drawing (and stays borrowable) while the audit awaits its readback. `None` with nothing drawn.
    pub fn contrast_audit_job(&self, all: bool) -> Option<ContrastJob> {
        let probe = self.host.contrast_probe()?;
        let (width, height) = self.host.contrast_readback_size(&probe);
        Some(ContrastJob {
            probe,
            device: self.device.clone(),
            queue: self.queue.clone(),
            width,
            height,
            all,
        })
    }

    /// Text for the focused text field: committed (`composing` false) or the input method's preedit.
    pub fn text_input(&mut self, target: &str, text: &str, composing: bool) {
        self.host.text_input(target, text, composing);
    }

    /// An editing key (a DOM `KeyboardEvent.key`) for the focused text field.
    pub fn key_input(
        &mut self,
        target: &str,
        key: &str,
        shift: bool,
        alt: bool,
        ctrl: bool,
        meta: bool,
    ) {
        self.host.key_input(
            target,
            key,
            KeyMods {
                shift,
                alt,
                ctrl,
                meta,
            },
        );
    }

    /// An assistive technology acted on a node: `focus`, `activate`, `increment` or `decrement`.
    pub fn access_action(&mut self, target: &str, action: &str) -> Result<(), String> {
        let action = match action {
            "focus" => AccessAction::Focus,
            "activate" => AccessAction::Activate,
            "increment" => AccessAction::Increment,
            "decrement" => AccessAction::Decrement,
            other => return Err(format!("unknown access action `{other}`")),
        };
        self.host.access_action(target, action);
        Ok(())
    }

    /// The scene events taps and drags queued, each `{ event, payload }`.
    pub fn take_events(&mut self) -> Vec<crate::QueuedEvent> {
        self.host
            .take_scene_events()
            .into_iter()
            .map(crate::queued_event)
            .collect()
    }
}

/// A contrast audit taken from a [`WebSceneCanvas`] ([`WebSceneCanvas::contrast_audit_job`]): the frame without its
/// text, the texts to measure, and the device to draw it on.
pub struct ContrastJob {
    probe: crate::ContrastProbe,
    device: Arc<wgpu::Device>,
    queue: Arc<wgpu::Queue>,
    width: u32,
    height: u32,
    all: bool,
}

impl ContrastJob {
    /// The texts whose contrast against the pixels painted behind them is below WCAG 2.2 AA (or every text, when the
    /// job was taken with `all`), as a JSON array.
    pub async fn run(self) -> Result<String, String> {
        let mut renderer =
            SharedDeviceRenderer::new(self.device, self.queue, wgpu::TextureFormat::Rgba8Unorm);
        let rgba = renderer
            .render_packet_to_rgba_async(self.probe.packet(), self.width, self.height)
            .await
            .map_err(|e| e.to_string())?;
        let mut found = self.probe.measure(&rgba, self.width, self.height);
        if !self.all {
            found.retain(crate::ContrastFinding::fails);
        }
        serde_json::to_string(&found).map_err(|e| e.to_string())
    }
}
