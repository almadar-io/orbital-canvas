//! One render-ui scene mapped for native: the display-list packet plus what the
//! host needs to turn a tap into an event.

use orbital_canvas_base::packet::{GameRenderPacket, Rect};
use serde_json::Value;
use std::collections::HashMap;

/// The web graph header's view buttons: zoom about the canvas origin by 1.2 (offset kept, within
/// 0.3..3), or reset to zoom 1 with no offset.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ViewCommand {
    ZoomIn,
    ZoomOut,
    Reset,
}

impl ViewCommand {
    pub fn parse(name: &str) -> Option<Self> {
        match name {
            "zoom-in" => Some(Self::ZoomIn),
            "zoom-out" => Some(Self::ZoomOut),
            "reset" => Some(Self::Reset),
            _ => None,
        }
    }
}

/// What a renderer keeps for its scene between re-maps, the state the web component holds:
/// a graph's settled node positions (`nodesRef`), whether it has laid out once, and its view
/// (zoom and offset, auto-fit first and then the user's pan and pinch). Gestures queue raw
/// deltas here in packet points; the mapper turns them into view changes.
#[derive(Debug, Clone, Default)]
pub struct SceneMemory {
    /// The pattern the memory belongs to; a scene of another pattern starts afresh.
    pub pattern: Option<String>,
    pub positions: HashMap<String, (f64, f64)>,
    pub laid_out: bool,
    /// `(zoom, offset x, offset y)` in the scene's own units.
    pub view: Option<(f64, f64, f64)>,
    pub pending_pan: (f32, f32),
    /// `(factor, focus x, focus y)` in packet points.
    pub pending_zoom: Option<(f32, f32, f32)>,
    /// A zoom-button press waiting to be applied (the web header's zoom out / zoom in / reset).
    pub pending_view: Option<ViewCommand>,
    /// A long press waiting to be resolved to the element under it (packet points), and the
    /// element it resolved to: the touch stand-in for the web's hover.
    pub pending_press: Option<(f32, f32)>,
    pub pressed: Option<String>,
    /// Each top-level drawable's walk output from the last mapping, replayed when it is unchanged.
    pub drawables: crate::game_canvas_2d::DrawableCache,
    /// Each drawable's themed form from the last preparation of a split scene.
    pub themed: crate::game_canvas_2d::ThemeMemo,
}

/// An event a tap emits. `payload` is the value the web component passes to the callback; the
/// runtime delivers it keyed by the callback's declared argument name (`wrapCallbackForEvent`),
/// so `arg` names that key (`payload` for `onShapeClick`, `node` for graph callbacks). An empty
/// `arg` is an event-ref whose payload object is delivered as is.
#[derive(Debug, Clone, PartialEq)]
pub struct Emit {
    pub event: String,
    pub arg: String,
    pub payload: Value,
}

impl Emit {
    /// The event payload the trait receives.
    pub fn delivered(&self) -> Value {
        if self.arg.is_empty() {
            self.payload.clone()
        } else {
            serde_json::json!({ self.arg.as_str(): self.payload })
        }
    }
}

/// A tappable region in packet (logical) coordinates.
#[derive(Debug, Clone)]
pub struct Hit {
    pub rect: Rect,
    pub emits: Vec<Emit>,
    /// A stroked mark's segments `[x1, y1, x2, y2]` in packet coordinates: when any are given, a point inside
    /// `rect` hits only within `HIT_SLOP` of one of them, so a slanted line does not claim its whole box.
    pub segments: Vec<[f32; 4]>,
    /// Sent once when a resting pointer (a mouse, not a tap) comes over this region; a tap still sends `emits`.
    pub hovers: Vec<Emit>,
    /// Sent once when the pointer that hovered this region moves off it or leaves the canvas.
    pub unhovers: Vec<Emit>,
}

/// How far from a stroked mark's segment a point still hits it, in packet units.
pub const HIT_SLOP: f32 = 6.0;

fn near_segment(x: f32, y: f32, [x1, y1, x2, y2]: [f32; 4]) -> bool {
    let (dx, dy) = (x2 - x1, y2 - y1);
    let len2 = dx * dx + dy * dy;
    let t = if len2 == 0.0 {
        0.0
    } else {
        (((x - x1) * dx + (y - y1) * dy) / len2).clamp(0.0, 1.0)
    };
    let (px, py) = (x1 + t * dx, y1 + t * dy);
    (x - px).powi(2) + (y - py).powi(2) <= HIT_SLOP * HIT_SLOP
}

/// A draggable region: a touch that starts on it and travels past the tap slop moves it, and the
/// renderer queues `moves` with the new scene-unit top-left each time the pointer moves.
#[derive(Debug, Clone)]
pub struct Drag {
    pub rect: Rect,
    /// Scene-to-packet transform of the scene this region lives in.
    pub scene_scale: f32,
    pub scene_origin: (f32, f32),
    /// The region's own size in scene units and the largest top-left it may take.
    pub max: (f32, f32),
    pub id: String,
    /// Events queued per move; the payload is `{id, x, y}` in scene units, delivered flat.
    pub moves: Vec<String>,
    /// Moving the region pins the scene element `id` at the pointer ([`SceneMemory::positions`])
    /// and re-maps, like the web's local node drag, instead of queueing events.
    pub pin: bool,
}

/// The events a pointer region sends, each naming the trait event it dispatches (the canvas's `pointer*Event` props).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct PointerEvents {
    pub down: Option<String>,
    pub up: Option<String>,
    pub enter: Option<String>,
    pub leave: Option<String>,
    pub moved: Option<String>,
    /// A press held still (the host's `long-press` input) on the region that holds capture.
    pub hold: Option<String>,
    /// The secondary-button press (a right click) on a region.
    pub context: Option<String>,
    /// A double tap or double click (the host's recognizer, at the platform's interval) on a region.
    pub double: Option<String>,
}

/// A drawable with `id` and `hit: true`: its painted bounds in packet coordinates and its rotation in radians about
/// their centre.
#[derive(Debug, Clone, PartialEq)]
pub struct PointerRegion {
    pub id: String,
    pub rect: Rect,
    pub rotation: f32,
    pub events: PointerEvents,
    /// The drawable declared `wheel: true`.
    pub wheel: bool,
    /// The drawable declared `zoomWheel: true`: it takes the wheel only as a zoom (a pinch, or Ctrl or Command held).
    pub zoom_wheel: bool,
    /// The drawable, or a group holding it, declared `fixed: true`: it stays put when the page scrolls.
    pub fixed: bool,
    /// The drawable declared `drag: true`: a press on it keeps the pointer's travel, the page does not scroll.
    pub drag: bool,
    /// The resolved offset and scale (`x`, `y`, `scale`) of the frame origin its drawable named, `None` on the page: a
    /// pointer payload carries them so the program reads the press in that origin's space.
    pub origin: Option<(f32, f32, f32)>,
    /// The drawable declared `hitText`: a press on it carries that text as `text`.
    pub hit_text: Option<String>,
    /// The 3D scene this region shows, when it is a `draw-scene3d`: a press resolves to the drawable under it.
    pub picker: Option<std::sync::Arc<orbital_canvas_base::scene3d::ScenePicker>>,
}

/// One node of a canvas's semantic tree: a drawable with `semantic` and `id`, at its pointer region
/// (or its painted bounds when it has no `hit`), in packet units.
#[derive(Debug, Clone, PartialEq)]
pub struct SemanticNode {
    pub id: String,
    pub role: String,
    pub name: String,
    pub value: Option<String>,
    pub checked: Option<bool>,
    pub disabled: bool,
    pub focused: bool,
    pub caret: Option<usize>,
    pub selection_start: Option<usize>,
    pub selection_end: Option<usize>,
    pub multiline: bool,
    /// Heading level 1-6 (`aria-level`).
    pub level: Option<u8>,
    /// Where a link leads; a host that mirrors the tree renders the node as an anchor with this address.
    pub href: Option<String>,
    /// Whether a control that opens a list (a combobox) has it open (`aria-expanded`).
    pub expanded: Option<bool>,
    /// The id of the node this one belongs to: an option names its combobox, so a host can group a list under it.
    pub owner: Option<String>,
    /// An explicit reading position down the page, in packet units (`semantic.order`); without one the node reads at its top edge.
    pub order: Option<f32>,
    pub rect: Rect,
    /// The node stays put when the page scrolls.
    pub fixed: bool,
}

impl SemanticNode {
    /// Where the node reads down the page: its explicit order, else the top edge of its final rect.
    pub fn reading_position(&self) -> f32 {
        self.order.unwrap_or(self.rect.y)
    }

    /// Reading order: down the page, then along a row from its start (its right end when `rtl`).
    pub fn reading_cmp(a: &Self, b: &Self, rtl: bool) -> std::cmp::Ordering {
        let along = if rtl {
            b.rect.x.total_cmp(&a.rect.x)
        } else {
            a.rect.x.total_cmp(&b.rect.x)
        };
        a.reading_position()
            .total_cmp(&b.reading_position())
            .then(along)
    }
}

/// One laid-out line of a hit `draw-text`: its vertical band and the left edge of each caret position, so a press
/// reports the caret index nearest it (contract §11). `start` is the line's first character index in the text.
#[derive(Debug, Clone, PartialEq)]
pub struct TextHitLine {
    pub top: f32,
    pub bottom: f32,
    pub start: usize,
    pub edges: Vec<f32>,
}

/// A hit `draw-text`'s caret positions, in packet units.
#[derive(Debug, Clone, PartialEq)]
pub struct TextHit {
    pub id: String,
    pub fixed: bool,
    pub lines: Vec<TextHitLine>,
}

impl TextHit {
    /// The caret index nearest the point: the line whose band holds `y` (else the nearest line), then its nearest edge.
    pub fn index_at(&self, x: f32, y: f32) -> Option<usize> {
        let line = self.lines.iter().min_by(|a, b| {
            let dist = |l: &TextHitLine| {
                if y < l.top {
                    l.top - y
                } else if y > l.bottom {
                    y - l.bottom
                } else {
                    0.0
                }
            };
            dist(a).total_cmp(&dist(b))
        })?;
        let (i, _) = line
            .edges
            .iter()
            .enumerate()
            .min_by(|(_, a), (_, b)| (*a - x).abs().total_cmp(&(*b - x).abs()))?;
        Some(line.start + i)
    }
}

/// The size of a `draw-text` with `measure: true`, in packet units.
#[derive(Debug, Clone, PartialEq)]
pub struct Measured {
    pub id: String,
    pub width: f32,
    pub height: f32,
    pub lines: u32,
}

#[derive(Debug, Clone, Default)]
pub struct MappedScene {
    pub packet: GameRenderPacket,
    /// In paint order; the topmost (last) region containing a point wins.
    pub hits: Vec<Hit>,
    /// Draggable regions in paint order; the topmost wins.
    pub drags: Vec<Drag>,
    /// Regions a double tap fires (`onNodeDoubleClick`); the host's recognizer reports the gesture.
    pub double_hits: Vec<Hit>,
    /// A one-finger drag that starts off every drag region pans the view, and a pinch zooms it.
    pub pannable: bool,
    /// Pointer regions in paint order; the topmost (last) region containing a point wins.
    pub pointer_regions: Vec<PointerRegion>,
    /// Every `draw-text` with `measure: true` and an `id`, in paint order.
    pub measured: Vec<Measured>,
    /// The caret positions of every hit `draw-text`, in paint order.
    pub text_hits: Vec<TextHit>,
    /// The semantic tree, in reading order (`order`, then paint order).
    pub semantic_nodes: Vec<SemanticNode>,
    /// Embedded 3D scenes that play by themselves; a host re-maps each alone per frame.
    pub live_scenes3d: Vec<crate::game_canvas_2d::LiveScene3d>,
    /// A 2D canvas's props as this mapping prepared them, for the host's timed re-maps of the same scene.
    pub prepared: Option<crate::game_canvas_2d::PreparedDoc>,
}

impl MappedScene {
    pub fn drawn(packet: GameRenderPacket) -> Self {
        Self {
            packet,
            ..Self::default()
        }
    }

    /// The events a tap at (`x`, `y`) emits: the topmost region's, or none.
    pub fn emits_at(&self, x: f32, y: f32) -> &[Emit] {
        emits_in(&self.hits, x, y)
    }
}

fn hit_contains(h: &Hit, x: f32, y: f32) -> bool {
    x >= h.rect.x
        && x <= h.rect.x + h.rect.w
        && y >= h.rect.y
        && y <= h.rect.y + h.rect.h
        && (h.segments.is_empty() || h.segments.iter().any(|&s| near_segment(x, y, s)))
}

/// The topmost (last in paint order) region's events under a point.
pub fn emits_in(hits: &[Hit], x: f32, y: f32) -> &[Emit] {
    hits.iter()
        .rev()
        .find(|h| hit_contains(h, x, y))
        .map_or(&[], |h| h.emits.as_slice())
}

/// The topmost region under a point that answers a resting pointer, by its index in `hits`.
/// The hovered region under a point: the smallest one holding it, so a part drawn inside another wins;
/// among equal sizes, the one drawn last.
pub fn hover_in(hits: &[Hit], x: f32, y: f32) -> Option<usize> {
    let mut best: Option<(usize, f32)> = None;
    for (i, h) in hits.iter().enumerate() {
        if h.hovers.is_empty() || !hit_contains(h, x, y) {
            continue;
        }
        let area = h.rect.w.abs() * h.rect.h.abs();
        if best.is_none_or(|(_, a)| area <= a) {
            best = Some((i, area));
        }
    }
    best.map(|(i, _)| i)
}
