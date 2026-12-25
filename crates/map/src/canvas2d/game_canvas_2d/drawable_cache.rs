//! What each top-level drawable's walk produced, kept across mappings of one scene: a drawable that is unchanged in
//! an unchanged walk context is replayed from it instead of walked again. Its indexes into the command and semantic
//! lists are stored relative to where it began and shifted to where it lands now. The output is kept before its
//! origin places it, so a drawable whose origin moved is replayed and placed at the new offset.

use super::*;
use orbital_canvas_base::targets::FrameMap as HashMap;
use std::sync::Arc;

/// Walks a drawable into the commands, gathering what it asks for.
type WalkInto<'a> = dyn FnMut(&mut Gathered, &mut Vec<DrawCommand>) -> Result<(), CanvasSceneError> + 'a;

/// A top-level drawable as the walk reads it: a plain value, or a shared one whose handle tells an unchanged drawable
/// from a changed one without comparing them.
pub trait SharedDrawable {
    fn value(&self) -> &Value;
    fn shared(&self) -> Option<&Arc<Value>>;
    fn to_shared(&self) -> Arc<Value>;
}

impl SharedDrawable for Value {
    fn value(&self) -> &Value {
        self
    }
    fn shared(&self) -> Option<&Arc<Value>> {
        None
    }
    fn to_shared(&self) -> Arc<Value> {
        Arc::new(self.clone())
    }
}

impl SharedDrawable for Arc<Value> {
    fn value(&self) -> &Value {
        self
    }
    fn shared(&self) -> Option<&Arc<Value>> {
        Some(self)
    }
    fn to_shared(&self) -> Arc<Value> {
        Arc::clone(self)
    }
}

/// Everything a walk's output depends on besides the drawable itself.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct WalkContext {
    pub width: f32,
    pub height: f32,
    pub zoom: f32,
    pub camera: (f32, f32),
    pub projector_scale: f32,
    pub base_offset_x: f32,
    pub projection: Projection,
    /// Sprite sizes and text layout read the assets and fonts loaded so far.
    pub asset_generation: u64,
    pub font_generation: u64,
}

/// One drawable's walk output, its indexes relative to the command and semantic counts it began at.
#[derive(Debug, Clone)]
pub(super) struct Segment {
    node: Arc<Value>,
    commands: Vec<DrawCommand>,
    regions: Vec<Region>,
    measured: Vec<Measured>,
    text_hits: Vec<crate::scene::TextHit>,
    semantic: Vec<crate::scene::SemanticNode>,
    texts: HashMap<String, String>,
    labelled: Vec<(usize, String)>,
    valued: Vec<(usize, String)>,
    pinned: Vec<(usize, usize)>,
    animations: Vec<orbital_canvas_base::packet::Animation>,
    live_scenes3d: Vec<LiveScene3d>,
    /// The assets its walk asked for, noted again when it is replayed.
    assets: Vec<String>,
    /// The clock it was walked at (infinite when the scene had settled), and the instant it stops moving with the
    /// clock (`None` when it never does): walked before that instant, its output is that clock's alone.
    walked_at: f64,
    moves_until: Option<f64>,
    /// A group's children's outputs by key, each before the group's transform: a changed group replays the
    /// children that did not change.
    children: HashMap<String, Segment>,
}

/// The children of the group being walked: the outputs kept from its last walk, and those this walk keeps.
#[derive(Debug, Clone, Default)]
pub(super) struct ChildFrame {
    previous: HashMap<String, Segment>,
    next: HashMap<String, Segment>,
}

/// The child outputs a walk under [`DrawableCache`] reads and keeps, one frame per group being walked.
#[derive(Debug, Clone, Default)]
pub(super) struct ChildCaches {
    frames: Vec<ChildFrame>,
    walked_at: f64,
    reused: usize,
}

/// Kept outputs are not part of what a walk gathered: two gatherings match when neither is inside a walk.
impl PartialEq for ChildCaches {
    fn eq(&self, other: &Self) -> bool {
        self.frames.is_empty() && other.frames.is_empty()
    }
}

/// Where a walk began in each list it appends to.
#[derive(Clone, Copy)]
struct Starts {
    out: usize,
    region: usize,
    measured: usize,
    hit: usize,
    semantic: usize,
    pinned: usize,
    animation: usize,
    live: usize,
    scene3d: usize,
}

impl Starts {
    fn of(gathered: &Gathered, out: &[DrawCommand]) -> Self {
        Self {
            out: out.len(),
            region: gathered.regions.len(),
            measured: gathered.measured.len(),
            hit: gathered.text_hits.len(),
            semantic: gathered.semantic.len(),
            pinned: gathered.pinned.len(),
            animation: gathered.animations.len(),
            live: gathered.live_scenes3d.len(),
            scene3d: gathered.scene3d_count,
        }
    }
}

fn same_node<D: SharedDrawable>(segment: &mut Segment, node: &D, changed_unless_shared: bool) -> bool {
    let identical = node.shared().is_some_and(|shared| Arc::ptr_eq(shared, &segment.node));
    let same = identical || (!(changed_unless_shared && node.shared().is_some()) && *segment.node == *node.value());
    if same && !identical && node.shared().is_some() {
        // Hold the copy just shown: the next mapping of it matches by identity, not by a deep comparison.
        segment.node = node.to_shared();
    }
    same && !segment.moves_until.is_some_and(|until| segment.walked_at < until)
}

fn append(segment: &Segment, gathered: &mut Gathered, out: &mut Vec<DrawCommand>) {
    let (out_start, semantic_start) = (out.len(), gathered.semantic.len());
    out.extend(segment.commands.iter().cloned());
    gathered.regions.extend(segment.regions.iter().cloned());
    gathered.measured.extend(segment.measured.iter().cloned());
    gathered.text_hits.extend(segment.text_hits.iter().cloned());
    gathered.semantic.extend(segment.semantic.iter().cloned());
    gathered.texts.extend(segment.texts.iter().map(|(k, v)| (k.clone(), v.clone())));
    gathered.labelled.extend(segment.labelled.iter().map(|(i, t)| (i + semantic_start, t.clone())));
    gathered.valued.extend(segment.valued.iter().map(|(i, t)| (i + semantic_start, t.clone())));
    gathered.pinned.extend(segment.pinned.iter().map(|(a, b)| (a + out_start, b + out_start)));
    gathered.animations.extend(segment.animations.iter().cloned().map(|mut a| {
        shift_animation(&mut a, out_start as isize);
        a
    }));
    gathered.live_scenes3d.extend(segment.live_scenes3d.iter().cloned());
    orbital_canvas_paint::asset::note_asked(&segment.assets);
}

/// Walk `node` with `walk`, keeping its own texts and label references apart, and the segment it produced (`None`
/// when its output cannot be replayed elsewhere). `children` is the frame of kept child outputs its groups read.
fn walk_kept(
    node: &Value,
    shared: Arc<Value>,
    walked_at: f64,
    children: HashMap<String, Segment>,
    gathered: &mut Gathered,
    out: &mut Vec<DrawCommand>,
    walk: &mut WalkInto<'_>,
) -> Result<Option<Segment>, CanvasSceneError> {
    let moves_until = match super::animation::clocked_span(node) {
        (true, until) => Some(until.unwrap_or(f64::INFINITY)),
        (false, _) => None,
    };
    let at = Starts::of(gathered, out);
    let texts = std::mem::take(&mut gathered.texts);
    let labelled = std::mem::take(&mut gathered.labelled);
    let valued = std::mem::take(&mut gathered.valued);
    gathered.children.frames.push(ChildFrame { previous: children, next: HashMap::default() });
    let (walked, assets) = orbital_canvas_paint::asset::record_asked(|| walk(gathered, out));
    let frame = gathered.children.frames.pop().unwrap_or_default();
    let own_texts = std::mem::replace(&mut gathered.texts, texts);
    let own_labelled = std::mem::replace(&mut gathered.labelled, labelled);
    let own_valued = std::mem::replace(&mut gathered.valued, valued);
    gathered.texts.extend(own_texts.iter().map(|(k, v)| (k.clone(), v.clone())));
    gathered.labelled.extend(own_labelled.iter().cloned());
    gathered.valued.extend(own_valued.iter().cloned());
    walked?;
    // An unnamed 3D scene is named by how many came before it, which a replay elsewhere would not keep.
    if gathered.scene3d_count != at.scene3d || gathered.pinned.len() < at.pinned {
        return Ok(None);
    }
    Ok(Some(Segment {
        node: shared,
        commands: out[at.out..].to_vec(),
        regions: gathered.regions[at.region..].to_vec(),
        measured: gathered.measured[at.measured..].to_vec(),
        text_hits: gathered.text_hits[at.hit..].to_vec(),
        semantic: gathered.semantic[at.semantic..].to_vec(),
        texts: own_texts,
        labelled: own_labelled.into_iter().map(|(i, t)| (i - at.semantic, t)).collect(),
        valued: own_valued.into_iter().map(|(i, t)| (i - at.semantic, t)).collect(),
        pinned: gathered.pinned[at.pinned..].iter().map(|(a, b)| (a - at.out, b - at.out)).collect(),
        animations: gathered.animations[at.animation..]
            .iter()
            .cloned()
            .map(|mut a| {
                shift_animation(&mut a, -(at.out as isize));
                a
            })
            .collect(),
        live_scenes3d: gathered.live_scenes3d[at.live..].to_vec(),
        assets,
        walked_at,
        moves_until,
        children: frame.next,
    }))
}

/// Paint the child `child` at `index` of the group being walked: replayed from its kept output when it is unchanged
/// and does not move with the clock, else walked with `walk` and kept. Outside a [`DrawableCache`] walk it is walked.
pub(super) fn paint_child(
    child: &Value,
    index: usize,
    gathered: &mut Gathered,
    out: &mut Vec<DrawCommand>,
    walk: &mut WalkInto<'_>,
) -> Result<(), CanvasSceneError> {
    let Some(frame) = gathered.children.frames.last_mut() else {
        return walk(gathered, out);
    };
    let key = key(child, index);
    let mut kept = frame.previous.remove(&key);
    if let Some(mut segment) = kept.take() {
        if same_node(&mut segment, child, false) {
            append(&segment, gathered, out);
            gathered.children.reused += 1;
            if let Some(frame) = gathered.children.frames.last_mut() {
                frame.next.insert(key, segment);
            }
            return Ok(());
        }
        kept = Some(segment);
    }
    let grandchildren = kept.map(|segment| segment.children).unwrap_or_default();
    let walked_at = gathered.children.walked_at;
    let segment = walk_kept(child, Arc::new(child.clone()), walked_at, grandchildren, gathered, out, walk)?;
    if let (Some(frame), Some(segment)) = (gathered.children.frames.last_mut(), segment) {
        frame.next.insert(key, segment);
    }
    Ok(())
}

/// The drawables of the scene last mapped, by `id` (or index when a drawable has none).
#[derive(Debug, Clone, Default)]
pub struct DrawableCache {
    context: Option<WalkContext>,
    segments: HashMap<String, Segment>,
    /// How many drawables the last mapping replayed instead of walking.
    pub reused: usize,
    /// How many children of a walked group the last mapping replayed instead of walking.
    pub reused_children: usize,
    /// Set while the scene mapped was read from text, where a drawable whose text is unchanged is handed back as the
    /// value it was read to: a shared drawable that is not the one last kept then changed, and is walked without
    /// comparing the two.
    pub changed_unless_shared: bool,
    /// The held parts of the scene mapped ([`orbital_canvas_base::scene_doc::SceneTextMemo::materials`]).
    pub materials: Arc<orbital_canvas_base::scene_doc::HeldParts>,
    /// The theme the kept outputs were painted under.
    pub(super) theme: Option<Arc<Value>>,
    /// What the still drawables of each embedded 3D scene drew.
    pub(super) held_scenes: super::scene3d::HeldScenes,
}

fn key(node: &Value, index: usize) -> String {
    match node.get("id").and_then(Value::as_str) {
        Some(id) => format!("id:{id}"),
        None => format!("#{index}"),
    }
}

fn shift_animation(animation: &mut orbital_canvas_base::packet::Animation, by: isize) {
    let shift = |n: &mut usize| *n = (*n as isize + by) as usize;
    match animation.path.first_mut() {
        Some(top) => shift(top),
        None => {
            shift(&mut animation.first);
            shift(&mut animation.end);
        }
    }
}

/// A top-level drawable and where it is painted.
pub(super) struct Slot<'a, D> {
    pub node: &'a D,
    pub index: usize,
    pub placement: Option<&'a super::origin::Placement>,
}

impl<D> Clone for Slot<'_, D> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<D> Copy for Slot<'_, D> {}

/// The paint clock of a mapping; `settled` when no drawable moves with it.
#[derive(Clone, Copy)]
pub(super) struct Clock {
    pub epoch_now_ms: f64,
    pub settled: bool,
}

impl DrawableCache {
    /// Drawables of the embedded 3D scenes the last mapping drew from what is kept (observability).
    pub fn reused_in_scenes(&self) -> usize {
        self.held_scenes.reused()
    }

    /// Take on the theme of the scene mapped next: a held drawable is themed where it is drawn, so another theme makes
    /// every kept output stale.
    pub(super) fn under(&mut self, theme: Option<&Arc<Value>>) {
        let same = match (&self.theme, theme) {
            (Some(a), Some(b)) => Arc::ptr_eq(a, b) || a == b,
            (a, b) => a.is_none() && b.is_none(),
        };
        if !same {
            self.segments.clear();
        }
        self.theme = theme.cloned();
    }

    /// Start a mapping in `context`: a new context makes every kept output stale.
    pub(super) fn begin(&mut self, context: WalkContext) {
        if self.context != Some(context) {
            self.segments.clear();
            self.context = Some(context);
        }
        self.reused = 0;
        self.reused_children = 0;
    }

    /// Append the kept output of the slot's node when it is reusable here, placed in its origin, saying whether it was.
    pub(super) fn replay<D: SharedDrawable>(
        &mut self,
        slot: Slot<D>,
        view: View,
        gathered: &mut Gathered,
        out: &mut Vec<DrawCommand>,
    ) -> Result<bool, CanvasSceneError> {
        let Slot { node, index, placement } = slot;
        let Some(segment) = self.segments.get_mut(&key(node.value(), index)) else {
            return Ok(false);
        };
        let from = Walked::at(gathered, out.len());
        if !same_node(segment, node, self.changed_unless_shared) {
            return Ok(false);
        }
        append(segment, gathered, out);
        if let Some(placement) = placement {
            super::origin::place(placement, view, gathered, out, from)?;
        }
        self.reused += 1;
        Ok(true)
    }

    /// Walk the slot's node and keep what it produced for the next mapping.
    pub(super) fn walk<D: SharedDrawable>(
        &mut self,
        slot: Slot<D>,
        view: View,
        clock: Clock,
        gathered: &mut Gathered,
        out: &mut Vec<DrawCommand>,
    ) -> Result<(), CanvasSceneError> {
        let Slot { node, index, placement } = slot;
        let Clock { epoch_now_ms, settled } = clock;
        let walked_at = if settled { f64::INFINITY } else { epoch_now_ms };
        let from = Walked::at(gathered, out.len());
        let key = key(node.value(), index);
        let children = self.segments.remove(&key).map(|segment| segment.children).unwrap_or_default();
        let outer = std::mem::replace(&mut gathered.children, ChildCaches { frames: Vec::new(), walked_at, reused: 0 });
        let segment = walk_kept(node.value(), node.to_shared(), walked_at, children, gathered, out, &mut |gathered, out| {
            super::walk(node.value(), view.projector, view.to_screen, view.zoom, epoch_now_ms, gathered, out)
        });
        let caches = std::mem::replace(&mut gathered.children, outer);
        self.reused_children += caches.reused;
        if let Some(segment) = segment? {
            self.segments.insert(key, segment);
        }
        let place = |gathered: &mut Gathered, out: &mut Vec<DrawCommand>| match placement {
            Some(placement) => super::origin::place(placement, view, gathered, out, from),
            None => Ok(()),
        };
        place(gathered, out)
    }
}
