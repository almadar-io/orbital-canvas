//! Springs for a canvas scene's drawables: a drawable with an `id` and a `spring`
//! `{ stiffness, damping }` moves its animatable fields to a new scene's values instead of jumping.

use crate::targets::{FrameMap as HashMap, FrameSet};

use serde_json::{Number, Value};

use crate::color::parse_css_color;

const SCALAR_FIELDS: [&str; 11] = [
    "/position/x",
    "/position/y",
    "/width",
    "/height",
    "/radiusX",
    "/radiusY",
    "/opacity",
    "/rotate",
    "/strokeWidth",
    "/offsetX",
    "/offsetY",
];
const CHILD_KEYS: [&str; 3] = ["drawables", "children", "items"];
const STEP: f64 = 1.0 / 120.0;
const REST: f64 = 0.01;
/// How far a target may move from a channel at rest and still be the same place: rounding, never a move anyone sees.
const ROUNDING: f64 = 1e-9;

fn within_rounding(a: &[f64; 4], b: &[f64; 4]) -> bool {
    a.iter().zip(b).all(|(x, y)| (x - y).abs() <= ROUNDING * x.abs().max(y.abs()).max(1.0))
}

#[derive(Debug, Clone)]
struct Channel {
    color: bool,
    value: [f64; 4],
    velocity: [f64; 4],
    target: [f64; 4],
    stiffness: f64,
    damping: f64,
}

impl Channel {
    fn len(&self) -> usize {
        if self.color {
            4
        } else {
            1
        }
    }

    fn settled(&self) -> bool {
        (0..self.len())
            .all(|i| self.velocity[i].abs() < REST && (self.target[i] - self.value[i]).abs() < REST)
    }

    /// At its target and still: what it shows is the value the scene declares.
    fn at_rest(&self) -> bool {
        self.value == self.target && self.velocity == [0.0; 4]
    }

    fn snap(&mut self) {
        self.value = self.target;
        self.velocity = [0.0; 4];
    }

    fn integrate(&mut self, dt: f64) {
        for i in 0..self.len() {
            let accel =
                self.stiffness * (self.target[i] - self.value[i]) - self.damping * self.velocity[i];
            self.velocity[i] += accel * dt;
            self.value[i] += self.velocity[i] * dt;
        }
    }

    fn json(&self) -> Option<Value> {
        if self.color {
            let byte = |c: f64| (c * 255.0).round().clamp(0.0, 255.0) as u8;
            Some(Value::String(format!(
                "rgba({},{},{},{:.3})",
                byte(self.value[0]),
                byte(self.value[1]),
                byte(self.value[2]),
                self.value[3].clamp(0.0, 1.0)
            )))
        } else {
            Number::from_f64(self.value[0]).map(Value::Number)
        }
    }
}

/// A walk that hands each drawable of a scene to its argument.
type VisitDrawables<'a> = &'a mut dyn FnMut(&mut dyn FnMut(&Value));

/// One spring-driven field a drawable declares: its drawable `id`, the field's pointer, target and spring.
#[derive(Debug, Clone, PartialEq)]
pub struct SpringField {
    id: String,
    pointer: String,
    target: [f64; 4],
    color: bool,
    stiffness: f64,
    damping: f64,
}

/// A top-level drawable's spring fields and the ids anywhere in it.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct DrawableSprings {
    fields: Vec<SpringField>,
    ids: Vec<String>,
}

impl DrawableSprings {
    fn read(drawable: &Value) -> Self {
        let mut out = Self::default();
        visit_tree(drawable, &mut |d| {
            spring_fields(d, &mut out.fields);
            if let Some(id) = d.get("id").and_then(Value::as_str) {
                out.ids.push(id.to_owned());
            }
        });
        out
    }
}

/// Each top-level drawable's [`DrawableSprings`] by the drawable they were read from, kept across scenes, with the
/// drawables and the frame's own spring fields the last read saw.
#[derive(Debug, Clone, Default)]
pub struct SpringParts {
    by_drawable: crate::ptr_map::AddressMap<(std::sync::Weak<Value>, std::sync::Arc<DrawableSprings>)>,
    order: Vec<std::sync::Weak<Value>>,
    own: Option<Vec<SpringField>>,
    /// How many of the fields read (drawables and the frame's own) drive each channel.
    owners: HashMap<(String, String), u32>,
    /// The channels the last count left with no field driving them.
    gone: Vec<(String, String)>,
}

impl SpringParts {
    /// Whether `doc` lists the very drawables the last read saw, in order, and its frame declares the same springs:
    /// then every target is what the bank already holds.
    pub fn unchanged(&self, doc: &crate::scene_doc::SceneDoc) -> bool {
        let (Some(listed), Some(own)) = (&doc.drawables, &self.own) else {
            return false;
        };
        if listed.len() != self.order.len()
            || !listed.iter().zip(&self.order).all(|(d, w)| w.upgrade().is_some_and(|w| std::sync::Arc::ptr_eq(&w, d)))
        {
            return false;
        }
        let mut now = Vec::new();
        if let Some(children) = doc.root().get("children") {
            visit_items(children, &mut |d| spring_fields(d, &mut now));
        }
        &now == own
    }

    /// Count the `retired` fields out and the `admitted` ones in, leaving in `gone` the channels no field drives any
    /// more. False when a channel touched is driven by more than one field, which only a read in order settles.
    fn retire_and_admit<'a>(
        &mut self,
        retired: impl Iterator<Item = &'a SpringField>,
        admitted: impl Iterator<Item = &'a SpringField>,
    ) -> bool {
        let mut shared = false;
        let mut emptied = Vec::new();
        for field in retired {
            let key = (field.id.clone(), field.pointer.clone());
            match self.owners.get_mut(&key) {
                Some(n) if *n > 1 => {
                    *n -= 1;
                    shared = true;
                }
                Some(_) => {
                    self.owners.remove(&key);
                    emptied.push(key);
                }
                None => shared = true,
            }
        }
        for field in admitted {
            let n = self.owners.entry((field.id.clone(), field.pointer.clone())).or_insert(0);
            *n += 1;
            shared |= *n > 1;
        }
        self.gone = emptied.into_iter().filter(|key| !self.owners.contains_key(key)).collect();
        !shared
    }

    fn kept(&self, drawable: &std::sync::Arc<Value>) -> Option<&DrawableSprings> {
        self.by_drawable
            .get(&(std::sync::Arc::as_ptr(drawable) as usize))
            .filter(|(from, _)| from.upgrade().is_some_and(|from| std::sync::Arc::ptr_eq(&from, drawable)))
            .map(|(_, part)| &**part)
    }
}

fn spring_fields(d: &Value, out: &mut Vec<SpringField>) {
    let Some(id) = d.get("id").and_then(Value::as_str) else {
        return;
    };
    let Some(spring) = d.get("spring") else {
        return;
    };
    let (Some(stiffness), Some(damping)) = (
        spring.get("stiffness").and_then(Value::as_f64),
        spring.get("damping").and_then(Value::as_f64),
    ) else {
        return;
    };
    for (pointer, target, color) in animatable(d) {
        out.push(SpringField { id: id.to_owned(), pointer, target, color, stiffness, damping });
    }
}

/// What a retarget changed in a [`SpringBank`], to put back when the scene it was for is refused: the channels it
/// replaced, or each channel it touched as it was.
#[derive(Debug)]
pub struct SpringUndo(Undo);

#[derive(Debug)]
enum Undo {
    Whole(HashMap<(String, String), Channel>),
    Keys(Vec<((String, String), Option<Channel>)>),
}

/// The displayed value of every spring-driven field of a scene.
#[derive(Debug, Clone)]
pub struct SpringBank {
    channels: HashMap<(String, String), Channel>,
    /// The channels not at rest (off their target or moving): every other channel shows its target, settled.
    unrested: FrameSet<(String, String)>,
    motion: bool,
    /// The fields the last retarget read.
    #[cfg(test)]
    pub(crate) retargeted: usize,
}

impl Default for SpringBank {
    fn default() -> Self {
        Self::new()
    }
}

fn scene_root(scene: &Value) -> &Value {
    scene.get("props").unwrap_or(scene)
}

fn for_each_drawable(items: &Value, f: &mut dyn FnMut(&Value)) {
    let Some(items) = items.as_array() else {
        return;
    };
    for item in items {
        visit_tree(item, f);
    }
}

/// `item` and every drawable it groups.
pub(crate) fn visit_tree(item: &Value, f: &mut dyn FnMut(&Value)) {
    f(item);
    for key in CHILD_KEYS {
        if let Some(children) = item.get(key) {
            for_each_drawable(children, f);
        }
    }
}

/// Every drawable of the list `items`, groups included.
pub(crate) fn visit_items(items: &Value, f: &mut dyn FnMut(&Value)) {
    for_each_drawable(items, f);
}

fn for_each_drawable_mut(items: &mut Value, f: &mut dyn FnMut(&mut Value)) {
    let Some(items) = items.as_array_mut() else {
        return;
    };
    for item in items {
        visit_tree_mut(item, f);
    }
}

fn visit_tree_mut(item: &mut Value, f: &mut dyn FnMut(&mut Value)) {
    f(item);
    for key in CHILD_KEYS {
        if let Some(children) = item.get_mut(key) {
            for_each_drawable_mut(children, f);
        }
    }
}

/// Every drawable under a canvas node's `drawables` and `children`, groups included.
pub(crate) fn drawables(scene: &Value, f: &mut dyn FnMut(&Value)) {
    let root = scene_root(scene);
    for key in ["drawables", "children"] {
        if let Some(items) = root.get(key) {
            for_each_drawable(items, f);
        }
    }
}

/// Whether any drawable paints a `material` that reads the clock (`live: true`).
pub fn has_live_material(scene: &Value) -> bool {
    live_material_in(&mut |f| drawables(scene, f))
}

fn live_material_in(visit: VisitDrawables<'_>) -> bool {
    let mut live = false;
    visit(&mut |d| {
        live |= d
            .pointer("/material/live")
            .and_then(Value::as_bool)
            .unwrap_or(false)
            || d.pointer("/target/live")
                .and_then(Value::as_bool)
                .unwrap_or(false);
    });
    live
}

fn animatable(d: &Value) -> Vec<(String, [f64; 4], bool)> {
    let mut fields = Vec::new();
    let scalar = |pointer: String, fields: &mut Vec<(String, [f64; 4], bool)>| {
        if let Some(n) = d.pointer(&pointer).and_then(Value::as_f64) {
            fields.push((pointer, [n, 0.0, 0.0, 0.0], false));
        }
    };
    for p in SCALAR_FIELDS {
        scalar(p.to_owned(), &mut fields);
    }
    for (array, count) in [("/corners/radius", 4), ("/material/params", 8)] {
        let len = d
            .pointer(array)
            .and_then(Value::as_array)
            .map_or(0, Vec::len)
            .min(count);
        for i in 0..len {
            scalar(format!("{array}/{i}"), &mut fields);
        }
    }
    let text = d.get("type").and_then(Value::as_str) == Some("draw-text");
    let colors: &[&str] = if text {
        &["/color"]
    } else {
        &["/fill", "/stroke"]
    };
    for p in colors {
        if let Some(c) = d
            .pointer(p)
            .and_then(Value::as_str)
            .and_then(parse_css_color)
        {
            fields.push((
                (*p).to_owned(),
                [c[0] as f64, c[1] as f64, c[2] as f64, c[3] as f64],
                true,
            ));
        }
    }
    fields
}

impl SpringBank {
    /// An empty bank with motion allowed.
    pub fn new() -> Self {
        Self {
            #[cfg(test)]
            retargeted: 0,
            channels: HashMap::default(),
            unrested: FrameSet::default(),
            motion: true,
        }
    }

    /// Whether the bank drives no field at all.
    pub fn is_empty(&self) -> bool {
        self.channels.is_empty()
    }

    /// Drop every spring.
    pub fn clear(&mut self) {
        self.channels.clear();
        self.unrested.clear();
    }

    /// Reduced motion (`false`) settles every spring at its target now and keeps them settled.
    pub fn set_motion(&mut self, enabled: bool) {
        self.motion = enabled;
        if !enabled {
            for channel in self.channels.values_mut() {
                channel.snap();
            }
            self.unrested.clear();
        }
    }

    /// A new scene arrived: each animatable field of a drawable with an `id` and a `spring` keeps
    /// the value it displays now and heads for the scene's value.
    pub fn retarget(&mut self, scene: &Value) {
        self.retarget_in(&mut |f| drawables(scene, f));
    }

    /// [`Self::retarget`] to a split scene.
    pub fn retarget_doc(&mut self, doc: &crate::scene_doc::SceneDoc) {
        self.retarget_in(&mut |f| doc.for_each_drawable(f));
    }

    fn retarget_in(&mut self, visit: VisitDrawables<'_>) {
        let mut fields = Vec::new();
        visit(&mut |d| spring_fields(d, &mut fields));
        self.retarget_fields(fields.iter());
    }

    /// [`Self::retarget_doc`] reading each top-level drawable's spring fields from `parts` when it is unchanged, and
    /// retargeting only the channels of the drawables that changed and of the frame's own children. A channel two
    /// fields drive is retargeted with every field in order, as a fresh read does.
    pub fn retarget_doc_with(&mut self, doc: &crate::scene_doc::SceneDoc, parts: &mut SpringParts) -> SpringUndo {
        let Some(listed) = &doc.drawables else {
            *parts = SpringParts::default();
            let before = self.channels.clone();
            self.retarget_doc(doc);
            return SpringUndo(Undo::Whole(before));
        };
        let mut previous = std::mem::take(&mut parts.by_drawable);
        let mut kept = crate::ptr_map::address_map(listed.len());
        let mut added = Vec::new();
        let mut listed_twice = false;
        for drawable in listed.iter() {
            let at = std::sync::Arc::as_ptr(drawable) as usize;
            let entry = match previous
                .remove(&at)
                .filter(|(from, _)| from.upgrade().is_some_and(|from| std::sync::Arc::ptr_eq(&from, drawable)))
            {
                Some(entry) => entry,
                None => {
                    let part = std::sync::Arc::new(DrawableSprings::read(drawable));
                    added.push(std::sync::Arc::clone(&part));
                    (std::sync::Arc::downgrade(drawable), part)
                }
            };
            listed_twice |= kept.insert(at, entry).is_some();
        }
        let removed: Vec<std::sync::Arc<DrawableSprings>> = previous.into_values().map(|(_, part)| part).collect();
        let mut own = Vec::new();
        if let Some(children) = doc.root().get("children") {
            visit_items(children, &mut |d| spring_fields(d, &mut own));
        }
        parts.by_drawable = kept;
        parts.order = listed.iter().map(std::sync::Arc::downgrade).collect();
        let old_own = parts.own.replace(own.clone());
        let incremental = old_own.is_some()
            && !listed_twice
            && parts.retire_and_admit(
                removed.iter().flat_map(|p| p.fields.iter()).chain(old_own.iter().flatten()),
                added.iter().flat_map(|p| p.fields.iter()).chain(own.iter()),
            );
        if incremental {
            let fields: Vec<&SpringField> = added.iter().flat_map(|p| p.fields.iter()).chain(own.iter()).collect();
            let mut undo = Vec::new();
            for gone in std::mem::take(&mut parts.gone) {
                let was = self.channels.remove(&gone);
                self.unrested.remove(&gone);
                undo.push((gone, was));
            }
            #[cfg(test)]
            {
                self.retargeted = fields.len();
            }
            for field in fields {
                let (key, channel) = self.moved_channel(field);
                let was = self.channels.insert(key.clone(), channel);
                self.track(&key);
                undo.push((key, was));
            }
            return SpringUndo(Undo::Keys(undo));
        }
        parts.gone.clear();
        let ordered: Vec<&SpringField> = listed
            .iter()
            .flat_map(|d| parts.by_drawable.get(&(std::sync::Arc::as_ptr(d) as usize)).map(|(_, p)| p.fields.iter()).into_iter().flatten())
            .chain(own.iter())
            .collect();
        parts.owners.clear();
        for field in &ordered {
            *parts.owners.entry((field.id.clone(), field.pointer.clone())).or_insert(0) += 1;
        }
        let before = std::mem::take(&mut self.channels);
        self.channels = before.clone();
        self.retarget_fields(ordered.into_iter());
        SpringUndo(Undo::Whole(before))
    }

    /// Put back what a [`Self::retarget_doc_with`] changed.
    pub fn undo(&mut self, undo: SpringUndo) {
        match undo.0 {
            Undo::Whole(channels) => {
                self.channels = channels;
                self.refresh_unrested();
            }
            Undo::Keys(keys) => {
                for (key, was) in keys.into_iter().rev() {
                    match was {
                        Some(channel) => {
                            self.channels.insert(key.clone(), channel);
                        }
                        None => {
                            self.channels.remove(&key);
                        }
                    }
                    self.track(&key);
                }
            }
        }
    }

    /// The channel `field` drives, moving from what the bank shows toward the field's target.
    fn moved_channel(&self, field: &SpringField) -> ((String, String), Channel) {
        let key = (field.id.clone(), field.pointer.clone());
        let (target, stiffness, damping, color) = (field.target, field.stiffness, field.damping, field.color);
        let mut channel = match self.channels.get(&key) {
            Some(old) if old.color == color && old.at_rest() && within_rounding(&old.target, &target) => Channel {
                color,
                value: target,
                velocity: [0.0; 4],
                target,
                stiffness,
                damping,
            },
            Some(old) if old.color == color => Channel {
                target,
                stiffness,
                damping,
                ..old.clone()
            },
            _ => Channel {
                color,
                value: target,
                velocity: [0.0; 4],
                target,
                stiffness,
                damping,
            },
        };
        if !self.motion {
            channel.snap();
        }
        (key, channel)
    }

    fn retarget_fields<'a>(&mut self, fields: impl Iterator<Item = &'a SpringField>) {
        let mut next = HashMap::default();
        #[cfg(test)]
        {
            self.retargeted = 0;
        }
        for field in fields {
            #[cfg(test)]
            {
                self.retargeted += 1;
            }
            let (key, channel) = self.moved_channel(field);
            next.insert(key, channel);
        }
        self.channels = next;
        self.refresh_unrested();
    }

    fn refresh_unrested(&mut self) {
        self.unrested = self.channels.iter().filter(|(_, c)| !c.at_rest()).map(|(k, _)| k.clone()).collect();
    }

    fn track(&mut self, key: &(String, String)) {
        match self.channels.get(key) {
            Some(channel) if !channel.at_rest() => {
                self.unrested.insert(key.clone());
            }
            _ => {
                self.unrested.remove(key);
            }
        }
    }

    /// Advance every spring by `dt_seconds` (mass 1, semi-implicit Euler, in fixed substeps).
    /// Returns whether any value moved.
    pub fn step(&mut self, dt_seconds: f64) -> bool {
        if dt_seconds.is_nan() || dt_seconds <= 0.0 || self.settled() {
            return false;
        }
        let mut remaining = dt_seconds;
        while remaining > 0.0 && !self.channels.values().all(Channel::settled) {
            let h = remaining.min(STEP);
            for channel in self.channels.values_mut() {
                channel.integrate(h);
            }
            remaining -= h;
        }
        for channel in self.channels.values_mut() {
            if channel.settled() {
                channel.snap();
            }
        }
        self.refresh_unrested();
        true
    }

    /// A copy of `scene` with every spring-driven field at its displayed value.
    pub fn apply(&self, scene: &Value) -> Value {
        let mut shown = scene.clone();
        if self.channels.is_empty() {
            return shown;
        }
        let mut by_id: HashMap<&str, Vec<(&str, &Channel)>> = HashMap::default();
        for ((id, pointer), channel) in &self.channels {
            by_id
                .entry(id.as_str())
                .or_default()
                .push((pointer.as_str(), channel));
        }
        let has_props = shown.get("props").is_some();
        let root = if has_props {
            &mut shown["props"]
        } else {
            &mut shown
        };
        let mut write = |d: &mut Value| {
            let Some(id) = d.get("id").and_then(Value::as_str).map(str::to_owned) else {
                return;
            };
            for (pointer, channel) in by_id.get(id.as_str()).into_iter().flatten() {
                if let (Some(slot), Some(value)) = (d.pointer_mut(pointer), channel.json()) {
                    *slot = value;
                }
            }
        };
        for key in ["drawables", "children"] {
            if let Some(items) = root.get_mut(key) {
                for_each_drawable_mut(items, &mut write);
            }
        }
        shown
    }

    /// [`Self::apply`] to a split scene: only a drawable a spring drives is copied, every other one stays shared.
    pub fn apply_doc(&self, doc: &crate::scene_doc::SceneDoc) -> crate::scene_doc::SceneDoc {
        self.apply_doc_with(doc, &SpringParts::default())
    }

    /// [`Self::apply_doc`] skipping, without a walk, each drawable `parts` knows declares no spring.
    pub fn apply_doc_with(&self, doc: &crate::scene_doc::SceneDoc, parts: &SpringParts) -> crate::scene_doc::SceneDoc {
        let Some(listed) = &doc.drawables else {
            return crate::scene_doc::SceneDoc::whole(self.apply(&doc.frame));
        };
        if self.channels.is_empty() {
            return doc.clone();
        }
        let mut by_id: HashMap<&str, Vec<(&str, &Channel)>> = HashMap::default();
        for (id, pointer) in &self.unrested {
            if let Some(channel) = self.channels.get(&(id.clone(), pointer.clone())).filter(|channel| !channel.at_rest()) {
                by_id.entry(id.as_str()).or_default().push((pointer.as_str(), channel));
            }
        }
        if by_id.is_empty() {
            return doc.clone();
        }
        let driven = |d: &Value| {
            let mut found = false;
            visit_tree(d, &mut |n| found |= n.get("id").and_then(Value::as_str).is_some_and(|id| by_id.contains_key(id)));
            found
        };
        let mut write = |d: &mut Value| {
            let Some(id) = d.get("id").and_then(Value::as_str).map(str::to_owned) else {
                return;
            };
            for (pointer, channel) in by_id.get(id.as_str()).into_iter().flatten() {
                if let (Some(slot), Some(value)) = (d.pointer_mut(pointer), channel.json()) {
                    *slot = value;
                }
            }
        };
        let drawables = listed
            .iter()
            .map(|d| {
                let driven = match parts.kept(d) {
                    Some(part) => part.ids.iter().any(|id| by_id.contains_key(id.as_str())),
                    None => driven(d),
                };
                if !driven {
                    return std::sync::Arc::clone(d);
                }
                let mut shown = (**d).clone();
                visit_tree_mut(&mut shown, &mut write);
                std::sync::Arc::new(shown)
            })
            .collect();
        let children_driven = doc.root().get("children").is_some_and(|c| {
            let mut found = false;
            visit_items(c, &mut |n| found |= n.get("id").and_then(Value::as_str).is_some_and(|id| by_id.contains_key(id)));
            found
        });
        let frame = if children_driven {
            let mut frame = (*doc.frame).clone();
            let root = if frame.get("props").is_some() { &mut frame["props"] } else { &mut frame };
            if let Some(children) = root.get_mut("children") {
                for_each_drawable_mut(children, &mut write);
            }
            std::sync::Arc::new(frame)
        } else {
            std::sync::Arc::clone(&doc.frame)
        };
        crate::scene_doc::SceneDoc { frame, drawables: Some(std::sync::Arc::new(drawables)) }
    }

    /// Whether every spring rests at its target.
    /// Every channel shows its target and is still: applying the bank changes nothing.
    pub fn at_rest(&self) -> bool {
        self.unrested.is_empty()
    }

    pub fn settled(&self) -> bool {
        self.unrested.iter().all(|key| self.channels.get(key).is_none_or(Channel::settled))
    }

    #[cfg(test)]
    pub(crate) fn settled_by_scan(&self) -> bool {
        self.channels.values().all(Channel::settled)
    }
}
