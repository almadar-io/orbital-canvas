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
    a.iter()
        .zip(b)
        .all(|(x, y)| (x - y).abs() <= ROUNDING * x.abs().max(y.abs()).max(1.0))
}

/// How a channel travels to its target.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Drive {
    Spring {
        stiffness: f64,
        damping: f64,
    },
    /// At an even speed, arriving `seconds` after the target was set.
    Glide {
        seconds: f64,
    },
}

#[derive(Debug, Clone)]
struct Channel {
    color: bool,
    value: [f64; 4],
    velocity: [f64; 4],
    target: [f64; 4],
    drive: Drive,
    /// Seconds left of a glide.
    left: f64,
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
        if let Drive::Glide { .. } = self.drive {
            return self.value == self.target;
        }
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
        self.left = 0.0;
    }

    fn integrate(&mut self, dt: f64) {
        let (stiffness, damping) = match self.drive {
            Drive::Spring { stiffness, damping } => (stiffness, damping),
            Drive::Glide { .. } => {
                if self.left <= dt {
                    return self.snap();
                }
                for i in 0..self.len() {
                    self.value[i] += (self.target[i] - self.value[i]) * dt / self.left;
                }
                self.left -= dt;
                return;
            }
        };
        for i in 0..self.len() {
            let accel = stiffness * (self.target[i] - self.value[i]) - damping * self.velocity[i];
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
    drive: Drive,
    /// An angle in radians: it turns the short way round.
    turn: bool,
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
                if d.pointer("/scene/glide").is_some() {
                    scene_parts(d, &mut |key, _| out.ids.push(key.to_owned()));
                }
            }
        });
        out
    }
}

/// Each top-level drawable's [`DrawableSprings`] by the drawable they were read from, kept across scenes, with the
/// drawables and the frame's own spring fields the last read saw.
#[derive(Debug, Clone, Default)]
pub struct SpringParts {
    by_drawable:
        crate::ptr_map::AddressMap<(std::sync::Weak<Value>, std::sync::Arc<DrawableSprings>)>,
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
            || !listed
                .iter()
                .zip(&self.order)
                .all(|(d, w)| w.upgrade().is_some_and(|w| std::sync::Arc::ptr_eq(&w, d)))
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
            let n = self
                .owners
                .entry((field.id.clone(), field.pointer.clone()))
                .or_insert(0);
            *n += 1;
            shared |= *n > 1;
        }
        self.gone = emptied
            .into_iter()
            .filter(|key| !self.owners.contains_key(key))
            .collect();
        !shared
    }

    fn kept(&self, drawable: &std::sync::Arc<Value>) -> Option<&DrawableSprings> {
        self.by_drawable
            .get(&(std::sync::Arc::as_ptr(drawable) as usize))
            .filter(|(from, _)| {
                from.upgrade()
                    .is_some_and(|from| std::sync::Arc::ptr_eq(&from, drawable))
            })
            .map(|(_, part)| &**part)
    }
}

/// The key a part of a 3D scene has in the bank: the scene node's id and the part's own.
fn part_key(scene: &str, part: &str) -> String {
    format!("{scene}\u{1f}{part}")
}

/// The parts of a 3D scene that are no drawable, by the `glide` switch that moves them.
const STAGE_PARTS: [(&str, &str); 2] = [("camera", "camera"), ("lights", "lighting")];

/// A stage part's key: no drawable's id starts with the separator.
fn stage_key(scene: &str, part: &str) -> String {
    part_key(scene, &format!("\u{1f}{part}"))
}

/// Each part of the 3D scene node `d` its `scene.glide` names, by bank key: a drawable of `ids`, the `camera`, the
/// `lights`.
fn scene_parts(d: &Value, f: &mut dyn FnMut(&str, &Value)) {
    let (Some(id), Some(scene)) = (d.get("id").and_then(Value::as_str), d.get("scene")) else {
        return;
    };
    let Some(glide) = scene.get("glide") else {
        return;
    };
    let ids: FrameSet<&str> = glide
        .get("ids")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(Value::as_str)
        .collect();
    if let Some(items) = scene.get("drawables").filter(|_| !ids.is_empty()) {
        for_each_drawable(items, &mut |part| {
            if let Some(name) = part
                .get("id")
                .and_then(Value::as_str)
                .filter(|name| ids.contains(name))
            {
                f(&part_key(id, name), part);
            }
        });
    }
    for (switch, part) in STAGE_PARTS {
        if glide.get(switch).and_then(Value::as_bool) == Some(true) {
            if let Some(stage) = scene.get(part) {
                f(&stage_key(id, part), stage);
            }
        }
    }
}

const PART_PLACES: [&str; 9] = [
    "/position/x",
    "/position/y",
    "/position/z",
    "/pos/x",
    "/pos/y",
    "/pos/z",
    "/target/x",
    "/target/y",
    "/target/z",
];
const PART_TURNS: [&str; 3] = ["/rotation/0", "/rotation/1", "/rotation/2"];

/// The fields a 3D scene's `glide { ms, ids, camera }` moves: place and turn of each part it names.
fn glide_fields(d: &Value, out: &mut Vec<SpringField>) {
    let Some(ms) = d
        .pointer("/scene/glide/ms")
        .and_then(Value::as_f64)
        .filter(|ms| *ms > 0.0)
    else {
        return;
    };
    let drive = Drive::Glide {
        seconds: ms / 1000.0,
    };
    scene_parts(d, &mut |key, part| {
        let mut field = |pointer: String, turn: bool| {
            if let Some(n) = part.pointer(&pointer).and_then(Value::as_f64) {
                out.push(SpringField {
                    id: key.to_owned(),
                    pointer,
                    target: [n, 0.0, 0.0, 0.0],
                    color: false,
                    drive,
                    turn,
                });
            }
        };
        for pointer in PART_PLACES {
            field(pointer.to_owned(), false);
        }
        for pointer in PART_TURNS {
            field(pointer.to_owned(), true);
        }
        let points = part
            .get("points")
            .and_then(Value::as_array)
            .map_or(0, Vec::len);
        for axis in 0..3 {
            field(format!("/directional/position/{axis}"), false);
            field(format!("/directional/target/{axis}"), false);
            for point in 0..points {
                field(format!("/points/{point}/position/{axis}"), false);
            }
        }
    });
}

fn spring_fields(d: &Value, out: &mut Vec<SpringField>) {
    glide_fields(d, out);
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
        out.push(SpringField {
            id: id.to_owned(),
            pointer,
            target,
            color,
            drive: Drive::Spring { stiffness, damping },
            turn: false,
        });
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

/// The channels of a bank by the id they drive.
type ById<'a> = HashMap<&'a str, Vec<(&'a str, &'a Channel)>>;

fn write_part(part: &mut Value, key: &str, by_id: &ById<'_>) {
    for (pointer, channel) in by_id.get(key).into_iter().flatten() {
        if let (Some(slot), Some(value)) = (part.pointer_mut(pointer), channel.json()) {
            *slot = value;
        }
    }
}

/// Put what the bank shows into `d`, and into the parts of the 3D scene it holds.
fn write_shown(d: &mut Value, by_id: &ById<'_>) {
    let Some(id) = d.get("id").and_then(Value::as_str).map(str::to_owned) else {
        return;
    };
    write_part(d, &id, by_id);
    let Some(scene) = d
        .get_mut("scene")
        .filter(|scene| scene.get("glide").is_some())
    else {
        return;
    };
    if let Some(items) = scene.get_mut("drawables") {
        for_each_drawable_mut(items, &mut |part| {
            if let Some(key) = part
                .get("id")
                .and_then(Value::as_str)
                .map(|name| part_key(&id, name))
            {
                write_part(part, &key, by_id);
            }
        });
    }
    for (_, part) in STAGE_PARTS {
        if let Some(stage) = scene.get_mut(part) {
            write_part(stage, &stage_key(&id, part), by_id);
        }
    }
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
    pub fn retarget_doc_with(
        &mut self,
        doc: &crate::scene_doc::SceneDoc,
        parts: &mut SpringParts,
    ) -> SpringUndo {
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
            let entry = match previous.remove(&at).filter(|(from, _)| {
                from.upgrade()
                    .is_some_and(|from| std::sync::Arc::ptr_eq(&from, drawable))
            }) {
                Some(entry) => entry,
                None => {
                    let part = std::sync::Arc::new(DrawableSprings::read(drawable));
                    added.push(std::sync::Arc::clone(&part));
                    (std::sync::Arc::downgrade(drawable), part)
                }
            };
            listed_twice |= kept.insert(at, entry).is_some();
        }
        let removed: Vec<std::sync::Arc<DrawableSprings>> =
            previous.into_values().map(|(_, part)| part).collect();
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
                removed
                    .iter()
                    .flat_map(|p| p.fields.iter())
                    .chain(old_own.iter().flatten()),
                added.iter().flat_map(|p| p.fields.iter()).chain(own.iter()),
            );
        if incremental {
            let fields: Vec<&SpringField> = added
                .iter()
                .flat_map(|p| p.fields.iter())
                .chain(own.iter())
                .collect();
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
            .flat_map(|d| {
                parts
                    .by_drawable
                    .get(&(std::sync::Arc::as_ptr(d) as usize))
                    .map(|(_, p)| p.fields.iter())
                    .into_iter()
                    .flatten()
            })
            .chain(own.iter())
            .collect();
        parts.owners.clear();
        for field in &ordered {
            *parts
                .owners
                .entry((field.id.clone(), field.pointer.clone()))
                .or_insert(0) += 1;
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
        let (target, drive, color) = (field.target, field.drive, field.color);
        let left = match drive {
            Drive::Glide { seconds } => seconds,
            Drive::Spring { .. } => 0.0,
        };
        let mut channel = match self.channels.get(&key) {
            Some(old)
                if old.color == color && old.at_rest() && within_rounding(&old.target, &target) =>
            {
                Channel {
                    color,
                    value: target,
                    velocity: [0.0; 4],
                    target,
                    drive,
                    left: 0.0,
                }
            }
            // the same target sent again mid-glide keeps its arrival
            Some(old)
                if old.color == color
                    && old.drive == drive
                    && left > 0.0
                    && old.target == target =>
            {
                old.clone()
            }
            Some(old) if old.color == color => {
                let mut value = old.value;
                if field.turn {
                    let gap = target[0] - value[0];
                    value[0] += (gap / std::f64::consts::TAU).round() * std::f64::consts::TAU;
                }
                Channel {
                    value,
                    target,
                    drive,
                    left,
                    ..old.clone()
                }
            }
            _ => Channel {
                color,
                value: target,
                velocity: [0.0; 4],
                target,
                drive,
                left: 0.0,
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
        self.unrested = self
            .channels
            .iter()
            .filter(|(_, c)| !c.at_rest())
            .map(|(k, _)| k.clone())
            .collect();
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
            write_shown(d, &by_id);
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
    pub fn apply_doc_with(
        &self,
        doc: &crate::scene_doc::SceneDoc,
        parts: &SpringParts,
    ) -> crate::scene_doc::SceneDoc {
        let Some(listed) = &doc.drawables else {
            return crate::scene_doc::SceneDoc::whole(self.apply(&doc.frame));
        };
        if self.channels.is_empty() {
            return doc.clone();
        }
        let mut by_id: HashMap<&str, Vec<(&str, &Channel)>> = HashMap::default();
        for (id, pointer) in &self.unrested {
            if let Some(channel) = self
                .channels
                .get(&(id.clone(), pointer.clone()))
                .filter(|channel| !channel.at_rest())
            {
                by_id
                    .entry(id.as_str())
                    .or_default()
                    .push((pointer.as_str(), channel));
            }
        }
        if by_id.is_empty() {
            return doc.clone();
        }
        let driven = |d: &Value| {
            let mut found = false;
            visit_tree(d, &mut |n| {
                found |= n
                    .get("id")
                    .and_then(Value::as_str)
                    .is_some_and(|id| by_id.contains_key(id));
                scene_parts(n, &mut |key, _| found |= by_id.contains_key(key));
            });
            found
        };
        let mut write = |d: &mut Value| {
            write_shown(d, &by_id);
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
            visit_items(c, &mut |n| {
                found |= n
                    .get("id")
                    .and_then(Value::as_str)
                    .is_some_and(|id| by_id.contains_key(id));
                scene_parts(n, &mut |key, _| found |= by_id.contains_key(key));
            });
            found
        });
        let frame = if children_driven {
            let mut frame = (*doc.frame).clone();
            let root = if frame.get("props").is_some() {
                &mut frame["props"]
            } else {
                &mut frame
            };
            if let Some(children) = root.get_mut("children") {
                for_each_drawable_mut(children, &mut write);
            }
            std::sync::Arc::new(frame)
        } else {
            std::sync::Arc::clone(&doc.frame)
        };
        crate::scene_doc::SceneDoc {
            frame,
            drawables: Some(std::sync::Arc::new(drawables)),
        }
    }

    /// The 3D scenes whose cameras are all the bank moves now; `None` when anything else moves, or nothing does.
    pub fn cameras_alone(&self) -> Option<Vec<String>> {
        let camera = stage_key("", "camera");
        let mut scenes: Vec<String> = Vec::new();
        for (id, _) in &self.unrested {
            let scene = id.strip_suffix(&camera)?;
            if !scenes.iter().any(|known| known == scene) {
                scenes.push(scene.to_owned());
            }
        }
        (!scenes.is_empty()).then_some(scenes)
    }

    /// Write what the bank shows of `scene`'s camera into `camera`.
    pub fn show_camera(&self, scene: &str, camera: &mut Value) {
        let key = stage_key(scene, "camera");
        for ((_, pointer), channel) in self.channels.iter().filter(|((id, _), _)| *id == key) {
            if let (Some(slot), Some(value)) = (camera.pointer_mut(pointer), channel.json()) {
                *slot = value;
            }
        }
    }

    /// Whether every spring rests at its target.
    /// Every channel shows its target and is still: applying the bank changes nothing.
    pub fn at_rest(&self) -> bool {
        self.unrested.is_empty()
    }

    pub fn settled(&self) -> bool {
        self.unrested
            .iter()
            .all(|key| self.channels.get(key).is_none_or(Channel::settled))
    }

    #[cfg(test)]
    pub(crate) fn settled_by_scan(&self) -> bool {
        self.channels.values().all(Channel::settled)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scene_doc::SceneDoc;
    use serde_json::json;

    const TURN: f64 = std::f64::consts::TAU;

    /// A board of one walker, one figure `glide` does not name, and a camera, all at `x`.
    fn board(x: f64, heading: f64, glide: Value) -> Value {
        let figure = |id: &str| {
            json!({"type": "draw-group", "id": id, "position": {"x": x, "y": 0.0, "z": x}, "items": [
                {"type": "draw-group", "id": format!("{id}:turn"), "position": {"x": 0.0, "y": 0.0, "z": 0.0},
                    "rotation": [0.0, heading, 0.0], "items": []}]})
        };
        let mut scene = json!({"drawables": [figure("walker"), figure("crate")],
            "camera": {"mode": "perspective", "pos": {"x": x, "y": 9.0, "z": 5.0}, "target": {"x": x, "y": 0.0, "z": 0.0}},
            "lighting": {"directional": {"position": [x, 8.0, 3.0], "target": [x, 0.0, 0.0]}, "points": [{"position": [x, 1.0, 0.0]}]}});
        if !glide.is_null() {
            scene["glide"] = glide;
        }
        json!({"type": "canvas", "mode": "2d", "projection": "free", "drawables": [
            {"type": "draw-scene3d", "id": "board", "position": {"x": 0, "y": 0}, "width": 100, "height": 100, "scene": scene}]})
    }

    fn named() -> Value {
        json!({"ms": 200, "ids": ["walker", "walker:turn"], "camera": true, "lights": true})
    }

    fn at(shown: &Value, pointer: &str) -> f64 {
        shown
            .pointer(&format!("/drawables/0/scene{pointer}"))
            .and_then(Value::as_f64)
            .unwrap()
    }

    const WALKER: &str = "/drawables/0/position/x";
    const HEADING: &str = "/drawables/0/items/0/rotation/1";

    fn near(a: f64, b: f64) -> bool {
        (a - b).abs() < 1e-6
    }

    #[test]
    fn a_glide_moves_figure_and_camera_at_one_even_speed_and_arrives_on_time() {
        let mut bank = SpringBank::new();
        bank.retarget(&board(0.0, 0.0, named()));
        let end = board(4.0, 1.0, named());
        bank.retarget(&end);
        for step in 0..=4 {
            let shown = bank.apply(&end);
            let part = f64::from(step) / 4.0;
            for pointer in [
                WALKER,
                "/drawables/0/position/z",
                "/camera/pos/x",
                "/camera/target/x",
                "/lighting/directional/position/0",
                "/lighting/directional/target/0",
                "/lighting/points/0/position/0",
            ] {
                assert!(
                    near(at(&shown, pointer), 4.0 * part),
                    "{pointer} at {step}: {}",
                    at(&shown, pointer)
                );
            }
            assert!(
                near(at(&shown, HEADING), part),
                "the turn keeps the same pace"
            );
            assert_eq!(
                at(&shown, "/drawables/1/position/x"),
                4.0,
                "control: a figure not named jumps"
            );
            bank.step(0.05);
        }
        assert!(bank.settled() && bank.at_rest());
    }

    #[test]
    fn camera_and_lights_stay_put_unless_the_glide_takes_them() {
        let only = || json!({"ms": 200, "ids": ["walker"]});
        let mut bank = SpringBank::new();
        bank.retarget(&board(0.0, 0.0, only()));
        let end = board(4.0, 0.0, only());
        bank.retarget(&end);
        let shown = bank.apply(&end);
        assert_eq!(at(&shown, WALKER), 0.0, "control: the walker glides");
        assert!(
            at(&shown, "/camera/pos/x") == 4.0
                && at(&shown, "/lighting/points/0/position/0") == 4.0
        );
    }

    #[test]
    fn a_scene_without_a_glide_moves_nothing() {
        let mut bank = SpringBank::new();
        bank.retarget(&board(0.0, 0.0, Value::Null));
        bank.retarget(&board(4.0, 1.0, Value::Null));
        assert!(bank.is_empty() && bank.settled());
    }

    #[test]
    fn a_new_target_mid_glide_starts_from_what_is_shown() {
        let mut bank = SpringBank::new();
        bank.retarget(&board(0.0, 0.0, named()));
        bank.retarget(&board(4.0, 0.0, named()));
        bank.step(0.1);
        let next = board(6.0, 0.0, named());
        bank.retarget(&next);
        assert!(near(at(&bank.apply(&next), WALKER), 2.0));
        bank.step(0.1);
        assert!(near(at(&bank.apply(&next), WALKER), 4.0));
        bank.step(0.1);
        assert!(bank.at_rest() && at(&bank.apply(&next), WALKER) == 6.0);
    }

    #[test]
    fn the_same_scene_sent_again_mid_glide_keeps_its_arrival() {
        let mut bank = SpringBank::new();
        let end = board(4.0, 0.0, named());
        bank.retarget(&board(0.0, 0.0, named()));
        bank.retarget(&end);
        bank.step(0.1);
        bank.retarget(&end);
        bank.step(0.1);
        assert!(bank.at_rest(), "a repaint does not slow the walker");
    }

    #[test]
    fn a_turn_goes_the_short_way_round() {
        let mut bank = SpringBank::new();
        bank.retarget(&board(0.0, 0.1, named()));
        let end = board(0.0, TURN - 0.1, named());
        bank.retarget(&end);
        bank.step(0.1);
        let shown = at(&bank.apply(&end), HEADING);
        assert!(
            near(shown.rem_euclid(TURN), 0.0) || near(shown.rem_euclid(TURN), TURN),
            "through zero, not through a half turn: {shown}"
        );
        bank.step(0.1);
        assert_eq!(at(&bank.apply(&end), HEADING), TURN - 0.1);
    }

    #[test]
    fn reduced_motion_puts_a_glide_at_its_end() {
        let mut bank = SpringBank::new();
        bank.set_motion(false);
        bank.retarget(&board(0.0, 0.0, named()));
        let end = board(4.0, 1.0, named());
        bank.retarget(&end);
        assert!(bank.settled() && at(&bank.apply(&end), WALKER) == 4.0);
    }

    #[test]
    fn a_split_scene_glides_as_a_whole_one_does() {
        let (start, end) = (board(0.0, 0.0, named()), board(4.0, 1.0, named()));
        let (mut whole, mut split) = (SpringBank::new(), SpringBank::new());
        let mut parts = SpringParts::default();
        let doc = |node: &Value| SceneDoc::split(node.clone());
        whole.retarget(&start);
        split.retarget_doc_with(&doc(&start), &mut parts);
        whole.retarget(&end);
        let end_doc = doc(&end);
        split.retarget_doc_with(&end_doc, &mut parts);
        for _ in 0..3 {
            assert_eq!(
                split.apply_doc_with(&end_doc, &parts).node(),
                whole.apply(&end)
            );
            assert_eq!(split.apply_doc(&end_doc).node(), whole.apply(&end));
            whole.step(0.07);
            split.step(0.07);
        }
        assert!(split.at_rest());
    }
}
