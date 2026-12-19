//! A scene as the kernel hands it in process (its render-ui props as kernel values), read without a text form: each
//! top-level drawable is converted once per kernel allocation and shared from then on, and a draw-shape material's
//! WGSL is held by the kernel's own string, never copied into the node.

use orbital_canvas_base::scene_doc::{HeldMaterials, SceneDoc, HELD_MATERIAL};
use orbital_core_base::value::{Shared, Value as KernelValue};
use serde_json::Value;
use orbital_canvas_base::targets::FrameMap as HashMap;
use std::sync::Arc;

/// Marks a [`HELD_MATERIAL`] id taken from a kernel string's allocation, apart from the ids a page hands over.
const KERNEL_MATERIAL: u64 = 1 << 63;

/// What the last scene read from kernel values was converted to, by the kernel allocation each part came from. The
/// kernel values are kept, so an allocation is never reused for another value while its conversion is held.
/// The frame last converted: its kernel value, the theme it was read under, whether it was kept, the node made and the
/// material ids it names.
type KeptFrame = (KernelValue, Option<Value>, bool, Arc<Value>, Vec<u64>);

#[derive(Default)]
pub struct KernelSceneMemo {
    frame: Option<KeptFrame>,
    drawables: HashMap<usize, (KernelValue, Arc<Value>, Vec<u64>)>,
    strings: HashMap<u64, Shared<String>>,
    /// The material ids the value being converted names.
    naming: Vec<u64>,
    /// Materials are written as their text (a host that hands the scene on whole), not as references.
    inline_materials: bool,
    /// Drawables of the last scene converted, the rest having been shared (observability).
    pub converted: usize,
}

fn allocation(value: &KernelValue) -> Option<usize> {
    match value {
        KernelValue::Object(fields) => Some(Shared::as_ptr(fields) as usize),
        KernelValue::Array(items) => Some(Shared::as_ptr(items) as usize),
        _ => None,
    }
}

fn same_allocation(a: &KernelValue, b: &KernelValue) -> bool {
    match (a, b) {
        (KernelValue::Object(a), KernelValue::Object(b)) => Shared::ptr_eq(a, b),
        _ => false,
    }
}

impl KernelSceneMemo {
    /// A memo whose scenes carry each material's WGSL as text, for a host that maps the scene in another holder.
    pub fn with_inline_materials() -> Self {
        Self { inline_materials: true, ..Self::default() }
    }

    /// The scene of `pattern` whose props the kernel handed over as `props`: its frame (every prop but the drawables,
    /// as [`super::scene::host_node`] makes it) and, when the pattern walks drawables, each drawable converted only
    /// when its kernel allocation is new; `split: false` keeps the scene whole. Draw-shape materials go into `materials`.
    pub fn doc(
        &mut self,
        pattern: &str,
        props: &KernelValue,
        canvas_theme: Option<&Value>,
        split: bool,
        materials: &mut Arc<HeldMaterials>,
    ) -> SceneDoc {
        let listed = match props {
            KernelValue::Object(fields) => match fields.get("drawables") {
                Some(KernelValue::Array(items)) if items.as_boxed_or_empty().is_some() => Some(items.clone()),
                _ => None,
            },
            _ => None,
        };
        let mode = match props {
            KernelValue::Object(fields) => match fields.get("mode") {
                Some(KernelValue::String(mode)) => Some(mode.as_str().to_string()),
                _ => None,
            },
            _ => None,
        };
        let walks = split && listed.is_some() && super::scene::pattern_walks_drawables(Some(pattern), mode.as_deref());
        let (frame, frame_names) = match &self.frame {
            Some((from, theme, split, frame, names))
                if same_allocation(from, props) && theme.as_ref() == canvas_theme && *split == walks =>
            {
                (Arc::clone(frame), names.clone())
            }
            _ => {
                self.naming.clear();
                let fields: serde_json::Map<String, Value> = match props {
                    KernelValue::Object(fields) => fields
                        .iter()
                        .filter(|(key, _)| !(walks && key.as_str() == "drawables"))
                        .map(|(key, field)| (key.to_string(), self.convert(field, materials)))
                        .collect(),
                    _ => serde_json::Map::new(),
                };
                let names = std::mem::take(&mut self.naming);
                let frame = Arc::new(super::scene::host_node(pattern, Value::Object(fields), canvas_theme));
                self.frame = Some((props.clone(), canvas_theme.cloned(), walks, Arc::clone(&frame), names.clone()));
                (frame, names)
            }
        };
        let listed = match listed.filter(|_| walks) {
            Some(listed) => listed,
            None => {
                self.drawables.clear();
                self.converted = 0;
                self.prune(frame_names.iter(), materials);
                return SceneDoc::whole(frame);
            }
        };
        let drawables = self.drawables(listed.as_boxed_or_empty().unwrap_or(&[]), &frame_names, materials);
        SceneDoc { frame, drawables: Some(Arc::new(drawables)) }
    }

    /// Each of the kernel's drawables `listed` as canvas JSON, converted only when its kernel allocation is new since
    /// the last list, and handed back as the last list's drawable of its id when it converts equal to it; the kernel
    /// strings neither these nor `frame_names` name any more are let go.
    pub fn drawables(&mut self, listed: &[KernelValue], frame_names: &[u64], materials: &mut Arc<HeldMaterials>) -> Vec<Arc<Value>> {
        let mut before = std::mem::take(&mut self.drawables);
        let last: HashMap<String, Arc<Value>> = before
            .values()
            .filter_map(|(_, json, _)| json.get("id").and_then(Value::as_str).map(|id| (id.to_string(), Arc::clone(json))))
            .collect();
        let mut converted = 0;
        let drawables: Vec<Arc<Value>> = listed
            .iter()
            .map(|item| {
                let at = allocation(item);
                let kept = at.and_then(|at| before.remove(&at));
                let (json, names) = match kept {
                    Some((_, json, names)) => (json, names),
                    None => {
                        converted += 1;
                        self.naming.clear();
                        let read = orbital_canvas_base::exact_ints::exact_ints(self.convert(item, materials));
                        // A value the kernel rebuilt equal to the last one is that one, so every pass after this one
                        // knows it unchanged by identity.
                        let json = match read.get("id").and_then(Value::as_str).and_then(|id| last.get(id)) {
                            Some(same) if **same == read => Arc::clone(same),
                            _ => Arc::new(read),
                        };
                        (json, std::mem::take(&mut self.naming))
                    }
                };
                if let Some(at) = at {
                    self.drawables.insert(at, (item.clone(), Arc::clone(&json), names));
                }
                json
            })
            .collect();
        self.converted = converted;
        let named: Vec<u64> = self.drawables.values().flat_map(|(_, _, names)| names.iter().copied()).collect();
        self.prune(frame_names.iter().chain(named.iter()), materials);
        drawables
    }

    /// `value` as canvas JSON; a draw-shape's material WGSL becomes a [`HELD_MATERIAL`] reference to the kernel string.
    fn convert(&mut self, value: &KernelValue, materials: &mut Arc<HeldMaterials>) -> Value {
        match value {
            KernelValue::Object(fields) => {
                let shape = matches!(fields.get("type"), Some(KernelValue::String(t)) if t.as_str() == "draw-shape");
                Value::Object(
                    fields
                        .iter()
                        .map(|(key, field)| {
                            let field = match (shape && key.as_str() == "material", field) {
                                (true, KernelValue::Object(material)) => Value::Object(
                                    material
                                        .iter()
                                        .map(|(k, v)| match (k.as_str(), v) {
                                            ("wgsl", KernelValue::String(text)) => {
                                                (k.to_string(), self.hold(text, materials))
                                            }
                                            _ => (k.to_string(), self.convert(v, materials)),
                                        })
                                        .collect(),
                                ),
                                _ => self.convert(field, materials),
                            };
                            (key.to_string(), field)
                        })
                        .collect(),
                )
            }
            KernelValue::Array(items) => Value::Array(items.view().iter().map(|item| self.convert(&item, materials)).collect()),
            leaf => serde_json::to_value(leaf).unwrap_or(Value::Null),
        }
    }

    /// Lets go of every kernel string no part of the scene names any more, and its material.
    fn prune<'a>(&mut self, named: impl Iterator<Item = &'a u64>, materials: &mut Arc<HeldMaterials>) {
        let named: orbital_canvas_base::targets::FrameSet<u64> = named.copied().collect();
        let gone: Vec<u64> = self.strings.keys().filter(|id| !named.contains(id)).copied().collect();
        if gone.is_empty() {
            return;
        }
        let held = Arc::make_mut(materials);
        for id in gone {
            self.strings.remove(&id);
            held.remove(&id);
        }
    }

    fn hold(&mut self, text: &Shared<String>, materials: &mut Arc<HeldMaterials>) -> Value {
        if self.inline_materials {
            return Value::String(text.to_string());
        }
        let id = KERNEL_MATERIAL | Shared::as_ptr(text) as u64;
        self.naming.push(id);
        if let std::collections::hash_map::Entry::Vacant(slot) = self.strings.entry(id) {
            slot.insert(text.clone());
            Arc::make_mut(materials).insert(id, orbital_canvas_base::shaders::held_material(text.as_str()));
        }
        serde_json::json!({ HELD_MATERIAL: id })
    }
}
