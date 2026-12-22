//! What assistive technology and text input reach: the semantic tree, typed text, editing keys and access actions.

use super::*;

/// Modifier keys held with a key press.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct KeyMods {
    pub shift: bool,
    pub alt: bool,
    pub ctrl: bool,
    pub meta: bool,
}

/// What an assistive technology asks of a semantic node.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AccessAction {
    Focus,
    Activate,
    Increment,
    Decrement,
}

impl AccessAction {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Focus => "focus",
            Self::Activate => "activate",
            Self::Increment => "increment",
            Self::Decrement => "decrement",
        }
    }
}

/// One semantic node as a host receives it. Positions are `f64`: the wire has always carried the `f32` widened.
#[derive(serde::Serialize)]
#[serde(rename_all = "camelCase")]
struct SemanticEntry<'a> {
    id: &'a str,
    role: &'a str,
    name: &'a str,
    #[serde(skip_serializing_if = "Option::is_none")]
    value: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    checked: Option<bool>,
    disabled: bool,
    focused: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    caret: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    selection_start: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    selection_end: Option<usize>,
    multiline: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    level: Option<u8>,
    #[serde(skip_serializing_if = "Option::is_none")]
    href: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    expanded: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    owner: Option<&'a str>,
    order: f64,
    rect: SemanticRect,
}

#[derive(serde::Serialize)]
struct SemanticRect {
    x: f64,
    y: f64,
    w: f64,
    h: f64,
}

impl<'a> From<&'a mappers::scene::SemanticNode> for SemanticEntry<'a> {
    fn from(n: &'a mappers::scene::SemanticNode) -> Self {
        SemanticEntry {
            id: &n.id,
            role: &n.role,
            name: &n.name,
            value: n.value.as_deref(),
            checked: n.checked,
            disabled: n.disabled,
            focused: n.focused,
            caret: n.caret,
            selection_start: n.selection_start,
            selection_end: n.selection_end,
            multiline: n.multiline,
            level: n.level,
            href: n.href.as_deref(),
            expanded: n.expanded,
            owner: n.owner.as_deref(),
            order: f64::from(n.reading_position()),
            rect: SemanticRect {
                x: f64::from(n.rect.x),
                y: f64::from(n.rect.y),
                w: f64::from(n.rect.w),
                h: f64::from(n.rect.h),
            },
        }
    }
}

#[cfg(test)]
mod semantic_entry_tests {
    use super::*;

    #[test]
    fn a_semantic_entry_keeps_its_wire_bytes() {
        let bare = mappers::scene::SemanticNode {
            id: "a".into(),
            role: "button".into(),
            name: "Go".into(),
            value: None,
            checked: None,
            disabled: false,
            focused: true,
            caret: None,
            selection_start: None,
            selection_end: None,
            multiline: false,
            level: None,
            href: None,
            expanded: None,
            owner: None,
            order: None,
            rect: crate::packet::Rect { x: 1.0, y: 2.0, w: 3.0, h: 0.1 },
            fixed: false,
        };
        let full = mappers::scene::SemanticNode {
            value: Some("v".into()),
            checked: Some(true),
            caret: Some(1),
            selection_start: Some(0),
            selection_end: Some(1),
            level: Some(2),
            href: Some("/x".into()),
            expanded: Some(false),
            owner: Some("o".into()),
            order: Some(5.0),
            ..bare.clone()
        };
        let entries: Vec<SemanticEntry> = [&bare, &full].into_iter().map(SemanticEntry::from).collect();
        assert_eq!(
            serde_json::to_string(&entries).unwrap(),
            concat!(
                r#"[{"id":"a","role":"button","name":"Go","disabled":false,"focused":true,"multiline":false,"#,
                r#""order":2.0,"rect":{"x":1.0,"y":2.0,"w":3.0,"h":0.10000000149011612}},"#,
                r#"{"id":"a","role":"button","name":"Go","value":"v","checked":true,"disabled":false,"focused":true,"#,
                r#""caret":1,"selectionStart":0,"selectionEnd":1,"multiline":false,"level":2,"href":"/x","#,
                r#""expanded":false,"owner":"o","order":5.0,"rect":{"x":1.0,"y":2.0,"w":3.0,"h":0.10000000149011612}}]"#
            )
        );
    }
}

impl SceneHost {
    /// A number that moves whenever [`Self::semantic_tree`] would answer differently (the nodes were replaced, or the
    /// page scrolled) and stays while it would not: a host reads the tree again only when this moves.
    pub fn semantic_revision(&self) -> u32 {
        let now = (self.semantic_installs, self.page_scroll.offset.to_bits());
        let mut seen = self
            .semantic_seen
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if seen.0 != now {
            *seen = (now, seen.1.wrapping_add(1));
        }
        seen.1
    }

    /// [`Self::semantic_tree`] as a JSON array in reading order, each node's rect in CSS pixels.
    pub fn semantic_tree_json(&self) -> String {
        let revision = self.semantic_revision();
        let mut kept = self
            .semantic_json
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some((_, json)) = kept.as_ref().filter(|(at, _)| *at == revision) {
            return json.clone();
        }
        #[cfg(test)]
        self.semantic_json_builds
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let tree = self.semantic_tree();
        let nodes: Vec<SemanticEntry> = tree.iter().map(SemanticEntry::from).collect();
        let json = serde_json::to_string(&nodes).expect("strings, numbers and booleans serialize");
        *kept = Some((revision, json.clone()));
        json
    }

    /// The semantic tree of the current scene, in reading order.
    pub fn semantic_tree(&self) -> Vec<mappers::scene::SemanticNode> {
        let offset = self.page_scroll.offset;
        self.semantic
            .iter()
            .map(|node| {
                let mut node = node.clone();
                if !node.fixed {
                    node.rect.y -= offset;
                }
                node
            })
            .collect()
    }

    /// Text for the focused text field (`composing`: the input method's preedit).
    pub fn text_input(&mut self, target: &str, text: &str, composing: bool) {
        self.queue_canvas_event(
            "textInputEvent",
            serde_json::json!({ "target": target, "text": text, "composing": composing }),
        );
    }

    /// An editing key for the focused text field.
    pub fn key_input(&mut self, target: &str, key: &str, mods: KeyMods) {
        self.queue_canvas_event(
            "keyEvent",
            serde_json::json!({
                "target": target, "key": key,
                "shift": mods.shift, "alt": mods.alt, "ctrl": mods.ctrl, "meta": mods.meta,
            }),
        );
    }

    /// An assistive technology acted on a node of the semantic tree.
    pub fn access_action(&mut self, target: &str, action: AccessAction) {
        self.queue_canvas_event(
            "accessEvent",
            serde_json::json!({ "target": target, "action": action.as_str() }),
        );
    }
}
