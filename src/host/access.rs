//! What assistive technology and text input reach: the semantic tree, typed text, editing keys and access actions.

use super::*;
use orbital_core_base::canvas_wire::{SemanticEntry, SemanticRect, SemanticTree};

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

fn semantic_entry(n: &mappers::scene::SemanticNode) -> SemanticEntry<'_> {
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
            rect: crate::packet::Rect {
                x: 1.0,
                y: 2.0,
                w: 3.0,
                h: 0.1,
            },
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
        let entries = SemanticTree([&bare, &full].into_iter().map(semantic_entry).collect());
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

#[cfg(test)]
mod drawn_tests {
    use super::*;
    use serde_json::json;

    /// A 2D figure in a board's origin and a 3D board of one walker and its camera, all at `x`, sliding in 200 ms.
    fn page(x: f64) -> serde_json::Value {
        let spring = json!({"stiffness": 260, "damping": 24});
        json!({"type": "canvas", "mode": "2d", "projection": "free", "scale": 1.0,
            "origins": {"page": {"x": 10, "y": 20}, "board": {"x": 5, "y": 5, "scale": 2.0, "origin": "page"}},
            "drawables": [
                {"type": "draw-group", "id": "board:a:hero", "origin": "board", "position": {"x": x, "y": 1}, "spring": spring, "items": [
                    {"type": "draw-shape", "id": "hat", "shape": "rect", "position": {"x": 3, "y": 0}, "width": 1, "height": 1, "fill": "#ff0000"}]},
                {"type": "draw-scene3d", "id": "board3d", "position": {"x": 0, "y": 0}, "width": 100, "height": 100, "scene": {
                    "drawables": [{"type": "draw-group", "id": "board3d:hero", "position": {"x": x, "y": 0.0, "z": 2.0}, "items": []}],
                    "camera": {"mode": "perspective", "pos": {"x": x, "y": 9.0, "z": 5.0}, "target": {"x": x, "y": 0.0, "z": 0.0}},
                    "glide": {"ms": 200, "ids": ["board3d:hero"], "camera": true}}}]})
    }

    fn read(host: &SceneHost, figure: &str, camera: &str) -> serde_json::Value {
        orbital_core_base::json_value::from_json_str(&host.drawn(figure, camera).unwrap()).unwrap()
    }

    #[test]
    fn what_is_drawn_is_told_mid_glide_and_not_what_was_declared() {
        let mut host = SceneHost::new();
        host.set_clock(0.0);
        host.set_scene(page(0.0)).unwrap();
        assert_eq!(
            read(&host, "board3d:hero", "board3d"),
            json!({"figure": [0.0, 0.0, 2.0], "camera": [0.0, 9.0, 5.0, 0.0, 0.0, 0.0]})
        );
        host.set_scene(page(4.0)).unwrap();
        host.set_clock(100.0);
        let half = read(&host, "board3d:hero", "board3d");
        for at in ["/figure/0", "/camera/0", "/camera/3"] {
            let x = half
                .pointer(at)
                .and_then(serde_json::Value::as_f64)
                .unwrap();
            assert!(x > 1.0 && x < 3.0, "{at} is {x}, halfway to 4");
        }
        host.set_clock(400.0);
        assert_eq!(
            read(&host, "board3d:hero", "")["figure"],
            json!([4.0, 0.0, 2.0]),
            "control: it arrives"
        );
    }

    #[test]
    fn a_figure_is_told_in_page_pixels_through_its_origins_and_groups() {
        let mut host = SceneHost::new();
        host.set_scene(page(4.0)).unwrap();
        assert_eq!(
            read(&host, "board:a:hero", "hat"),
            json!({"figure": [23.0, 27.0], "camera": [29.0, 27.0]})
        );
    }

    #[test]
    fn a_scene_inside_a_group_of_its_own_name_is_still_found() {
        let mut held = page(4.0);
        let scene = held["drawables"][1].take();
        held["drawables"][1] = json!({"type": "draw-group", "id": "board3d", "position": {"x": 0, "y": 0}, "items": [scene]});
        let mut host = SceneHost::new();
        host.set_scene(held).unwrap();
        assert_eq!(
            read(&host, "board3d:hero", "board3d"),
            json!({"figure": [4.0, 0.0, 2.0], "camera": [4.0, 9.0, 5.0, 4.0, 0.0, 0.0]})
        );
    }

    #[test]
    fn nothing_drawn_by_that_name_is_null() {
        let mut host = SceneHost::new();
        assert_eq!(
            read(&host, "board:a:hero", ""),
            json!({"figure": null, "camera": null}),
            "nothing is drawn yet"
        );
        host.set_scene(page(0.0)).unwrap();
        assert_eq!(
            read(&host, "board:a:ghost", ""),
            json!({"figure": null, "camera": null})
        );
    }
}

impl SceneHost {
    /// Where the current frame shows a figure and a camera, springs and glides included, as JSON
    /// `{ "figure": [..] | null, "camera": [..] | null }` ([`mappers::game_canvas_2d::drawn_at`]); an empty id is null.
    pub fn drawn(
        &self,
        figure: &str,
        camera: &str,
    ) -> std::result::Result<String, mappers::error::CanvasSceneError> {
        let shown = self
            .scene
            .as_ref()
            .map(|scene| self.springs.apply_doc_with(scene, &self.spring_parts));
        let at = |id: &str| match &shown {
            Some(shown) if !id.is_empty() => mappers::game_canvas_2d::drawn_at(shown, id),
            _ => Ok(None),
        };
        Ok(serde_json::json!({ "figure": at(figure)?, "camera": at(camera)? }).to_string())
    }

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
        let nodes = SemanticTree(tree.iter().map(semantic_entry).collect());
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
