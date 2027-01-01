//! The keys a canvas declares: `keyMap` names the event a pressed key sends, `keyUpMap` the one its release sends.

use super::*;

impl SceneHost {
    /// The event a canvas key map names for a key code. An entry with modifiers (`Mod+`, `Shift+`, `Alt+`, in that
    /// order) wins over the bare code; a bare entry also answers under modifiers it does not name.
    fn mapped_key(&self, map: &str, code: &str, mods: KeyMods) -> Option<String> {
        let node = self.frame()?;
        let map = node.get("props").unwrap_or(node).get(map)?;
        let mut chord = String::new();
        for (held, prefix) in [
            (mods.ctrl || mods.meta, "Mod+"),
            (mods.shift, "Shift+"),
            (mods.alt, "Alt+"),
        ] {
            if held {
                chord.push_str(prefix);
            }
        }
        chord.push_str(code);
        map.get(&chord)
            .or_else(|| map.get(code))?
            .as_str()
            .map(str::to_owned)
    }

    fn queue_key(&mut self, event: String) {
        self.scene_events.push(mappers::scene::Emit {
            event,
            arg: String::new(),
            payload: serde_json::json!({}),
        });
    }

    /// A key went down (`code`: the keyboard's code, such as `KeyB`). True when the canvas declares it, the host's
    /// cue to keep it from the page; a held key's repeats send nothing.
    pub fn key_down(&mut self, code: &str, mods: KeyMods, repeat: bool) -> bool {
        if !repeat {
            if let Some(up) = self.mapped_key("keyUpMap", code, mods) {
                self.held_keys.retain(|(held, _)| held != code);
                self.held_keys.push((code.to_owned(), up));
            }
        }
        let Some(event) = self.mapped_key("keyMap", code, mods) else {
            return false;
        };
        if !repeat {
            self.queue_key(event);
        }
        true
    }

    /// A key came up: the release its press announced is sent, whatever is held or focused by now.
    pub fn key_up(&mut self, code: &str) {
        if let Some(at) = self.held_keys.iter().position(|(held, _)| held == code) {
            let (_, event) = self.held_keys.remove(at);
            self.queue_key(event);
        }
    }

    /// The window lost the keyboard and will not hear the held keys come up: each release is sent now.
    pub fn release_keys(&mut self) {
        for (_, event) in std::mem::take(&mut self.held_keys) {
            self.queue_key(event);
        }
    }
}

#[cfg(test)]
mod key_tests {
    use super::*;

    fn board() -> SceneHost {
        let mut host = SceneHost::new();
        host.set_scene(serde_json::json!({
            "type": "canvas", "mode": "2d", "projection": "free", "camera": {"zoom": 1}, "drawables": [],
            "keyMap": {"KeyW": "WALK", "Space": "CUT", "Shift+Tab": "BACK", "Tab": "NEXT", "Mod+KeyZ": "UNDO"},
            "keyUpMap": {"KeyW": "STAND"}
        }))
        .unwrap();
        host.take_scene_events();
        host
    }

    fn sent(host: &mut SceneHost) -> Vec<String> {
        host.take_scene_events()
            .into_iter()
            .map(|emit| emit.event)
            .collect()
    }

    const BARE: KeyMods = KeyMods {
        shift: false,
        alt: false,
        ctrl: false,
        meta: false,
    };

    #[test]
    fn a_declared_key_sends_its_event_once_and_its_release() {
        let mut host = board();
        assert!(host.key_down("KeyW", BARE, false));
        assert!(
            host.key_down("KeyW", BARE, true),
            "a repeat is still the canvas's"
        );
        host.key_up("KeyW");
        host.key_up("KeyW");
        assert_eq!(sent(&mut host), ["WALK", "STAND"]);
    }

    #[test]
    fn a_window_that_loses_the_keyboard_releases_what_is_held() {
        let mut host = board();
        host.key_down("KeyW", BARE, false);
        host.key_down("Space", BARE, false);
        host.release_keys();
        host.key_up("KeyW");
        assert_eq!(sent(&mut host), ["WALK", "CUT", "STAND"]);
    }

    #[test]
    fn an_entry_with_modifiers_wins_and_a_bare_one_answers_under_others() {
        let mut host = board();
        host.key_down(
            "Tab",
            KeyMods {
                shift: true,
                ..BARE
            },
            false,
        );
        host.key_down("Tab", KeyMods { alt: true, ..BARE }, false);
        host.key_down("KeyZ", KeyMods { meta: true, ..BARE }, false);
        host.key_down("KeyZ", KeyMods { ctrl: true, ..BARE }, false);
        assert_eq!(sent(&mut host), ["BACK", "NEXT", "UNDO", "UNDO"]);
    }

    #[test]
    fn control_a_key_the_canvas_does_not_declare_is_left_to_the_page() {
        let mut host = board();
        assert!(!host.key_down("KeyQ", BARE, false));
        assert!(
            !host.key_down("KeyZ", BARE, false),
            "declared only with Mod"
        );
        host.key_up("KeyQ");
        host.release_keys();
        assert!(sent(&mut host).is_empty());
    }
}
