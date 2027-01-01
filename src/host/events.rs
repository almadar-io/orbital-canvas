//! Events a scene sends back to the program: the canvas events it declares and the pointer, scroll and measure reports.

use super::*;

/// One queued scene event as a host receives it.
pub(crate) fn queued_event(emit: mappers::scene::Emit) -> QueuedEvent {
    let payload = emit.delivered();
    QueuedEvent {
        event: emit.event,
        payload,
    }
}

#[cfg(test)]
mod queued_event_tests {
    use super::*;

    #[test]
    fn a_queued_event_keeps_its_wire_bytes() {
        let emit = |arg: &str| mappers::scene::Emit {
            event: "TAP".into(),
            arg: arg.into(),
            payload: serde_json::json!({ "id": "n" }),
        };
        let events: Vec<QueuedEvent> = [emit(""), emit("shape")]
            .into_iter()
            .map(queued_event)
            .collect();
        assert_eq!(
            serde_json::to_string(&events).unwrap(),
            r#"[{"event":"TAP","payload":{"id":"n"}},{"event":"TAP","payload":{"shape":{"id":"n"}}}]"#
        );
    }
}

impl SceneHost {
    /// The prop `name` of the current canvas node, when it declares it.
    pub(super) fn canvas_event(&self, name: &str) -> Option<String> {
        self.frame().and_then(|node| {
            node.get("props")
                .unwrap_or(node)
                .get(name)
                .and_then(serde_json::Value::as_str)
                .map(str::to_owned)
        })
    }

    pub(super) fn queue_canvas_event(&mut self, name: &str, payload: serde_json::Value) {
        if let Some(event) = self.canvas_event(name) {
            self.scene_events.push(mappers::scene::Emit {
                event,
                arg: String::new(),
                payload,
            });
        }
    }

    /// Queue one `directionEvent` when the canvas's declared `direction` (the program renders it from the page
    /// locale) differs from the one last sent.
    pub(super) fn report_direction(&mut self) {
        if self.canvas_event("directionEvent").is_none() {
            return;
        }
        let Some(direction) = self.canvas_event("direction") else {
            return;
        };
        if self.direction_reported.as_deref() == Some(direction.as_str()) {
            return;
        }
        self.queue_canvas_event(
            "directionEvent",
            serde_json::json!({ "direction": direction }),
        );
        self.direction_reported = Some(direction);
    }

    /// Queue one `motionEvent` with the host's reduced-motion preference when it differs from the one last sent.
    pub(super) fn report_motion(&mut self) {
        if self.canvas_event("motionEvent").is_none() {
            return;
        }
        let reduced = !self.motion;
        if self.motion_reported == Some(reduced) {
            return;
        }
        self.queue_canvas_event("motionEvent", serde_json::json!({ "reduced": reduced }));
        self.motion_reported = Some(reduced);
    }

    /// Queue one `resizeEvent` (CSS pixels) when the size differs from the one last sent.
    pub(super) fn report_resize(&mut self) {
        let Some((w, h)) = self.viewport else { return };
        let size = (w as f32 / self.density, h as f32 / self.density);
        if self.resize_reported == Some(size) || self.canvas_event("resizeEvent").is_none() {
            return;
        }
        self.queue_canvas_event(
            "resizeEvent",
            serde_json::json!({ "width": size.0, "height": size.1 }),
        );
        self.resize_reported = Some(size);
    }

    /// Queue one `measureEvent` when the measured sizes differ from the list last reported, once no theme face is still
    /// downloading (sizes shaped in the fallback face are not the page's). True when the sizes differ from that list.
    pub(super) fn report_measured(&mut self) -> bool {
        if asset::faces_loading() {
            return false;
        }
        let current: Vec<(String, f32, f32, u32)> = self
            .measured
            .iter()
            .map(|m| (m.id.clone(), m.width, m.height, m.lines))
            .collect();
        if current == self.measure_reported {
            return false;
        }
        let event = self.frame().and_then(|node| {
            node.get("props")
                .unwrap_or(node)
                .get("measureEvent")
                .and_then(serde_json::Value::as_str)
                .map(str::to_owned)
        });
        if let Some(event) = event {
            let items: Vec<serde_json::Value> = current
                .iter()
                .map(|(id, width, height, lines)| {
                    serde_json::json!({ "id": id, "width": width, "height": height, "lines": lines })
                })
                .collect();
            self.scene_events.push(mappers::scene::Emit {
                event,
                arg: String::new(),
                payload: serde_json::json!({ "items": items }),
            });
        }
        self.measure_reported = current;
        true
    }

    /// Queue one `settledEvent` for a scene the program set, at the first layout of it in which no theme face is
    /// still downloading and the measured sizes are the ones already reported: the program has every size this scene
    /// gives. A layout whose sizes changed sends `measureEvent` and leaves the report owed to the scene that answers it.
    pub(super) fn report_settled(&mut self, measured_changed: bool) {
        if !self.settle_due || measured_changed || asset::faces_loading() {
            return;
        }
        if self.canvas_event("settledEvent").is_some() {
            self.settled_sent += 1;
            self.queue_canvas_event(
                "settledEvent",
                serde_json::json!({ "n": self.settled_sent }),
            );
        }
        self.settle_due = false;
    }

    /// Queue one `originsEvent` when the frame's origins resolve to page offsets other than the ones last reported: the
    /// program reads a rect placed in an origin at its page position from them.
    pub(super) fn report_origins(&mut self) {
        let Some((event, current)) = self.frame().and_then(|node| {
            let props = node.get("props").unwrap_or(node);
            let event = props
                .get("originsEvent")
                .and_then(serde_json::Value::as_str)?
                .to_owned();
            let current = mappers::game_canvas_2d::frame_origins(props).ok()?;
            Some((event, current))
        }) else {
            return;
        };
        if current == self.origins_reported {
            return;
        }
        let offsets: serde_json::Map<String, serde_json::Value> = current
            .iter()
            .map(|(id, x, y, scale)| {
                (
                    id.clone(),
                    serde_json::json!({ "x": x, "y": y, "scale": scale }),
                )
            })
            .collect();
        self.scene_events.push(mappers::scene::Emit {
            event,
            arg: String::new(),
            payload: serde_json::json!({ "offsets": offsets }),
        });
        self.origins_reported = current;
    }

    /// Queue one `assetsEvent` when the assets the scene asks for stand differently from the counts last sent:
    /// how many it asks for, and how many of them are ready, failed or still loading.
    pub(super) fn report_assets(&mut self) {
        if self.canvas_event("assetsEvent").is_none() {
            return;
        }
        let states: Vec<asset::AssetState> = self
            .scene_assets
            .iter()
            .map(|url| asset::asset_state(url))
            .collect();
        let count = |state: asset::AssetState| states.iter().filter(|s| **s == state).count();
        let current = serde_json::json!({
            "total": states.len(),
            "ready": count(asset::AssetState::Ready),
            "failed": count(asset::AssetState::Failed),
            "pending": count(asset::AssetState::Pending),
        });
        if self.assets_reported.as_ref() == Some(&current) {
            return;
        }
        self.queue_canvas_event("assetsEvent", current.clone());
        self.assets_reported = Some(current);
    }

    /// Whether scene events are queued that the host has not taken yet.
    pub fn has_scene_events(&self) -> bool {
        !self.scene_events.is_empty()
    }

    /// Drain the scene events that taps queued (`[{event, payload}]` for the host to send).
    pub fn take_scene_events(&mut self) -> Vec<mappers::scene::Emit> {
        std::mem::take(&mut self.scene_events)
    }

    /// Drain and return all queued input events since the last call to this method or `render`.
    pub fn take_input_events(&mut self) -> Vec<InputEvent> {
        std::mem::take(&mut self.input_queue)
    }
}
