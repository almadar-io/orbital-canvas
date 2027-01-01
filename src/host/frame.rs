//! The scene's clock and frames: when it wants one, and the packet it draws at the clock.

use super::*;

/// What a web canvas still owes its page between ticks.
#[derive(Debug, Default)]
pub(crate) struct Owed {
    moving: bool,
    rendered: bool,
}

impl Owed {
    /// Whether this tick draws for movement: it moves, or the last tick did and the settled state is not drawn yet
    /// (an animation can end between two ticks of a hidden tab).
    pub(crate) fn frame(&mut self, moving: bool) -> bool {
        let owed = moving || self.moving;
        self.moving = moving;
        owed
    }

    pub(crate) fn rendered(&mut self) {
        self.rendered = true;
    }

    /// `wait`, save right after a render: one more tick, since a following camera told the time that same instant has
    /// not moved yet.
    pub(crate) fn again(&mut self, wait: Option<f64>) -> Option<f64> {
        if std::mem::take(&mut self.rendered) {
            Some(0.0)
        } else {
            wait
        }
    }
}

impl SceneHost {
    /// [`Self::wants_frames`] for a host that may stop ticking: also true once after movement ends.
    pub fn frame_due(&mut self) -> bool {
        let moving = self.moving();
        let owed = self.owed.frame(moving);
        owed || self
            .clocked_material_periods()
            .any(|period| self.period_due(period))
    }

    /// The host drew the current frame.
    pub fn rendered(&mut self) {
        self.owed.rendered();
    }

    /// [`Self::next_frame_ms`] as asked after a tick: 0 once right after [`Self::rendered`].
    pub fn again_ms(&mut self) -> Option<f64> {
        let wait = self.next_frame_ms();
        self.owed.again(wait)
    }

    /// Hand the renderer the host's frame clock (ms, any monotonic origin) before a `render`. The
    /// first value is scene time zero.
    pub fn set_clock(&mut self, ms: f64) {
        let first = self.clock_epoch.is_none();
        self.clock_epoch.get_or_insert(ms);
        let elapsed = ((ms - self.clock_ms) / 1000.0).max(0.0);
        let dt = elapsed as f32;
        self.prev_clock_ms = if first {
            f64::NEG_INFINITY
        } else {
            self.clock_ms
        };
        self.clock_ms = ms;
        let gliding = self.live_glides(&self.live_scenes3d);
        self.springs_moved = !first && self.springs.step(elapsed);
        if self.springs_moved {
            match gliding.filter(|_| !self.springs.at_rest()) {
                Some(scenes) => show_cameras(&self.springs, &scenes, &mut self.live_scenes3d),
                None => self.relayout(),
            }
        }
        if !first {
            self.advance_scroll(dt);
        }
        if let Some(view) = self.view3d.as_mut() {
            self.view3d_moving = view.advance(dt);
        }
    }

    /// The 3D scenes whose cameras alone are on their way, when every one is among `live`, the scenes each frame maps by
    /// itself: such a frame needs its new camera and nothing else mapped again.
    pub(super) fn live_glides(
        &self,
        live: &[mappers::game_canvas_2d::LiveScene3d],
    ) -> Option<Vec<String>> {
        if !self.motion || self.epoch_clock_ms <= 0.0 {
            return None;
        }
        let scenes = self.springs.cameras_alone()?;
        scenes
            .iter()
            .all(|id| live.iter().any(|scene| scene.scene_id() == id))
            .then_some(scenes)
    }

    /// Whether a clocked material declaring frames every `period` ms is due: the clock crossed into a new period since
    /// the tick before it. A period of 0 is due every tick.
    fn period_due(&self, period: f64) -> bool {
        period <= 0.0 || (self.clock_ms / period).floor() != (self.prev_clock_ms / period).floor()
    }

    pub fn set_epoch_clock(&mut self, epoch_ms: f64) {
        if epoch_ms.is_finite() && epoch_ms > 0.0 {
            self.epoch_clock_ms = epoch_ms;
        }
    }

    /// Whether the host allows motion. Off, every animated scene draws its rest frame.
    pub fn set_motion(&mut self, enabled: bool) {
        self.motion = enabled;
        self.report_motion();
        let was_settled = self.springs.settled();
        self.springs.set_motion(enabled);
        if !was_settled && self.springs.settled() {
            self.relayout();
        }
    }

    pub(super) fn scene_time(&self) -> f64 {
        self.clock_ms - self.clock_epoch.unwrap_or(self.clock_ms)
    }

    /// Whether the current scene plays motion the host's reduced-motion setting allows.
    pub fn is_animated(&self) -> bool {
        self.motion
            && self
                .packet
                .as_ref()
                .is_some_and(GameRenderPacket::is_animated)
    }

    /// Whether the host should keep drawing frames: the scene is animated, or assets it asked for
    /// are still arriving. A static, settled scene needs no loop; a new scene or a resize wakes it.
    pub fn wants_frames(&self) -> bool {
        self.moving()
            || self
                .clocked_material_periods()
                .any(|period| self.period_due(period))
    }

    /// When a host with nothing written must call again, in ms from the clock last set: 0 the next animation frame,
    /// more when only a paced material waits for its next period, `None` not until a write.
    pub fn next_frame_ms(&self) -> Option<f64> {
        if self.moving() {
            return Some(0.0);
        }
        self.clocked_material_periods()
            .map(|period| {
                if period <= 0.0 {
                    0.0
                } else {
                    period - self.clock_ms.rem_euclid(period)
                }
            })
            .reduce(f64::min)
    }

    /// What wants a frame now, the clocked materials aside.
    fn moving(&self) -> bool {
        self.view3d_moving
            || self.page_scroll.velocity != 0.0
            || self.scroll_report_pending()
            || self.is_animated()
            || (self.motion
                && self
                    .packet
                    .as_ref()
                    .is_some_and(|p| p.epoch_live(self.epoch_clock_ms)))
            || (self.motion && (self.springs_moved || !self.springs.settled()))
            || (self.motion && self.epoch_clock_ms > 0.0 && !self.live_scenes3d.is_empty())
            || (self.motion
                && self.epoch_clock_ms > 0.0
                && self.liveness.live_at(self.epoch_clock_ms))
            || asset::pending() > 0
            || asset::generation() != self.asset_generation
    }

    /// Whether a material that reads the clock (`live`, a live target, or an `anchor`) is drawn where it shows. On a
    /// canvas that scrolls as a page, a top-level rect is judged by its place against the view; anything the host
    /// cannot place that way (nested, another anchor, animated) counts wherever it is, as on a canvas with no scroll.
    fn clocked_material_periods(&self) -> impl Iterator<Item = f64> + '_ {
        let unread = (self.motion && self.scene.is_none() && self.live_material).then_some(0.0);
        let read = self.motion && self.scene.is_some();
        let view = self
            .scroll_declared()
            .map(|_| self.packet.as_ref().map_or(0.0, |p| p.height));
        unread
            .into_iter()
            .chain(self.liveness.materials.iter().filter_map(
                move |&(live, anchored, rows, period)| {
                    let counts = read && (live || (anchored && self.epoch_clock_ms > 0.0));
                    let shown = match (view, rows) {
                        (Some(height), Some((top, bottom, fixed))) => {
                            let offset = if fixed { 0.0 } else { self.page_scroll.offset };
                            bottom - offset > 0.0 && top - offset < height
                        }
                        _ => true,
                    };
                    (counts && shown).then_some(period)
                },
            ))
    }

    /// The current packet as it draws at the clock's scene time.
    pub fn frame_packet(&self) -> Option<GameRenderPacket> {
        self.frame_packet_at(false)
    }

    /// Hand `draw` the current frame, as [`Self::frame_packet`] would make it. A packet drawn at no page scroll, not
    /// re-mapped by the clock and showing no live 3D scene is kept between frames: only its animated commands and its
    /// clock, pointer and material times are brought up to date. On a page that scrolls it keeps the commands far
    /// from the view too, which the renderer skips as off its target: it paints as [`Self::frame_packet`].
    pub fn with_frame_packet<R>(&self, draw: impl FnOnce(&GameRenderPacket) -> R) -> Option<R> {
        let timed = self.motion
            && self.epoch_clock_ms > 0.0
            && self.liveness.timed
            && self.scene.as_ref().is_some_and(|scene| {
                matches!(
                    scene.frame.get("type").and_then(serde_json::Value::as_str),
                    Some("canvas" | "canvas-2d")
                )
            });
        let kept = self.live_scenes3d.is_empty()
            && self.page_scroll.offset == 0.0
            && self
                .view3d
                .as_ref()
                .and_then(scene3d::Scene3DView::camera)
                .is_none()
            && !(timed && self.liveness.live_at(self.epoch_clock_ms));
        if !kept {
            return self.frame_packet_at(false).map(|packet| draw(&packet));
        }
        // a timed scene at rest draws the packet mapped when it settled, any other the installed packet
        let settled = self
            .settled
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let (packet, key) = if timed {
            match settled
                .as_ref()
                .filter(|(mapped_under, _)| *mapped_under == asset::generation())
            {
                Some((_, packet)) => (
                    packet,
                    (
                        true,
                        self.settled_generation
                            .load(std::sync::atomic::Ordering::Relaxed),
                    ),
                ),
                None => {
                    drop(settled);
                    return self.frame_packet_at(false).map(|packet| draw(&packet));
                }
            }
        } else {
            match self.packet.as_ref() {
                Some(packet) => (packet, (false, self.packet_generation)),
                None => return None,
            }
        };
        let mut presented = self
            .presented
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if presented.as_ref().is_none_or(|(from, _, _)| *from != key) {
            let cut = match self.scroll_declared() {
                Some(_) => near_the_view(
                    std::borrow::Cow::Borrowed(packet),
                    -packet.height,
                    2.0 * packet.height,
                ),
                None => packet.clone(),
            };
            // the unplayed commands are kept only where animations are played over the frame
            let source = (!cut.animations.is_empty()).then(|| cut.clone());
            let stale = presented.replace((key, source, cut));
            super::retire::retire(stale);
        }
        let (_, source, frame) = presented.as_mut()?;
        if let Some(source) = source {
            source.resolve_into(
                frame,
                self.scene_time(),
                self.epoch_clock_ms,
                self.motion,
                0.0,
            );
        }
        frame.scroll = 0.0;
        frame.time_ms = self.scene_time();
        if self.epoch_clock_ms > 0.0 {
            crate::targets::stamp_since(frame.draw_commands.make_mut(), self.epoch_clock_ms);
        }
        frame.pointer = self.pointer.map(|(x, y)| packet::Vec2 { x, y });
        Some(draw(frame))
    }

    /// [`Self::frame_packet`] with every command of the page, the ones scrolled far from the view too (the audits read it).
    pub(crate) fn whole_frame_packet(&self) -> Option<GameRenderPacket> {
        self.frame_packet_at(true)
    }

    fn frame_packet_at(&self, whole: bool) -> Option<GameRenderPacket> {
        let mut packet = self.mapped_frame_packet(whole)?;
        if self.motion && self.epoch_clock_ms > 0.0 {
            for live in &self.live_scenes3d {
                let Ok(scene) = live.scene_at(self.epoch_clock_ms) else {
                    continue;
                };
                replace_target_scene(packet.draw_commands.make_mut(), &live.id, scene);
            }
        }
        Some(packet)
    }

    fn mapped_frame_packet(&self, whole: bool) -> Option<GameRenderPacket> {
        if self.motion && self.epoch_clock_ms > 0.0 {
            if let Some(scene) = self.scene.as_ref().filter(|scene| {
                self.liveness.timed
                    && matches!(
                        scene.frame.get("type").and_then(serde_json::Value::as_str),
                        Some("canvas" | "canvas-2d")
                    )
            }) {
                let live = self.liveness.live_at(self.epoch_clock_ms);
                let generation = asset::generation();
                let mut settled = self
                    .settled
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                if live {
                    *settled = None;
                } else if let Some((_, packet)) = settled
                    .as_ref()
                    .filter(|(mapped_under, _)| *mapped_under == generation)
                {
                    return Some(self.present(packet, whole));
                }
                #[cfg(test)]
                self.timed_maps
                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let viewport = self
                    .viewport
                    .map(|(w, h)| (w as f32 / self.density, h as f32 / self.density));
                let mut prepared = self
                    .prepared
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                if prepared.is_none() {
                    #[cfg(test)]
                    self.timed_prepares
                        .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    let shown = (!self.springs.is_empty())
                        .then(|| self.springs.apply_doc_with(scene, &self.spring_parts));
                    *prepared = mappers::game_canvas_2d::prepare_doc(
                        shown.as_ref().unwrap_or(scene),
                        &mut Default::default(),
                    )
                    .ok();
                }
                let remapped = prepared.as_ref().map(|props| {
                    let mut drawables = self
                        .settled_drawables
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    drawables.materials = std::sync::Arc::clone(&self.scene_text.materials);
                    if live {
                        mappers::game_canvas_2d::from_prepared_doc_cached(
                            props,
                            viewport,
                            self.epoch_clock_ms,
                            &mut drawables,
                        )
                        .map(|(packet, _)| packet)
                    } else {
                        mappers::game_canvas_2d::from_prepared_doc_settled(
                            props,
                            viewport,
                            self.epoch_clock_ms,
                            &mut drawables,
                        )
                    }
                });
                if let Some(Ok(packet)) = remapped {
                    if !live {
                        *settled = Some((generation, packet.clone()));
                        self.settled_generation
                            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    }
                    return Some(self.present(&packet, whole));
                }
            }
        }
        let mut packet = self.present(self.packet.as_ref()?, whole);
        if let Some(camera) = self.view3d.as_ref().and_then(scene3d::Scene3DView::camera) {
            if packet
                .draw_commands
                .iter()
                .any(|c| matches!(c, DrawCommand::Scene3D { .. }))
            {
                for command in packet.draw_commands.make_mut() {
                    if let DrawCommand::Scene3D { scene } = command {
                        scene.camera = camera;
                    }
                }
            }
        }
        Some(packet)
    }

    /// A mapped packet as this frame draws it: its animations played at the scene time and the page scroll, the
    /// clock and pointer for materials, and every unpinned command moved up by the scroll. On a canvas that scrolls as
    /// a page, unless `whole`, only the pinned commands and the ones within a view above or below the view are kept.
    pub(super) fn present(&self, packet: &GameRenderPacket, whole: bool) -> GameRenderPacket {
        let offset = self.page_scroll.offset;
        let resolved =
            packet.resolved_at_scroll(self.scene_time(), self.epoch_clock_ms, self.motion, offset);
        let mut packet = if whole || self.scroll_declared().is_none() {
            resolved.into_owned()
        } else {
            let view = resolved.height;
            near_the_view(resolved, offset - view, offset + 2.0 * view)
        };
        packet.scroll = offset;
        packet.time_ms = self.scene_time();
        if self.epoch_clock_ms > 0.0
            && crate::targets::stale_since(&packet.draw_commands, self.epoch_clock_ms)
        {
            crate::targets::stamp_since(packet.draw_commands.make_mut(), self.epoch_clock_ms);
        }
        packet.pointer = self.pointer.map(|(x, y)| packet::Vec2 { x, y });
        packet.scrolled(offset)
    }

    /// Map the current scene again once every asset it asked for has landed (or `timeout` passes):
    /// the one-shot raster path draws a single frame, so it cannot wait for a later `render`.
    pub fn settle_assets(&mut self, timeout: std::time::Duration) {
        let deadline = std::time::Instant::now() + timeout;
        while asset::pending() > 0 && std::time::Instant::now() < deadline {
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        self.asset_generation = asset::generation();
        self.relayout();
    }
}

/// Point the cameras of `scenes` where the springs show them.
pub(super) fn show_cameras(
    springs: &orbital_canvas_base::spring::SpringBank,
    scenes: &[String],
    live: &mut [mappers::game_canvas_2d::LiveScene3d],
) {
    for scene in live
        .iter_mut()
        .filter(|scene| scenes.iter().any(|id| scene.scene_id() == id))
    {
        let id = scene.scene_id().to_owned();
        if let Some(camera) = scene.camera_mut() {
            springs.show_camera(&id, camera);
        }
    }
}

/// The packet with only its pinned commands and those that may paint between `top` and `bottom` (unscrolled
/// coordinates); its pinned and animated ranges follow the commands kept.
fn near_the_view(
    packet: std::borrow::Cow<'_, GameRenderPacket>,
    top: f32,
    bottom: f32,
) -> GameRenderPacket {
    let pinned = |i: usize| {
        packet
            .pinned
            .iter()
            .any(|&(first, end)| i >= first && i < end)
    };
    let keep: Vec<bool> = packet
        .draw_commands
        .iter()
        .enumerate()
        .map(|(i, command)| {
            pinned(i)
                || match crate::vector::command_bounds(command) {
                    crate::vector::RunBounds::Empty => false,
                    crate::vector::RunBounds::Anywhere => true,
                    crate::vector::RunBounds::Box { y0, y1, .. } => y1 >= top && y0 <= bottom,
                }
        })
        .collect();
    let kept_before = |end: usize| keep[..end.min(keep.len())].iter().filter(|k| **k).count();
    let ranges: Vec<(usize, usize)> = packet
        .pinned
        .iter()
        .map(|&(first, end)| (kept_before(first), kept_before(end)))
        .collect();
    let mut out = match packet {
        std::borrow::Cow::Owned(mut owned) => {
            let commands = std::mem::take(&mut owned.draw_commands);
            owned.draw_commands = commands
                .into_iter()
                .zip(&keep)
                .filter_map(|(command, k)| k.then_some(command))
                .collect();
            owned
        }
        std::borrow::Cow::Borrowed(shared) => GameRenderPacket {
            pattern: shared.pattern.clone(),
            width: shared.width,
            height: shared.height,
            background_image: shared.background_image.clone(),
            asset_base_url: shared.asset_base_url.clone(),
            camera: shared.camera,
            draw_commands: shared
                .draw_commands
                .iter()
                .zip(&keep)
                .filter(|(_, k)| **k)
                .map(|(command, _)| command.clone())
                .collect(),
            tick_event: shared.tick_event.clone(),
            draw_event: shared.draw_event.clone(),
            fps: shared.fps,
            animations: shared.animations.clone(),
            time_ms: shared.time_ms,
            pointer: shared.pointer,
            scroll: shared.scroll,
            pinned: Vec::new(),
        },
    };
    out.pinned = ranges;
    // A nested animation addresses its group's inner commands; only its top-level path index is filtered here.
    let mut animations = Vec::with_capacity(out.animations.len());
    for mut animation in std::mem::take(&mut out.animations) {
        match animation.path.first_mut() {
            Some(top) => {
                if !keep.get(*top).copied().unwrap_or(false) {
                    continue;
                }
                *top = kept_before(*top);
                animations.push(animation);
            }
            None => {
                animation.first = kept_before(animation.first);
                animation.end = kept_before(animation.end);
                animations.push(animation);
            }
        }
    }
    out.animations = animations;
    out
}

/// A top-level drawable with a clocked material: live, anchored, the rows it covers (top, bottom, fixed) when plain to
/// read, and the shortest frame period its clocked materials declare (`fps`), 0 for every frame.
pub(crate) type ClockedMaterial = (bool, bool, Option<(f32, f32, bool)>, f64);

/// What keeps a scene moving, read once when it is set: the epoch instant its fx, emitters, text reveals and
/// `startMs` animations have all ended by (infinite while one runs on), whether it has any of them, and each top-level
/// drawable that paints a clocked material.
#[derive(Debug, Clone, Default, PartialEq)]
pub(crate) struct Liveness {
    until: Option<f64>,
    /// The scene has fx, emitters, reveals or `startMs` animations: frames map it again at the epoch clock.
    pub(crate) timed: bool,
    /// Per top-level drawable with a clocked material: live, anchored, and the rows it covers when plain to read.
    pub(crate) materials: Vec<ClockedMaterial>,
}

/// One top-level drawable's share of a scene's [`Liveness`].
#[derive(Debug, Clone, Default, PartialEq)]
pub(crate) struct LivenessPart {
    until: Option<f64>,
    timed: bool,
    material: Option<ClockedMaterial>,
}

impl LivenessPart {
    pub(crate) fn read(drawable: &serde_json::Value) -> Self {
        let Liveness { until, timed, .. } = Liveness::scan(drawable);
        let (live, anchored, period) = clocked(drawable);
        Self {
            until,
            timed,
            material: (live || anchored)
                .then(|| (live, anchored, placed_rows(drawable), period.unwrap_or(0.0))),
        }
    }
}

impl SceneHost {
    /// The liveness of `doc`, reading again only the drawables that are new since the last scene.
    pub(crate) fn read_liveness(
        &mut self,
        doc: &orbital_canvas_base::scene_doc::SceneDoc,
    ) -> Liveness {
        let Some(listed) = &doc.drawables else {
            self.liveness_parts.clear();
            return Liveness::read(&doc.frame);
        };
        let mut parts = std::collections::HashMap::with_capacity(listed.len());
        let mut out = Liveness::scan(&doc.frame);
        let mut materials = Vec::new();
        for drawable in listed.iter() {
            let at = std::sync::Arc::as_ptr(drawable) as usize;
            let part = self
                .liveness_parts
                .remove(&at)
                .filter(|(from, _)| {
                    from.upgrade()
                        .is_some_and(|from| std::sync::Arc::ptr_eq(&from, drawable))
                })
                .map(|(_, part)| part)
                .unwrap_or_else(|| LivenessPart::read(drawable));
            out.until = [out.until, part.until]
                .into_iter()
                .flatten()
                .reduce(f64::max);
            out.timed |= part.timed;
            materials.extend(part.material);
            parts.insert(at, (std::sync::Arc::downgrade(drawable), part));
        }
        materials.append(&mut Liveness::read(&doc.frame).materials);
        out.materials = materials;
        self.liveness_parts = parts;
        out
    }
}

impl Liveness {
    /// The fx, emitter, reveal and `startMs` animation clocks under `node`, its materials aside.
    fn scan(node: &serde_json::Value) -> Self {
        let (timed, until) = mappers::game_canvas_2d::clocked_span(node);
        Self {
            until,
            timed,
            materials: Vec::new(),
        }
    }

    pub(crate) fn read(scene: &serde_json::Value) -> Self {
        let Self { until, timed, .. } = Self::scan(scene);
        let root = scene.get("props").unwrap_or(scene);
        let materials = ["drawables", "children"]
            .into_iter()
            .filter_map(|key| root.get(key).and_then(serde_json::Value::as_array))
            .flatten()
            .filter_map(|drawable| {
                let (live, anchored, period) = clocked(drawable);
                (live || anchored)
                    .then(|| (live, anchored, placed_rows(drawable), period.unwrap_or(0.0)))
            })
            .collect();
        Self {
            until,
            timed,
            materials,
        }
    }

    /// Whether a fx, emitter, reveal or `startMs` animation still runs at `epoch_ms`.
    pub(crate) fn live_at(&self, epoch_ms: f64) -> bool {
        self.until.is_some_and(|until| epoch_ms < until)
    }
}

/// Put `scene` in the render target `id`, wherever the command tree holds it.
pub(super) fn replace_target_scene(
    commands: &mut [DrawCommand],
    id: &str,
    scene: orbital_canvas_base::scene3d::Scene3D,
) -> bool {
    let mut scene = Some(scene);
    replace_in(commands, id, &mut scene)
}

fn replace_in(
    commands: &mut [DrawCommand],
    id: &str,
    scene: &mut Option<orbital_canvas_base::scene3d::Scene3D>,
) -> bool {
    for command in commands {
        match command {
            DrawCommand::Target {
                id: target,
                commands,
                content,
                ..
            } if target == id => {
                let Some(scene) = scene.take() else {
                    return true;
                };
                *commands = vec![DrawCommand::Scene3D {
                    scene: Box::new(scene),
                }]
                .into();
                *content = None;
                return true;
            }
            DrawCommand::Target {
                commands, content, ..
            } if holds_target(commands, id) => {
                if replace_in(commands.make_mut(), id, scene) {
                    *content = None;
                    return true;
                }
            }
            DrawCommand::Shadow { commands, .. }
            | DrawCommand::AdditiveGroup { commands }
            | DrawCommand::Faded { commands, .. }
            | DrawCommand::ClipGroup { commands, .. } => {
                if replace_in(commands, id, scene) {
                    return true;
                }
            }
            _ => {}
        }
    }
    false
}

/// Whether `commands` hold a target `id`, read-only so a shared list stays shared.
fn holds_target(commands: &[DrawCommand], id: &str) -> bool {
    let mut found = false;
    crate::targets::visit(commands, true, &mut |command| {
        found |= matches!(command, DrawCommand::Target { id: target, .. } if target == id);
    });
    found
}

/// Whether `drawable` or anything under it paints a live material or live target, and whether one carries an anchor.
fn clocked(drawable: &serde_json::Value) -> (bool, bool, Option<f64>) {
    let flag = |pointer: &str| {
        drawable
            .pointer(pointer)
            .and_then(serde_json::Value::as_bool)
            .unwrap_or(false)
    };
    let material_live = flag("/material/live");
    let mut anchored = drawable
        .pointer("/material/anchor")
        .is_some_and(|anchor| anchor.as_f64().is_some());
    let target_live = flag("/target/live");
    let mut live = material_live || target_live;
    let material_period = drawable
        .pointer("/material/fps")
        .and_then(serde_json::Value::as_f64)
        .filter(|fps| fps.is_finite() && *fps > 0.0)
        .map_or(0.0, |fps| 1000.0 / fps);
    let mut period = match (material_live || anchored, target_live) {
        (_, true) => Some(0.0),
        (true, false) => Some(material_period),
        (false, false) => None,
    };
    for key in ["props", "drawables", "children", "items"] {
        let mut take = |item: &serde_json::Value| {
            let (l, a, p) = clocked(item);
            live |= l;
            anchored |= a;
            period = match (period, p) {
                (Some(own), Some(theirs)) => Some(own.min(theirs)),
                (own, theirs) => own.or(theirs),
            };
        };
        match drawable.get(key) {
            Some(serde_json::Value::Array(items)) => items.iter().for_each(&mut take),
            Some(child @ serde_json::Value::Object(_)) => take(child),
            _ => {}
        }
    }
    (live, anchored, period)
}

/// The rows a top-level drawable covers and whether it is fixed, when that is plain to read: a `draw-shape` anchored
/// top-left with a numeric place and height, no animation and nothing nested.
fn placed_rows(drawable: &serde_json::Value) -> Option<(f32, f32, bool)> {
    let text = |key: &str| drawable.get(key).and_then(serde_json::Value::as_str);
    if text("type") != Some("draw-shape") || text("anchor") != Some("top-left") {
        return None;
    }
    if [
        "animation",
        "rotate",
        "props",
        "drawables",
        "children",
        "items",
    ]
    .into_iter()
    .any(|key| drawable.get(key).is_some())
    {
        return None;
    }
    let top = drawable.pointer("/position/y")?.as_f64()? as f32;
    let height = drawable.get("height")?.as_f64()? as f32;
    let fixed = drawable
        .get("fixed")
        .and_then(serde_json::Value::as_bool)
        .unwrap_or(false);
    Some((top, top + height, fixed))
}

#[cfg(test)]
mod landing_tests {
    use super::*;
    use serde_json::json;

    fn page(x: f64) -> serde_json::Value {
        json!({"type": "canvas", "mode": "2d", "projection": "free", "scale": 1.0, "drawables": [
            {"type": "draw-scene3d", "id": "board3d", "position": {"x": 0, "y": 0}, "width": 100, "height": 100, "scene": {
                "drawables": [{"type": "draw-group", "id": "hero", "position": {"x": x, "y": 0.0, "z": 0.0}, "items": []}],
                "glide": {"ms": 100, "ids": ["hero"]}}}]})
    }

    #[test]
    fn the_frame_that_lands_a_glide_is_still_drawn() {
        let _assets = crate::host::tests::hold_assets();
        let mut host = SceneHost::new();
        host.set_clock(0.0);
        host.set_scene(page(0.0)).unwrap();
        host.set_scene(page(4.0)).unwrap();
        host.set_clock(50.0);
        assert!(host.wants_frames(), "control: midway it wants frames");
        host.set_clock(100.0);
        assert!(host.springs.settled(), "it has arrived");
        assert!(
            host.wants_frames(),
            "the arrival itself is a movement nobody has drawn yet"
        );
        host.set_clock(116.0);
        // What another test landed meanwhile is not this scene's movement.
        host.refresh_assets();
        assert!(!host.wants_frames(), "control: at rest it wants none");
    }
}
