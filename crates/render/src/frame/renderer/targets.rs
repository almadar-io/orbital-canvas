//! Render targets painted where they stand in the command list.

use super::*;

/// A `Target` command's fields, as [`SharedDeviceRenderer::paint_target`] paints them.
pub(super) struct TargetPaint<'a> {
    pub(super) id: &'a str,
    pub(super) points: (u32, u32),
    pub(super) live: bool,
    pub(super) commands: &'a [DrawCommand],
    pub(super) content: Option<u64>,
}

impl SharedDeviceRenderer {
    /// Paint a `Target` command's children into its texture unless they are what it already holds. `points` is the
    /// target's logical size; the texture holds it at the `density` of the pass that paints it, so a target shown at
    /// its logical size is as sharp as the frame around it.
    pub(super) fn paint_target(
        &mut self,
        target: TargetPaint<'_>,
        density: f32,
        packet: &GameRenderPacket,
    ) {
        let TargetPaint {
            id,
            points,
            live,
            commands,
            content,
        } = target;
        let limit = self.device.limits().max_texture_dimension_2d;
        let density = crate::render_target::density_within(points, density, limit);
        let size = (
            ((points.0 as f32) * density).round().max(1.0) as u32,
            ((points.1 as f32) * density).round().max(1.0) as u32,
        );
        if size.0 > limit || size.1 > limit {
            tracing::warn!(target: "almadar::game_renderer", id, ?size, "render target exceeds the device texture limit; skipped");
            return;
        }
        let versions = |read: &str| self.targets.version(read);
        let Some(hash) = crate::render_target::content_hash(
            size.0,
            size.1,
            live,
            commands,
            content,
            packet.time_ms,
            &versions,
        ) else {
            tracing::warn!(target: "almadar::game_renderer", id, "render target commands not serializable; skipped");
            return;
        };
        if self.targets.keep(id, size, hash) {
            return;
        }
        let slot = self
            .targets
            .writer(&self.device, self.format, id, size, points);
        let child = GameRenderPacket {
            pattern: packet.pattern.clone(),
            width: points.0 as f32,
            height: points.1 as f32,
            time_ms: packet.time_ms,
            ..GameRenderPacket::default()
        };
        let outer = self.painting.replace(id.to_owned());
        self.render_commands_to_texture(&child, commands, &slot.texture);
        self.painting = outer;
        self.targets.painted(id, hash);
        self.targets_painted.0 += 1;
        self.targets_painted.1 += u64::from(size.0) * u64::from(size.1);
    }
}
