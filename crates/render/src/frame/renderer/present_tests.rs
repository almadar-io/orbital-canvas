use super::svg_sprite_tests::{px, renderer};
use super::*;

/// The dark ground of G-ORBITAL-GAME-RENDERER-036: `#0D0E12`, which a second sRGB encoding paints as about `#43454C`.
const GROUND: [u8; 3] = [0x0D, 0x0E, 0x12];

fn ground() -> GameRenderPacket {
    GameRenderPacket {
        pattern: "canvas-2d".into(),
        width: 16.0,
        height: 16.0,
        draw_commands: vec![DrawCommand::Quad {
            rect: Rect {
                x: 0.0,
                y: 0.0,
                w: 16.0,
                h: 16.0,
            },
            color: [
                f32::from(GROUND[0]) / 255.0,
                f32::from(GROUND[1]) / 255.0,
                f32::from(GROUND[2]) / 255.0,
                1.0,
            ],
        }].into(),
        ..Default::default()
    }
}

/// The bytes a target of `format` holds at its centre after one ground frame: for an sRGB target, the stored
/// encoding a display decodes.
fn stored(format: wgpu::TextureFormat) -> Option<[u8; 4]> {
    let base = renderer()?;
    let mut r = SharedDeviceRenderer::new(base.device.clone(), base.queue.clone(), format);
    let target = r.device().create_texture(&wgpu::TextureDescriptor {
        label: Some("present test target"),
        size: wgpu::Extent3d {
            width: 16,
            height: 16,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    r.render_packet_to_texture(&ground(), &target);
    let encoder = r
        .device()
        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("present readback"),
        });
    let rgba = copy_texture_to_rgba(r.device(), r.queue(), encoder, &target, 16, 16).ok()?;
    Some(px(&rgba, 16, 8, 8))
}

fn assert_authored(stored: [u8; 4]) {
    for channel in 0..3 {
        assert!(
            (i32::from(stored[channel]) - i32::from(GROUND[channel])).abs() <= 1,
            "the target holds {stored:?}, not the authored {GROUND:?}"
        );
    }
}

#[test]
fn present_encodes_an_srgb_target_once_so_it_holds_the_authored_colour() {
    let Some(stored) = stored(wgpu::TextureFormat::Rgba8UnormSrgb) else {
        return;
    };
    assert_authored(stored);
}

#[test]
fn present_encodes_control_a_unorm_target_holds_the_authored_colour() {
    let Some(stored) = stored(wgpu::TextureFormat::Rgba8Unorm) else {
        return;
    };
    assert_authored(stored);
}
