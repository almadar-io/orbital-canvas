//! Moving RGBA8 pixels between the CPU and a texture: one upload and one readback for every pass.

use crate::{RendererError, Result};

/// The mip levels a full chain over a `width` x `height` texture has, down to 1 x 1.
pub(crate) fn full_mip_levels(width: u32, height: u32) -> u32 {
    u32::BITS - width.max(height).max(1).leading_zeros()
}

/// The next mip level down: each texel the alpha-weighted mean of its 2 x 2 source block (an edge block of an odd side
/// repeats its last row or column), so a transparent texel's colour never bleeds into a drawn one.
pub(crate) fn next_mip(rgba: &[u8], width: u32, height: u32) -> (Vec<u8>, u32, u32) {
    let (next_w, next_h) = ((width / 2).max(1), (height / 2).max(1));
    let texel = |x: u32, y: u32| {
        let at = ((y.min(height - 1) * width + x.min(width - 1)) * 4) as usize;
        [rgba[at], rgba[at + 1], rgba[at + 2], rgba[at + 3]]
    };
    let mut out = Vec::with_capacity((next_w * next_h * 4) as usize);
    for y in 0..next_h {
        for x in 0..next_w {
            let block = [texel(2 * x, 2 * y), texel(2 * x + 1, 2 * y), texel(2 * x, 2 * y + 1), texel(2 * x + 1, 2 * y + 1)];
            let alpha: u32 = block.iter().map(|t| u32::from(t[3])).sum();
            for channel in 0..3 {
                let weighted: u32 = block.iter().map(|t| u32::from(t[channel]) * u32::from(t[3])).sum();
                out.push(if alpha == 0 { 0 } else { ((weighted + alpha / 2) / alpha) as u8 });
            }
            out.push(((alpha + 2) / 4) as u8);
        }
    }
    (out, next_w, next_h)
}

/// How the texture an upload makes is declared.
pub(crate) struct TextureSpec<'a> {
    pub(crate) label: &'a str,
    pub(crate) format: wgpu::TextureFormat,
    pub(crate) mip_levels: u32,
    pub(crate) usage: wgpu::TextureUsages,
}

/// A new 2D texture of `width` x `height` holding `rgba` (tightly packed RGBA8, top row first) in its first mip level
/// and, when `mip_levels` is more than 1, the box-filtered chain below it; `usage` is added to `COPY_DST`.
pub(crate) fn upload_rgba(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    rgba: &[u8],
    width: u32,
    height: u32,
    spec: TextureSpec,
) -> wgpu::Texture {
    let TextureSpec { label, format, mip_levels, usage } = spec;
    let size = wgpu::Extent3d {
        width,
        height,
        depth_or_array_layers: 1,
    };
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size,
        mip_level_count: mip_levels,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: usage | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: &texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        rgba,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(4 * width),
            rows_per_image: Some(height),
        },
        size,
    );
    let (mut level_rgba, mut level_w, mut level_h) = (rgba.to_vec(), width, height);
    for level in 1..mip_levels {
        (level_rgba, level_w, level_h) = next_mip(&level_rgba, level_w, level_h);
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &texture,
                mip_level: level,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &level_rgba,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(4 * level_w),
                rows_per_image: Some(level_h),
            },
            wgpu::Extent3d { width: level_w, height: level_h, depth_or_array_layers: 1 },
        );
    }
    texture
}

type MapResult = std::result::Result<(), wgpu::BufferAsyncError>;

/// A buffer mapping's result, awaited: set once by the `map_async` callback.
#[derive(Clone, Default)]
struct MapDone(std::sync::Arc<std::sync::Mutex<MapState>>);

#[derive(Default)]
struct MapState {
    result: Option<MapResult>,
    waker: Option<std::task::Waker>,
}

impl MapDone {
    fn finish(&self, result: MapResult) {
        let mut state = self
            .0
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        state.result = Some(result);
        if let Some(waker) = state.waker.take() {
            waker.wake();
        }
    }
}

impl std::future::Future for MapDone {
    type Output = MapResult;

    fn poll(
        self: std::pin::Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<MapResult> {
        let mut state = self
            .0
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        match state.result.take() {
            Some(result) => std::task::Poll::Ready(result),
            None => {
                state.waker = Some(cx.waker().clone());
                std::task::Poll::Pending
            }
        }
    }
}

fn align_up(value: usize, alignment: usize) -> usize {
    (value + alignment - 1) & !(alignment - 1)
}

/// Record a texture→buffer copy into `encoder`, submit, and read the pixels
/// back as a tightly-packed RGBA8 buffer (top-to-bottom rows). Takes the
/// encoder by value (it finishes + submits it). Shared by the headless
/// readback path, tests of the shared-device renderer, and the
/// `dump-canvas-packet` example (fixture → PNG visual proof).
pub fn copy_texture_to_rgba(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    encoder: wgpu::CommandEncoder,
    texture: &wgpu::Texture,
    width: u32,
    height: u32,
) -> Result<Vec<u8>> {
    pollster::block_on(copy_texture_to_rgba_async(
        device, queue, encoder, texture, width, height,
    ))
}

/// [`copy_texture_to_rgba`] for a host that cannot block: a browser resolves the buffer mapping from its event loop.
pub async fn copy_texture_to_rgba_async(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    mut encoder: wgpu::CommandEncoder,
    texture: &wgpu::Texture,
    width: u32,
    height: u32,
) -> Result<Vec<u8>> {
    let bytes_per_row_unpadded = width * 4;
    let bytes_per_row_padded = align_up(
        bytes_per_row_unpadded as usize,
        wgpu::COPY_BYTES_PER_ROW_ALIGNMENT as usize,
    );
    let buffer_size = bytes_per_row_padded * height as usize;

    let readback_buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("game readback"),
        size: buffer_size as u64,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });

    encoder.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo {
            texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        wgpu::TexelCopyBufferInfo {
            buffer: &readback_buffer,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(bytes_per_row_padded as u32),
                rows_per_image: Some(height),
            },
        },
        wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
    );

    queue.submit(std::iter::once(encoder.finish()));

    let slice = readback_buffer.slice(..);
    let mapped = MapDone::default();
    let signal = mapped.clone();
    slice.map_async(wgpu::MapMode::Read, move |result| signal.finish(result));
    device.poll(wgpu::PollType::wait()).ok();
    mapped
        .await
        .map_err(|e| RendererError::Surface(format!("buffer map failed: {e}")))?;

    let data = slice.get_mapped_range();
    let mut rgba = Vec::with_capacity((width * height * 4) as usize);
    for row in 0..height {
        let start = row as usize * bytes_per_row_padded;
        rgba.extend_from_slice(&data[start..start + bytes_per_row_unpadded as usize]);
    }
    drop(data);
    readback_buffer.unmap();

    Ok(rgba)
}

#[cfg(test)]
mod tests {
    use super::{copy_texture_to_rgba, full_mip_levels, next_mip, upload_rgba, TextureSpec};

    fn variance(rgba: &[u8]) -> f64 {
        let reds: Vec<f64> = rgba.chunks(4).map(|t| f64::from(t[0])).collect();
        let mean = reds.iter().sum::<f64>() / reds.len() as f64;
        reds.iter().map(|r| (r - mean).powi(2)).sum::<f64>() / reds.len() as f64
    }

    #[test]
    fn a_fine_checkerboard_has_no_moire_band_two_levels_down() {
        let side = 16u32;
        let board: Vec<u8> = (0..side * side)
            .flat_map(|i| {
                let on = (i % side + i / side) % 2 == 0;
                let v = if on { 255 } else { 0 };
                [v, v, v, 255]
            })
            .collect();
        assert!(variance(&board) > 10_000.0, "control: the source is as contrasty as a texture gets");
        let (half, w, h) = next_mip(&board, side, side);
        let (quarter, qw, qh) = next_mip(&half, w, h);
        assert_eq!((qw, qh), (4, 4));
        assert!(variance(&quarter) < 1.0, "a 1/4 scale draw reads one flat grey, not a band: {}", variance(&quarter));
    }

    #[test]
    fn a_transparent_texel_does_not_bleed_its_colour_into_the_mip() {
        let rgba = [255, 0, 0, 255, 0, 255, 0, 0, 0, 255, 0, 0, 0, 255, 0, 0];
        let (mip, w, h) = next_mip(&rgba, 2, 2);
        assert_eq!((w, h), (1, 1));
        assert_eq!(mip, vec![255, 0, 0, 64]);
    }

    #[test]
    fn a_full_chain_ends_at_one_texel_and_an_odd_side_still_halves() {
        assert_eq!(full_mip_levels(2400, 1600), 12);
        assert_eq!(full_mip_levels(1, 1), 1);
        let (_, w, h) = next_mip(&[0; 3 * 5 * 4], 3, 5);
        assert_eq!((w, h), (1, 2));
    }

    #[test]
    fn uploaded_pixels_read_back_unchanged() {
        let Ok(shared) = crate::device::shared_device() else {
            return;
        };
        let rgba: Vec<u8> = (0..3 * 2 * 4).map(|i| (i * 9) as u8).collect();
        let texture = upload_rgba(
            &shared.device,
            &shared.queue,
            &rgba,
            3,
            2,
            TextureSpec {
                label: "upload test",
                format: wgpu::TextureFormat::Rgba8Unorm,
                mip_levels: 1,
                usage: wgpu::TextureUsages::COPY_SRC,
            },
        );
        let encoder = shared
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        let back = copy_texture_to_rgba(&shared.device, &shared.queue, encoder, &texture, 3, 2)
            .expect("readback");
        assert_eq!(back, rgba, "an odd width still reads back row by row");
        let other: Vec<u8> = vec![7; 3 * 2 * 4];
        assert_ne!(back, other, "control: different pixels differ");
    }
}
