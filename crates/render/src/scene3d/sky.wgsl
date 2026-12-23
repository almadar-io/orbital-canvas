// The scene's two-colour background: one triangle over the view, its colours already in the target's space.
struct SkyParams {
  top: vec4<f32>,
  bottom: vec4<f32>,
};

@group(0) @binding(0) var<uniform> sky: SkyParams;

struct SkyOut {
  @builtin(position) clip: vec4<f32>,
  @location(0) down: f32,
};

@vertex
fn vs_sky(@builtin(vertex_index) i: u32) -> SkyOut {
  let corner = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u)) * 2.0 - 1.0;
  var out: SkyOut;
  out.clip = vec4<f32>(corner, 0.0, 1.0);
  out.down = (1.0 - corner.y) * 0.5;
  return out;
}

@fragment
fn fs_sky(in: SkyOut) -> @location(0) vec4<f32> {
  return mix(sky.top, sky.bottom, clamp(in.down, 0.0, 1.0));
}
