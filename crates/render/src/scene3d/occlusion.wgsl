// How open each place of the view is to the light from all around, from the depth of what the camera sees: taps on a
// spiral round the pixel, each counting by how far it rises above the surface (McGuire's scalable ambient obscurance),
// then one blur that stops at edges.

struct Eye {
  view_proj: mat4x4<f32>,
  from_clip: mat4x4<f32>,
  // xyz: the camera, w: how near counts, in world units
  camera: vec4<f32>,
  // x: strength
  how: vec4<f32>,
};

@group(0) @binding(0) var depth_map: texture_depth_2d;
@group(0) @binding(1) var open_map: texture_2d<f32>;
@group(0) @binding(2) var<uniform> eye: Eye;

@vertex
fn vs_whole(@builtin(vertex_index) index: u32) -> @builtin(position) vec4<f32> {
  let p = vec2<f32>(f32((index << 1u) & 2u), f32(index & 2u));
  return vec4<f32>(p * 2.0 - 1.0, 0.0, 1.0);
}

fn depth_at(at: vec2<i32>) -> f32 {
  let size = vec2<i32>(textureDimensions(depth_map));
  return textureLoad(depth_map, clamp(at, vec2<i32>(0), size - 1), 0);
}

fn place_at(at: vec2<i32>) -> vec3<f32> {
  let size = vec2<f32>(textureDimensions(depth_map));
  let uv = (vec2<f32>(at) + 0.5) / size;
  let p = eye.from_clip * vec4<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, depth_at(at), 1.0);
  return p.xyz / p.w;
}

// the step to the neighbour on the side where the surface goes on
fn step_along(at: vec2<i32>, by: vec2<i32>, here: vec3<f32>) -> vec3<f32> {
  let ahead = place_at(at + by) - here;
  let behind = here - place_at(at - by);
  return select(behind, ahead, dot(ahead, ahead) < dot(behind, behind));
}

const TAPS: i32 = 14;

@fragment
fn fs_open(@builtin(position) clip: vec4<f32>) -> @location(0) vec4<f32> {
  let at = vec2<i32>(clip.xy);
  if (depth_at(at) >= 1.0) {
    return vec4<f32>(1.0);
  }
  let here = place_at(at);
  var n = normalize(cross(step_along(at, vec2<i32>(1, 0), here), step_along(at, vec2<i32>(0, -1), here)));
  let to_eye = eye.camera.xyz - here;
  if (dot(n, to_eye) < 0.0) {
    n = -n;
  }
  let radius = eye.camera.w;
  let size = vec2<f32>(textureDimensions(depth_map));
  // the radius in pixels: how far a point moved by it across the view lands from here
  let side = normalize(cross(to_eye, select(vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(1.0, 0.0, 0.0), abs(normalize(to_eye).y) > 0.9)));
  let c0 = eye.view_proj * vec4<f32>(here, 1.0);
  let c1 = eye.view_proj * vec4<f32>(here + side * radius, 1.0);
  let reach = clamp(length((c1.xy / c1.w - c0.xy / c0.w) * 0.5 * size), 1.0, 0.25 * size.y);
  let start = fract(52.9829189 * fract(dot(clip.xy, vec2<f32>(0.06711056, 0.00583715)))) * 2.0 * 3.14159265;
  let near = 0.012 * radius + 0.0012 * length(to_eye);
  var taken = 0.0;
  for (var i = 0; i < TAPS; i++) {
    let share = (f32(i) + 0.5) / f32(TAPS);
    let angle = share * 7.0 * 2.0 * 3.14159265 + start;
    let there = vec2<i32>(clip.xy + vec2<f32>(cos(angle), sin(angle)) * share * reach);
    if (depth_at(there) >= 1.0) {
      continue;
    }
    let v = place_at(there) - here;
    let vv = dot(v, v);
    let f = max(radius * radius - vv, 0.0) / (radius * radius);
    taken += f * max(dot(v, n) - near, 0.0) / (sqrt(vv) + 0.01 * radius);
  }
  return vec4<f32>(vec3<f32>(clamp(1.0 - eye.how.x * 3.5 * taken / f32(TAPS), 0.0, 1.0)), 1.0);
}

@fragment
fn fs_even(@builtin(position) clip: vec4<f32>) -> @location(0) vec4<f32> {
  let at = vec2<i32>(clip.xy);
  let size = vec2<i32>(textureDimensions(open_map));
  if (depth_at(at) >= 1.0) {
    return vec4<f32>(1.0);
  }
  let here = place_at(at);
  let near = 0.25 * eye.camera.w;
  var sum = 0.0;
  var weights = 0.0;
  for (var y = -2; y <= 2; y++) {
    for (var x = -2; x <= 2; x++) {
      let there = clamp(at + vec2<i32>(x, y), vec2<i32>(0), size - 1);
      let apart = distance(place_at(there), here) / near;
      let w = exp(-apart * apart) * exp(-0.18 * f32(x * x + y * y));
      sum += w * textureLoad(open_map, there, 0).r;
      weights += w;
    }
  }
  return vec4<f32>(vec3<f32>(sum / weights), 1.0);
}
