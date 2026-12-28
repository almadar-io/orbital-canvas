// A picture blended with the ones before it. Each is drawn a part of a pixel off the last, so together they hold more
// than one; what lay elsewhere in the last is looked up there, and what is no longer seen is not kept.

struct Steady {
  // from where the picture shows a place to the place
  from_clip: mat4x4<f32>,
  // the view now and the one before, neither of them off by a part of a pixel
  now: mat4x4<f32>,
  before: mat4x4<f32>,
  // x: the share of the pictures before, 0 for the first
  share: vec4<f32>,
};

@group(0) @binding(0) var scene_map: texture_2d<f32>;
@group(0) @binding(1) var depth_map: texture_depth_2d;
@group(0) @binding(2) var before_map: texture_2d<f32>;
@group(0) @binding(3) var smooth_sampler: sampler;
@group(0) @binding(4) var<uniform> steady: Steady;

@vertex
fn vs_whole(@builtin(vertex_index) index: u32) -> @builtin(position) vec4<f32> {
  let p = vec2<f32>(f32((index << 1u) & 2u), f32(index & 2u));
  return vec4<f32>(p * 2.0 - 1.0, 0.0, 1.0);
}

fn uv_of(clip: vec4<f32>) -> vec2<f32> {
  return vec2<f32>(clip.x / clip.w * 0.5 + 0.5, 0.5 - clip.y / clip.w * 0.5);
}

// a spark weighs less, or one of them flickers through every picture that holds it
fn weigh(c: vec4<f32>) -> vec4<f32> {
  return c / (1.0 + max(c.r, max(c.g, c.b)));
}

fn unweigh(c: vec4<f32>) -> vec4<f32> {
  return c / max(1.0 - max(c.r, max(c.g, c.b)), 1e-4);
}

// Catmull-Rom over nine reads: a plain read between texels softens the picture a little more each time
fn sharp_before(uv: vec2<f32>, size: vec2<f32>) -> vec4<f32> {
  let at = uv * size;
  let middle = floor(at - 0.5) + 0.5;
  let f = at - middle;
  let w0 = f * (-0.5 + f * (1.0 - 0.5 * f));
  let w1 = 1.0 + f * f * (-2.5 + 1.5 * f);
  let w2 = f * (0.5 + f * (2.0 - 1.5 * f));
  let w3 = f * f * (-0.5 + 0.5 * f);
  let w12 = w1 + w2;
  var x = array<f32, 3>(middle.x - 1.0, middle.x + w2.x / w12.x, middle.x + 2.0);
  var y = array<f32, 3>(middle.y - 1.0, middle.y + w2.y / w12.y, middle.y + 2.0);
  var wx = array<f32, 3>(w0.x, w12.x, w3.x);
  var wy = array<f32, 3>(w0.y, w12.y, w3.y);
  var sum = vec4<f32>(0.0);
  for (var j = 0; j < 3; j++) {
    for (var i = 0; i < 3; i++) {
      sum += wx[i] * wy[j] * textureSampleLevel(before_map, smooth_sampler, vec2<f32>(x[i], y[j]) / size, 0.0);
    }
  }
  return max(sum, vec4<f32>(0.0));
}

@fragment
fn fs_steady(@builtin(position) clip: vec4<f32>) -> @location(0) vec4<f32> {
  let size = vec2<f32>(textureDimensions(scene_map));
  let last = vec2<i32>(size) - 1;
  let here = vec2<i32>(clip.xy);
  let now = textureLoad(scene_map, here, 0);
  if (steady.share.x <= 0.0) {
    return now;
  }
  var sum = vec4<f32>(0.0);
  var squares = vec4<f32>(0.0);
  var nearest = 1.0;
  var nearest_at = here;
  for (var j = -1; j <= 1; j++) {
    for (var i = -1; i <= 1; i++) {
      let at = clamp(here + vec2<i32>(i, j), vec2<i32>(0), last);
      let c = weigh(textureLoad(scene_map, at, 0));
      sum += c;
      squares += c * c;
      let depth = textureLoad(depth_map, at, 0);
      if (depth < nearest) {
        nearest = depth;
        nearest_at = at;
      }
    }
  }
  let uv = clip.xy / size;
  // an edge moves with what is in front
  let edge = (vec2<f32>(nearest_at) + 0.5) / size;
  let place = steady.from_clip * vec4<f32>(edge.x * 2.0 - 1.0, 1.0 - edge.y * 2.0, nearest, 1.0);
  let was = uv + uv_of(steady.before * place) - uv_of(steady.now * place);
  if (any(was < vec2<f32>(0.0)) || any(was > vec2<f32>(1.0))) {
    return now;
  }
  // only what the colours round this place allow is kept: anything else has moved away
  let mean = sum / 9.0;
  let spread = 1.25 * sqrt(max(squares / 9.0 - mean * mean, vec4<f32>(0.0)));
  let before = clamp(weigh(sharp_before(was, size)), mean - spread, mean + spread);
  return unweigh(mix(weigh(now), before, steady.share.x));
}
