// What lies between the scene and the eye: haze near the ground that the sun shines through (marched against the
// scene's depth and the sun's shadow), a lens that is sharp at one distance, and the colour of a place.

struct Lens {
  from_clip: mat4x4<f32>,
  light_view_proj: mat4x4<f32>,
  // xyz: the camera, w: seconds on the canvas clock
  camera: vec4<f32>,
  // xyz: towards the sun, w: 1 with a shadow map
  to_light: vec4<f32>,
  // rgb: the sun's light, w: how much of it the haze scatters
  sun: vec4<f32>,
  // rgb: the haze's own light, w: its density at the base, 0 without haze
  air: vec4<f32>,
  // x: base, y: height, z: reach, w: the shadow bias
  shape: vec4<f32>,
  // x: sharp at, y: range, z: widest blur in pixels, 0 without a lens
  focus: vec4<f32>,
  // x: exposure, y: contrast, z: saturation, w: 1 with a grade
  grade: vec4<f32>,
  shade: vec4<f32>,
  light: vec4<f32>,
  // rgb: the lines' colour, w: their width in pixels
  ink: vec4<f32>,
  // x: how much lines follow the colours, y: a patch's radius in pixels, z: steps of light, w: strokes in the dark
  strokes: vec4<f32>,
};

@group(0) @binding(0) var scene_map: texture_2d<f32>;
@group(0) @binding(1) var depth_map: texture_depth_2d;
@group(0) @binding(2) var shadow_map: texture_depth_2d;
@group(0) @binding(3) var shadow_sampler: sampler_comparison;
@group(0) @binding(4) var<uniform> lens: Lens;
@group(0) @binding(5) var air_map: texture_2d<f32>;
@group(0) @binding(6) var smooth_sampler: sampler;

@vertex
fn vs_whole(@builtin(vertex_index) index: u32) -> @builtin(position) vec4<f32> {
  let p = vec2<f32>(f32((index << 1u) & 2u), f32(index & 2u));
  return vec4<f32>(p * 2.0 - 1.0, 0.0, 1.0);
}

fn depth_at(uv: vec2<f32>) -> f32 {
  let size = vec2<i32>(textureDimensions(depth_map));
  return textureLoad(depth_map, clamp(vec2<i32>(uv * vec2<f32>(size)), vec2<i32>(0), size - 1), 0);
}

fn place_of(uv: vec2<f32>, depth: f32) -> vec3<f32> {
  let p = lens.from_clip * vec4<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, depth, 1.0);
  return p.xyz / p.w;
}

fn far_at(uv: vec2<f32>) -> f32 {
  return distance(place_of(uv, depth_at(uv)), lens.camera.xyz);
}

@fragment
fn fs_far(@builtin(position) clip: vec4<f32>) -> @location(0) vec4<f32> {
  let uv = clip.xy / vec2<f32>(textureDimensions(depth_map));
  return vec4<f32>(far_at(uv), 0.0, 0.0, 1.0);
}

fn hash3(p: vec3<f32>) -> f32 {
  let q = fract(p * vec3<f32>(0.1031, 0.1030, 0.0973));
  let r = q + dot(q, q.yzx + 33.33);
  return fract((r.x + r.y) * r.z);
}

fn wisps(p: vec3<f32>) -> f32 {
  let i = floor(p);
  let f = fract(p);
  let u = f * f * (3.0 - 2.0 * f);
  let e = vec2<f32>(0.0, 1.0);
  return mix(
    mix(mix(hash3(i), hash3(i + e.yxx), u.x), mix(hash3(i + e.xyx), hash3(i + e.yyx), u.x), u.y),
    mix(mix(hash3(i + e.xxy), hash3(i + e.yxy), u.x), mix(hash3(i + e.xyy), hash3(i + e.yyy), u.x), u.y), u.z);
}

fn sunlit(p: vec3<f32>) -> f32 {
  if (lens.to_light.w < 0.5) {
    return 1.0;
  }
  let c = lens.light_view_proj * vec4<f32>(p, 1.0);
  let ndc = c.xyz / c.w;
  let uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
  if (any(uv < vec2<f32>(0.0)) || any(uv > vec2<f32>(1.0)) || ndc.z > 1.0) {
    return 1.0;
  }
  return textureSampleCompareLevel(shadow_map, shadow_sampler, uv, ndc.z + lens.shape.w);
}

const STEPS: i32 = 28;

// rgb: the light the haze sends to the eye, a: the share of the scene that comes through
@fragment
fn fs_air(@builtin(position) clip: vec4<f32>) -> @location(0) vec4<f32> {
  let uv = clip.xy / vec2<f32>(textureDimensions(depth_map));
  let there = place_of(uv, depth_at(uv)) - lens.camera.xyz;
  let far = length(there);
  let along = there / far;
  let reach = min(far, lens.shape.z);
  let start = fract(52.9829189 * fract(dot(clip.xy, vec2<f32>(0.06711056, 0.00583715))));
  // light goes on mostly the way it came: brighter towards the sun
  let g = 0.55;
  let facing = dot(along, lens.to_light.xyz);
  let forward = (1.0 - g * g) / pow(1.0 + g * g - 2.0 * g * facing, 1.5);
  var through = 1.0;
  var light = vec3<f32>(0.0);
  var before = 0.0;
  for (var i = 0; i < STEPS; i++) {
    // steps grow with the distance, so near shafts stay fine
    let share = (f32(i) + 1.0) / f32(STEPS);
    let next = reach * share * share;
    let p = lens.camera.xyz + along * mix(before, next, start);
    let low = exp(-max(p.y - lens.shape.x, 0.0) / lens.shape.y);
    let drift = 0.55 + 0.9 * wisps(p * 0.32 + vec3<f32>(lens.camera.w * 0.11, 0.0, lens.camera.w * 0.06));
    let kept = exp(-lens.air.w * low * drift * (next - before));
    light += through * (1.0 - kept) * (lens.air.rgb + lens.sun.rgb * (lens.sun.w * forward * 0.25 * sunlit(p)));
    through *= kept;
    before = next;
  }
  return vec4<f32>(light, through);
}

fn blur_at(far: f32) -> f32 {
  return clamp((abs(far - lens.focus.x) - lens.focus.y) / max(lens.focus.x, 0.001), 0.0, 1.0) * lens.focus.z;
}

fn hazed(uv: vec2<f32>) -> vec4<f32> {
  let scene = textureSampleLevel(scene_map, smooth_sampler, uv, 0.0);
  if (lens.air.w <= 0.0) {
    return scene;
  }
  // the march is grainy on purpose: four soft taps close together even it out
  let texel = 1.0 / vec2<f32>(textureDimensions(air_map));
  let air = 0.25 * (textureSampleLevel(air_map, smooth_sampler, uv + texel * vec2<f32>(-0.75, -0.75), 0.0)
    + textureSampleLevel(air_map, smooth_sampler, uv + texel * vec2<f32>(0.75, -0.75), 0.0)
    + textureSampleLevel(air_map, smooth_sampler, uv + texel * vec2<f32>(-0.75, 0.75), 0.0)
    + textureSampleLevel(air_map, smooth_sampler, uv + texel * vec2<f32>(0.75, 0.75), 0.0));
  return vec4<f32>(scene.rgb * air.a + air.rgb * scene.a, scene.a);
}

fn graded(seen: vec4<f32>) -> vec4<f32> {
  if (lens.grade.w < 0.5) {
    return seen;
  }
  var c = max(seen.rgb * lens.grade.x, vec3<f32>(0.0));
  let bright = dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
  c = mix(vec3<f32>(bright), c, lens.grade.z);
  c = pow(max(c, vec3<f32>(0.0)) / 0.18, vec3<f32>(lens.grade.y)) * 0.18;
  return vec4<f32>(c * mix(lens.shade.rgb, lens.light.rgb, smoothstep(0.0, 0.5, bright)), seen.a);
}

fn seen_at(pixel: vec2<f32>) -> vec4<f32> {
  return hazed(pixel / vec2<f32>(textureDimensions(scene_map)));
}

// light as evenly as the eye counts it, from 0 to about 1
fn shown(c: vec3<f32>) -> f32 {
  let bright = max(dot(c, vec3<f32>(0.2126, 0.7152, 0.0722)), 0.0);
  return sqrt(bright / (1.0 + 0.15 * bright));
}

// the calmest of the four corners around a place, so a patch keeps its edge and loses its grain (Kuwahara)
fn patch_at(pixel: vec2<f32>, own: vec4<f32>) -> vec4<f32> {
  if (lens.strokes.y < 1.0) {
    return own;
  }
  let gap = lens.strokes.y / 3.0;
  var best = own;
  var least = 1e9;
  for (var corner = 0; corner < 4; corner++) {
    let way = vec2<f32>(f32(corner & 1) * 2.0 - 1.0, f32(corner >> 1u) * 2.0 - 1.0);
    var sum = vec4<f32>(0.0);
    var squares = 0.0;
    var levels = 0.0;
    for (var i = 0; i < 4; i++) {
      for (var j = 0; j < 4; j++) {
        let tap = seen_at(pixel + way * vec2<f32>(f32(i), f32(j)) * gap);
        let level = shown(tap.rgb);
        sum += tap;
        levels += level;
        squares += level * level;
      }
    }
    let unrest = squares / 16.0 - levels * levels / 256.0;
    if (unrest < least) {
      least = unrest;
      best = sum / 16.0;
    }
  }
  return best;
}

// Depth is straight along any flat surface on the view, so where it bends a shape ends or folds.
fn line_at(pixel: vec2<f32>) -> f32 {
  let size = vec2<f32>(textureDimensions(scene_map));
  let here = depth_at(pixel / size);
  var bend = 0.0;
  var change = 0.0;
  // the depth picture may be coarser than the scene: both neighbours lie the same whole number of its places away, at
  // least one, or a thin line is lost and flat ground seems to bend
  let coarse = size / vec2<f32>(textureDimensions(depth_map));
  let reach = max(0.5 * lens.ink.w / coarse.y, 1.0);
  for (var i = 0; i < 4; i++) {
    let angle = f32(i) * 0.7853982;
    let off = round(vec2<f32>(cos(angle), sin(angle)) * reach) * coarse;
    // beyond the picture's border nothing is known, so nothing ends there
    if (any(min(pixel - off, pixel + off) < vec2<f32>(0.0)) || any(max(pixel - off, pixel + off) >= size)) {
      continue;
    }
    let sides = depth_at((pixel + off) / size) + depth_at((pixel - off) / size);
    bend = max(bend, abs(sides - 2.0 * here) / max(1.0 - max(here, 0.5 * sides), 1e-5));
    if (lens.strokes.x > 0.0) {
      change = max(change, abs(shown(seen_at(pixel + off).rgb) - shown(seen_at(pixel - off).rgb)));
    }
  }
  return max(smoothstep(0.02, 0.06, bend), lens.strokes.x * smoothstep(0.10, 0.28, change));
}

fn drawn(pixel: vec2<f32>, own: vec4<f32>) -> vec4<f32> {
  if (lens.ink.w + lens.strokes.y + lens.strokes.z + lens.strokes.w <= 0.0) {
    return graded(own);
  }
  var c = graded(patch_at(pixel, own));
  let level = shown(c.rgb);
  if (lens.strokes.z > 0.0) {
    let step = level * lens.strokes.z;
    let flat_level = (floor(step) + smoothstep(0.42, 0.58, fract(step))) / lens.strokes.z;
    c = vec4<f32>(c.rgb * pow(max(flat_level, 0.35 / lens.strokes.z) / max(level, 1e-3), 2.0), c.a);
  }
  if (lens.strokes.w > 0.0) {
    let gap = max(f32(textureDimensions(scene_map).y) * 0.007, 4.0);
    let across = abs(fract((pixel.x + pixel.y) / gap) - 0.5) * 2.0;
    let thick = clamp(0.75 - 2.2 * level, 0.0, 0.7);
    c = vec4<f32>(mix(c.rgb, lens.ink.rgb, lens.strokes.w * c.a * smoothstep(1.0 - thick, 1.0 - thick + 0.25, across) * step(0.001, thick)), c.a);
  }
  if (lens.ink.w > 0.0) {
    let line = line_at(pixel);
    c = vec4<f32>(mix(c.rgb, lens.ink.rgb, line), max(c.a, line));
  }
  return c;
}

@fragment
fn fs_lens(@builtin(position) clip: vec4<f32>) -> @location(0) vec4<f32> {
  return drawn(clip.xy, seen_at(clip.xy));
}

struct Taken {
  // the scene behind its haze
  @location(0) seen: vec4<f32>,
  // how far it lies
  @location(1) far: vec4<f32>,
};

// what the blur reads at each of its taps, worked out once for every place
@fragment
fn fs_take(@builtin(position) clip: vec4<f32>) -> Taken {
  let uv = clip.xy / vec2<f32>(textureDimensions(scene_map));
  return Taken(hazed(uv), vec4<f32>(far_at(uv), 0.0, 0.0, 1.0));
}

// scene_map is what fs_take saw, air_map how far it lies
@fragment
fn fs_blur(@builtin(position) clip: vec4<f32>) -> @location(0) vec4<f32> {
  let size = vec2<f32>(textureDimensions(scene_map));
  let last = vec2<i32>(size) - 1;
  let far = textureLoad(air_map, vec2<i32>(clip.xy), 0).r;
  let own = blur_at(far);
  var sum = textureLoad(scene_map, vec2<i32>(clip.xy), 0);
  var weights = 1.0;
  let start = 6.2831853 * fract(52.9829189 * fract(dot(clip.xy, vec2<f32>(0.06711056, 0.00583715))));
  for (var i = 1; i <= 22; i++) {
    let out_by = sqrt(f32(i) / 22.0) * lens.focus.z;
    let angle = f32(i) * 2.3999632 + start;
    let tap = clip.xy + vec2<f32>(cos(angle), sin(angle)) * out_by;
    let tap_far = textureLoad(air_map, clamp(vec2<i32>(tap), vec2<i32>(0), last), 0).r;
    // what lies behind spreads only as far as the place it spreads to is itself unsharp
    let spread = select(blur_at(tap_far), min(blur_at(tap_far), own), tap_far > far);
    let w = smoothstep(out_by - 1.0, out_by + 0.5, spread);
    if (w > 0.0) {
      sum += w * textureSampleLevel(scene_map, smooth_sampler, tap / size, 0.0);
      weights += w;
    }
  }
  return graded(sum / weights);
}
