// The lit 3D pass and its shadow pass (appended to prelude.wgsl).

struct Object {
  model: mat4x4<f32>,
  normal_model: mat4x4<f32>,
  color: vec4<f32>,
  emissive: vec4<f32>,
  // x: metalness, y: roughness, z: kind (0 basic, 1 standard, 2 physical, 3 toon, 4 flat), w: flags
  params: vec4<f32>,
  // x: transmission, y: ior, z: the normal map's scale, w: a shader material's `since` (seconds from its anchor)
  physical: vec4<f32>,
  // with FLAG_QUAD, the unit quad's local rect (min x, min y, width, height) and the map rect its UVs span
  quad: vec4<f32>,
  uv_rect: vec4<f32>,
  // a shader material's two parameter vectors; else x: mirrors, y: skin, z: hair, w: the cover under which a texel is cut out
  custom_a: vec4<f32>,
  custom_b: vec4<f32>,
  // x: world units a repeat of the pictures spans (0: they follow the UVs), y: how much the surface map's red dims
  // the light from all around, z: how much lies under the second layer, w: a repeat of the second layer
  lay: vec4<f32>,
  // rgb: the second layer's colour, w: how wide its patches are
  over: vec4<f32>,
};

const FLAG_FLAT: u32 = 1u;
const FLAG_RECEIVE_SHADOW: u32 = 2u;
const FLAG_MAP: u32 = 4u;
const FLAG_CUTOUT: u32 = 8u;
const FLAG_BILLBOARD: u32 = 16u;
const FLAG_QUAD: u32 = 32u;
const FLAG_ADDITIVE: u32 = 64u;
const FLAG_NORMAL_MAP: u32 = 128u;
const FLAG_SURFACE_MAP: u32 = 256u;
const FLAG_VARY: u32 = 512u;
const FLAG_OVER_MAP: u32 = 1024u;
const FLAG_OVER_NORMAL: u32 = 2048u;
const FLAG_OVER_SURFACE: u32 = 4096u;
const FLAG_OVER_LIES: u32 = 8192u;
const FLAG_NO_FOG: u32 = 16384u;
const FLAG_MIRRORS: u32 = 32768u;
const FLAG_WHOLE: u32 = 65536u;
const ALPHA_TEST: f32 = 0.1;

@group(0) @binding(1) var shadow_map: texture_depth_2d;
@group(0) @binding(2) var shadow_sampler: sampler_comparison;
// how open each place of the view is to the light from all around; one white texel without it
@group(0) @binding(7) var open_map: texture_2d<f32>;
// how far from the camera the opaque scene lies, for what mirrors it; one texel without it
@group(0) @binding(8) var far_map: texture_2d<f32>;
// what each lamp with shadows sees: three of its six directions side by side, the other three below
@group(0) @binding(9) var lamp_map: texture_depth_2d;
// the light arriving at each measuring point, a row each, on a surface facing +x -x +y -y +z -z
@group(0) @binding(10) var bounce_map: texture_2d<f32>;
@group(1) @binding(0) var<uniform> object: Object;
@group(2) @binding(0) var color_map: texture_2d<f32>;
@group(2) @binding(1) var color_sampler: sampler;
@group(2) @binding(2) var normal_map: texture_2d<f32>;
@group(2) @binding(3) var surface_map: texture_2d<f32>;
@group(2) @binding(4) var over_color_map: texture_2d<f32>;
@group(2) @binding(5) var over_normal_map: texture_2d<f32>;
@group(2) @binding(6) var over_surface_map: texture_2d<f32>;
// a skinned mesh's bones: the first three rows of each, the fourth being (0, 0, 0, 1)
@group(3) @binding(0) var<uniform> bones: array<vec4<f32>, 768>;

struct VertexIn {
  @location(0) position: vec3<f32>,
  @location(1) normal: vec3<f32>,
  @location(2) uv: vec2<f32>,
};

struct SkinnedIn {
  @location(0) position: vec3<f32>,
  @location(1) normal: vec3<f32>,
  @location(2) uv: vec2<f32>,
  @location(3) joints: vec4<u32>,
  @location(4) weights: vec4<f32>,
};

struct VertexOut {
  @builtin(position) clip: vec4<f32>,
  @location(0) world: vec3<f32>,
  @location(1) normal: vec3<f32>,
  @location(2) uv: vec2<f32>,
  @location(3) shadow_coord: vec4<f32>,
  @location(4) local: vec3<f32>,
  @location(5) tint: vec4<f32>,
};

// one copy of a mesh: three rows of its place in the mesh's own space, and its colour
struct CopyIn {
  @location(0) position: vec3<f32>,
  @location(1) normal: vec3<f32>,
  @location(2) uv: vec2<f32>,
  @location(5) row_x: vec4<f32>,
  @location(6) row_y: vec4<f32>,
  @location(7) row_z: vec4<f32>,
  @location(8) tint: vec4<f32>,
};

// a vertex whose place and normal a program wrote
struct PointIn {
  @location(0) position: vec3<f32>,
  @location(1) normal: vec3<f32>,
  @location(2) uv: vec2<f32>,
  @location(5) moved: vec4<f32>,
  @location(6) facing: vec4<f32>,
};

// drei's Billboard: the camera's rotation with the object's own origin and scale
fn world_position(position: vec3<f32>) -> vec4<f32> {
  if ((u32(object.params.w) & FLAG_BILLBOARD) == 0u) {
    return object.model * vec4<f32>(position, 1.0);
  }
  let origin = object.model[3].xyz;
  let sx = length(object.model[0].xyz);
  let sy = length(object.model[1].xyz);
  return vec4<f32>(origin + frame.camera_right.xyz * (position.x * sx) + frame.camera_up.xyz * (position.y * sy), 1.0);
}

fn world_normal(normal: vec3<f32>) -> vec3<f32> {
  if ((u32(object.params.w) & FLAG_BILLBOARD) == 0u) {
    return normalize((object.normal_model * vec4<f32>(normal, 0.0)).xyz);
  }
  return normalize(cross(frame.camera_right.xyz, frame.camera_up.xyz));
}

fn local_position(position: vec3<f32>) -> vec3<f32> {
  if ((u32(object.params.w) & FLAG_QUAD) == 0u) {
    return position;
  }
  return vec3<f32>(object.quad.xy + position.xy * object.quad.zw, 0.0);
}

// linear-blend skinning, three's skinning chunks: the weighted sum of the four bones
fn posed(v: vec4<f32>, joints: vec4<u32>, weights: vec4<f32>) -> vec3<f32> {
  var out = vec3<f32>(0.0);
  for (var k = 0u; k < 4u; k = k + 1u) {
    let row = joints[k] * 3u;
    out = out + weights[k] * vec3<f32>(dot(bones[row], v), dot(bones[row + 1u], v), dot(bones[row + 2u], v));
  }
  return out;
}

@vertex
fn vs_main(in: VertexIn) -> VertexOut {
  return placed(in);
}

@vertex
fn vs_skinned(in: SkinnedIn) -> VertexOut {
  var bent: VertexIn;
  bent.position = posed(vec4<f32>(in.position, 1.0), in.joints, in.weights);
  bent.normal = posed(vec4<f32>(in.normal, 0.0), in.joints, in.weights);
  bent.uv = in.uv;
  return placed(bent);
}

fn copied(in: CopyIn, v: vec4<f32>) -> vec3<f32> {
  return vec3<f32>(dot(in.row_x, v), dot(in.row_y, v), dot(in.row_z, v));
}

@vertex
fn vs_copies(in: CopyIn) -> VertexOut {
  var one: VertexIn;
  if ((u32(object.params.w) & FLAG_WHOLE) != 0u) {
    one.position = in.position;
    one.normal = in.normal;
    one.uv = in.uv;
    var whole = placed(one);
    whole.world = copied(in, vec4<f32>(whole.world, 1.0));
    whole.normal = normalize(copied(in, vec4<f32>(whole.normal, 0.0)));
    whole.clip = frame.view_proj * vec4<f32>(whole.world, 1.0);
    whole.shadow_coord = frame.light_view_proj * vec4<f32>(whole.world + whole.normal * frame.shadow.y, 1.0);
    whole.tint = in.tint;
    return whole;
  }
  one.position = copied(in, vec4<f32>(in.position, 1.0));
  one.normal = copied(in, vec4<f32>(in.normal, 0.0));
  one.uv = in.uv;
  var out = placed(one);
  out.tint = in.tint;
  return out;
}

@vertex
fn vs_points(in: PointIn) -> VertexOut {
  var one: VertexIn;
  one.position = in.moved.xyz;
  one.normal = in.facing.xyz;
  one.uv = in.uv;
  var out = placed(one);
  // a colour travels as one whole number, 1 + red + 256 green + 65536 blue; 0 leaves the material as it is
  if (in.facing.w >= 1.0) {
    let c = u32(in.facing.w) - 1u;
    out.tint = vec4<f32>(vec3<f32>(vec3<u32>(c & 255u, (c >> 8u) & 255u, (c >> 16u) & 255u)) / 255.0, 1.0);
  }
  return out;
}

fn placed(in: VertexIn) -> VertexOut {
  let local = local_position(in.position);
  let world = world_position(local);
  let normal = world_normal(in.normal);
  var out: VertexOut;
  out.local = local;
  out.tint = vec4<f32>(1.0);
  out.clip = frame.view_proj * world;
  out.world = world.xyz;
  out.normal = normal;
  out.uv = select(in.uv, object.uv_rect.xy + in.uv * object.uv_rect.zw, (u32(object.params.w) & FLAG_QUAD) != 0u);
  out.shadow_coord = frame.light_view_proj * vec4<f32>(world.xyz + normal * frame.shadow.y, 1.0);
  return out;
}

@vertex
fn vs_shadow(in: VertexIn) -> @builtin(position) vec4<f32> {
  return frame.light_view_proj * world_position(in.position);
}

@vertex
fn vs_shadow_skinned(in: SkinnedIn) -> @builtin(position) vec4<f32> {
  return frame.light_view_proj * world_position(posed(vec4<f32>(in.position, 1.0), in.joints, in.weights));
}

@vertex
fn vs_shadow_copies(in: CopyIn) -> @builtin(position) vec4<f32> {
  if ((u32(object.params.w) & FLAG_WHOLE) != 0u) {
    return frame.light_view_proj * vec4<f32>(copied(in, world_position(in.position)), 1.0);
  }
  return frame.light_view_proj * world_position(copied(in, vec4<f32>(in.position, 1.0)));
}

@vertex
fn vs_shadow_points(in: PointIn) -> @builtin(position) vec4<f32> {
  return frame.light_view_proj * world_position(in.moved.xyz);
}

struct CutShadow {
  @builtin(position) clip: vec4<f32>,
  @location(0) uv: vec2<f32>,
};

@vertex
fn vs_shadow_cut(in: VertexIn) -> CutShadow {
  return CutShadow(frame.light_view_proj * world_position(in.position), in.uv);
}

@vertex
fn vs_shadow_cut_skinned(in: SkinnedIn) -> CutShadow {
  return CutShadow(frame.light_view_proj * world_position(posed(vec4<f32>(in.position, 1.0), in.joints, in.weights)), in.uv);
}

@vertex
fn vs_shadow_cut_copies(in: CopyIn) -> CutShadow {
  if ((u32(object.params.w) & FLAG_WHOLE) != 0u) {
    return CutShadow(frame.light_view_proj * vec4<f32>(copied(in, world_position(in.position)), 1.0), in.uv);
  }
  return CutShadow(frame.light_view_proj * world_position(copied(in, vec4<f32>(in.position, 1.0))), in.uv);
}

@vertex
fn vs_shadow_cut_points(in: PointIn) -> CutShadow {
  return CutShadow(frame.light_view_proj * world_position(in.moved.xyz), in.uv);
}

// Golus 2017, "Anti-aliased Alpha Test": how much of a pixel is left by the cutout. The cover is sharpened to an edge one
// pixel wide, and raised in the smaller copies of the picture, whose averaging would thin fine strands away.
fn kept_share(cover: f32, uv: vec2<f32>) -> f32 {
  let size = vec2<f32>(textureDimensions(color_map, 0));
  let across = dpdx(uv) * size;
  let down = dpdy(uv) * size;
  let smaller = max(0.0, 0.5 * log2(max(max(dot(across, across), dot(down, down)), 1e-8)));
  let raised = cover * (1.0 + 0.25 * smaller);
  return clamp((raised - object.custom_a.w) / max(fwidth(raised), 1e-4) + 0.5, 0.0, 1.0);
}

@fragment
fn fs_shadow_cut(in: CutShadow) {
  if (kept_share(textureSample(color_map, color_sampler, in.uv).a, in.uv) < 0.5) {
    discard;
  }
}

// the share of nine taps round `at` that nothing nearer than `depth` covers, each kept between `low` and `high`
fn nine_taps(map: texture_depth_2d, at: vec2<f32>, texel: vec2<f32>, low: vec2<f32>, high: vec2<f32>, depth: f32) -> f32 {
  var lit = 0.0;
  for (var y = -1; y <= 1; y = y + 1) {
    for (var x = -1; x <= 1; x = x + 1) {
      let tap = clamp(at + vec2<f32>(f32(x), f32(y)) * texel, low, high);
      lit = lit + textureSampleCompareLevel(map, shadow_sampler, tap, depth);
    }
  }
  return lit / 9.0;
}

// how much red, green and blue come out after going `inside` far through skin that lets red travel `reach`
fn passed(inside: f32, reach: f32) -> vec3<f32> {
  let k = vec3<f32>(max(inside, 0.0) / reach) / vec3<f32>(1.0, 0.36, 0.2);
  return exp(-k * k);
}

// how far along the view a depth of a picture from `near` to `far` lies; `near` 0: the depths lie evenly
fn along(z: f32, near: f32, far: f32) -> f32 {
  return select(z * far, near * far / max(far - z * (far - near), 1e-6), near > 0.0);
}

// what of a light gets through the matter before a place `away` from it, over the same nine taps
fn nine_passed(map: texture_depth_2d, at: vec2<f32>, texel: vec2<f32>, low: vec2<f32>, high: vec2<f32>, away: f32, near: f32, far: f32, reach: f32) -> vec3<f32> {
  var sum = vec3<f32>(0.0);
  for (var y = -1; y <= 1; y = y + 1) {
    for (var x = -1; x <= 1; x = x + 1) {
      let tap = clamp(at + vec2<f32>(f32(x), f32(y)) * texel, low, high);
      let z = textureLoad(map, min(vec2<i32>(tap / texel), vec2<i32>(textureDimensions(map)) - 1), 0);
      sum = sum + passed(away - along(z, near, far), reach);
    }
  }
  return sum / 9.0;
}

fn shadow_passed(world: vec3<f32>, reach: f32) -> vec3<f32> {
  let coord = frame.light_view_proj * vec4<f32>(world, 1.0);
  let ndc = coord.xyz / coord.w;
  let uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
  if (frame.shadow.w < 0.5 || any(uv < vec2<f32>(0.0)) || any(uv > vec2<f32>(1.0)) || ndc.z > 1.0) {
    return vec3<f32>(0.0);
  }
  return nine_passed(shadow_map, uv, vec2<f32>(frame.shadow.z), vec2<f32>(0.0), vec2<f32>(1.0), ndc.z * frame.clock.y, 0.0, frame.clock.y, reach);
}

fn shadow_factor(coord: vec4<f32>) -> f32 {
  if (frame.shadow.w < 0.5) {
    return 1.0;
  }
  let ndc = coord.xyz / coord.w;
  let uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
  let depth = ndc.z + frame.shadow.x;
  if (uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0 || depth > 1.0) {
    return 1.0;
  }
  return nine_taps(shadow_map, uv, vec2<f32>(frame.shadow.z), vec2<f32>(0.0), vec2<f32>(1.0), depth);
}

// where a place lies in what a lamp sees: its spot in the lamp map and how far it is along that view
struct Spot {
  known: bool,
  at: vec2<f32>,
  low: vec2<f32>,
  high: vec2<f32>,
  texel: vec2<f32>,
  away: f32,
};

fn lamp_spot(i: u32, world: vec3<f32>) -> Spot {
  var spot: Spot;
  let lamp = frame.point_shadow[i];
  if (lamp.x < 0.0) {
    return spot;
  }
  let d = world - frame.point_pos[i].xyz;
  let a = abs(d);
  // the axis it lies along most: the same six views as lamp_views in the renderer
  var face = 0.0;
  var forward = vec3<f32>(1.0, 0.0, 0.0);
  var up = vec3<f32>(0.0, 1.0, 0.0);
  if (a.y >= a.x && a.y >= a.z) {
    face = 1.0;
    forward = vec3<f32>(0.0, 1.0, 0.0);
    up = vec3<f32>(0.0, 0.0, 1.0);
  } else if (a.z > a.x) {
    face = 2.0;
    forward = vec3<f32>(0.0, 0.0, 1.0);
  }
  var row = lamp.x * 2.0;
  if (dot(d, forward) < 0.0) {
    forward = -forward;
    row = row + 1.0;
  }
  let away = dot(d, forward);
  if (away <= lamp.z || away >= lamp.w) {
    return spot;
  }
  let right = cross(forward, up);
  let seen = vec2<f32>(0.5 + 0.5 * dot(d, right) / away, 0.5 - 0.5 * dot(d, up) / away);
  let size = vec2<f32>(textureDimensions(lamp_map));
  let side = size.x / 3.0;
  // kept half a texel inside its own picture, whose neighbours show other directions
  let corner = vec2<f32>(face, row) * side;
  spot.known = true;
  spot.at = (corner + seen * side) / size;
  spot.low = (corner + 0.5) / size;
  spot.high = (corner + side - 0.5) / size;
  spot.texel = 1.0 / size;
  spot.away = away;
  return spot;
}

// how much of point light `i` reaches `world`: the share of nine taps that its nearest thing does not cover
fn lamp_visible(i: u32, world: vec3<f32>, n: vec3<f32>) -> f32 {
  let lamp = frame.point_shadow[i];
  let spot = lamp_spot(i, world + n * lamp.y);
  if (!spot.known) {
    return 1.0;
  }
  let here = spot.away - lamp.y;
  let depth = lamp.w / (lamp.w - lamp.z) * (1.0 - lamp.z / here);
  let size = frame.point_size[i / 4u][i % 4u];
  if (size <= 0.0) {
    return nine_taps(lamp_map, spot.at, spot.texel, spot.low, spot.high, depth);
  }
  return wide_taps(spot, lamp, size, here, depth);
}

// the `k`th of `count` taps spread evenly over a disc, turned by `turn`
fn disc(k: i32, count: f32, turn: f32) -> vec2<f32> {
  let angle = f32(k) * 2.3999632 + turn;
  return sqrt((f32(k) + 0.5) / count) * vec2<f32>(cos(angle), sin(angle));
}

// a light of some width: how far before the place stands what covers it, and a blur as wide as that makes it
fn wide_taps(spot: Spot, lamp: vec4<f32>, size: f32, here: f32, depth: f32) -> f32 {
  let side = spot.high - spot.low;
  // another turn at every texel, or the taps show as rings
  let turn = 2.0 * PI * fract(52.9829189 * fract(dot(floor(spot.at / spot.texel), vec2<f32>(0.06711056, 0.00583715))));
  // no blur is wider than this share of a view
  let most = 0.08;
  var sum = 0.0;
  var count = 0.0;
  for (var k = 0; k < 16; k = k + 1) {
    let tap = clamp(spot.at + disc(k, 16.0, turn) * most * side, spot.low, spot.high);
    let first = along(textureLoad(lamp_map, vec2<i32>(tap / spot.texel), 0), lamp.z, lamp.w);
    if (first < here) {
      sum = sum + first;
      count = count + 1.0;
    }
  }
  if (count < 0.5) {
    return 1.0;
  }
  let cover = sum / count;
  // half the blur at the place, seen from the light, where a view is twice as wide as it is far
  let wide = max(min(0.5 * size * (here - cover) / cover / (2.0 * here), most) * side, spot.texel);
  var lit = 0.0;
  for (var k = 0; k < 24; k = k + 1) {
    let tap = clamp(spot.at + disc(k, 24.0, turn) * wide, spot.low, spot.high);
    lit = lit + textureSampleCompareLevel(lamp_map, shadow_sampler, tap, depth);
  }
  return lit / 24.0;
}

fn lamp_passed(i: u32, world: vec3<f32>, reach: f32) -> vec3<f32> {
  let lamp = frame.point_shadow[i];
  let spot = lamp_spot(i, world);
  if (!spot.known) {
    return vec3<f32>(0.0);
  }
  return nine_passed(lamp_map, spot.at, spot.texel, spot.low, spot.high, spot.away, lamp.z, lamp.w, reach);
}

fn f_schlick(f0: vec3<f32>, dot_vh: f32) -> vec3<f32> {
  let fresnel = exp2((-5.55473 * dot_vh - 6.98316) * dot_vh);
  return f0 * (1.0 - fresnel) + vec3<f32>(fresnel);
}

fn v_ggx_smith_correlated(alpha: f32, dot_nl: f32, dot_nv: f32) -> f32 {
  let a2 = alpha * alpha;
  let gv = dot_nl * sqrt(a2 + (1.0 - a2) * dot_nv * dot_nv);
  let gl = dot_nv * sqrt(a2 + (1.0 - a2) * dot_nl * dot_nl);
  return 0.5 / max(gv + gl, 1e-6);
}

fn d_ggx(alpha: f32, dot_nh: f32) -> f32 {
  let a2 = alpha * alpha;
  let denom = dot_nh * dot_nh * (a2 - 1.0) + 1.0;
  return (1.0 / PI) * a2 / (denom * denom);
}

struct Surface {
  diffuse: vec3<f32>,
  specular: vec3<f32>,
  roughness: f32,
  toon: bool,
  // how far round the edge of the light skin still glows, per colour; 0 for any other surface
  wrap: vec3<f32>,
  // how rough the strands of hair are and which way they run; 0 for any other surface
  hair: f32,
  strand: vec3<f32>,
};

struct Reflected {
  diffuse: vec3<f32>,
  specular: vec3<f32>,
};

fn direct(s: Surface, n: vec3<f32>, v: vec3<f32>, l: vec3<f32>, radiance: vec3<f32>) -> Reflected {
  var out: Reflected;
  let dot_nl = clamp(dot(n, l), 0.0, 1.0);
  if (s.toon) {
    let coord = dot(n, l) * 0.5 + 0.5;
    let ramp = select(1.0, 0.7, coord < 0.7);
    out.diffuse = radiance * ramp * s.diffuse / PI;
    out.specular = vec3<f32>(0.0);
    return out;
  }
  if (s.hair > 0.0) {
    return direct_hair(s, v, l, radiance);
  }
  let irradiance = radiance * dot_nl;
  let h = normalize(l + v);
  let dot_nv = clamp(dot(n, v), 1e-4, 1.0);
  let dot_nh = clamp(dot(n, h), 0.0, 1.0);
  let dot_vh = clamp(dot(v, h), 0.0, 1.0);
  let alpha = s.roughness * s.roughness;
  out.diffuse = radiance * clamp((dot(n, l) + s.wrap) / ((1.0 + s.wrap) * (1.0 + s.wrap)), vec3<f32>(0.0), vec3<f32>(1.0)) * s.diffuse / PI;
  out.specular = irradiance * f_schlick(s.specular, dot_vh) * v_ggx_smith_correlated(alpha, dot_nl, dot_nv) * d_ggx(alpha, dot_nh);
  return out;
}

// what the surfaces round a place throw at it: read from the eight points about it
fn bounced(world: vec3<f32>, n: vec3<f32>) -> vec3<f32> {
  if (frame.bounce_low.w < 0.5) {
    return vec3<f32>(0.0);
  }
  let points = vec3<i32>(frame.bounce_points.xyz);
  let size = frame.bounce_high.xyz - frame.bounce_low.xyz;
  let at = clamp((world - frame.bounce_low.xyz) / size, vec3<f32>(0.0), vec3<f32>(1.0)) * vec3<f32>(points - 1);
  let first = min(vec3<i32>(at), points - 2);
  let within = at - vec3<f32>(first);
  let side = select(vec3<i32>(0), vec3<i32>(1), n < vec3<f32>(0.0));
  let share = n * n;
  var sum = vec3<f32>(0.0);
  var weights = 0.0;
  for (var i = 0; i < 8; i = i + 1) {
    let corner = vec3<i32>(i & 1, (i >> 1u) & 1, (i >> 2u) & 1);
    let cell = first + corner;
    let near = mix(1.0 - within, within, vec3<f32>(corner));
    let place = frame.bounce_low.xyz + size * vec3<f32>(cell) / vec3<f32>(points - 1);
    // a point behind the surface sees what the surface does not
    let ahead = 0.5 + 0.5 * dot(normalize(place - world + n * 1e-3), n);
    let w = near.x * near.y * near.z * (ahead * ahead + 0.02) + 1e-5;
    let row = cell.x + points.x * (cell.y + points.y * cell.z);
    sum = sum + w * (share.x * textureLoad(bounce_map, vec2<i32>(side.x, row), 0).rgb
      + share.y * textureLoad(bounce_map, vec2<i32>(2 + side.y, row), 0).rgb
      + share.z * textureLoad(bounce_map, vec2<i32>(4 + side.z, row), 0).rgb);
    weights = weights + w;
  }
  return sum / weights;
}

fn bell(width: f32, x: f32) -> f32 {
  return exp(-0.5 * x * x / (width * width)) / (sqrt(2.0 * PI) * width);
}

fn hair_fresnel(cosine: f32) -> f32 {
  return 0.0465 + 0.9535 * pow(1.0 - clamp(cosine, 0.0, 1.0), 5.0);
}

// Karis 2016, "Physically Based Hair Shading in Unreal": a strand mirrors light off its surface, lets it through, and
// mirrors it off its inner side, which colours it; what is left goes from strand to strand
fn direct_hair(s: Surface, v: vec3<f32>, l: vec3<f32>, radiance: vec3<f32>) -> Reflected {
  let t = s.strand;
  let sin_l = clamp(dot(t, l), -1.0, 1.0);
  let sin_v = clamp(dot(t, v), -1.0, 1.0);
  let cos_d = max(cos(0.5 * abs(asin(sin_v) - asin(sin_l))), 1e-3);
  let l_round = l - sin_l * t;
  let v_round = v - sin_v * t;
  let cos_phi = dot(l_round, v_round) * inverseSqrt(dot(l_round, l_round) * dot(v_round, v_round) + 1e-4);
  let cos_half = sqrt(clamp(0.5 + 0.5 * cos_phi, 0.0, 1.0));
  let width = max(s.hair * s.hair, 0.01);
  // the scales of a strand tilt its shine by this much
  let tilt = 0.035;
  let sum = sin_l + sin_v;
  let color = max(s.diffuse, vec3<f32>(1e-4));

  let off = 2.0 * sin(-tilt) * (cos(-tilt) * cos_half * sqrt(1.0 - sin_v * sin_v) + sin(-tilt) * sin_v);
  let outer = bell(max(width * sqrt(2.0) * cos_half, 1e-3), sum - 2.0 * off) * 0.25 * cos_half
    * hair_fresnel(sqrt(clamp(0.5 + 0.5 * dot(v, l), 0.0, 1.0)));

  let bent = 1.0 / (1.19 / cos_d + 0.36 * cos_d);
  let h = cos_half * (1.0 + bent * (0.6 - 0.8 * cos_phi));
  let enters = 1.0 - hair_fresnel(cos_d * sqrt(clamp(1.0 - h * h, 0.0, 1.0)));
  let through = bell(0.5 * width, sum - tilt) * exp(-3.65 * cos_phi - 3.98) * enters * enters
    * pow(color, vec3<f32>(0.5 * sqrt(max(1.0 - h * h * bent * bent, 0.0)) / cos_d));

  let turned = hair_fresnel(0.5 * cos_d);
  let inner = bell(2.0 * width, sum - 4.0 * tilt) * exp(17.0 * cos_phi - 16.78) * (1.0 - turned) * (1.0 - turned) * turned
    * pow(color, vec3<f32>(0.8 / cos_d));

  let facing = normalize(v_round + vec3<f32>(1e-5));
  let round = mix(clamp((dot(facing, l) + 1.0) / 4.0, 0.0, 1.0), 1.0 - abs(sin_l), 0.33);
  var out: Reflected;
  // the picture already shows the colour that light has after going from strand to strand, so it tints that light once
  // (Karis takes the root of a single strand's colour, which turns dark hair in a picture grey)
  out.diffuse = radiance * color * round / PI;
  out.specular = radiance * (outer + through + inner);
  return out;
}

// three's perturbNormal2Arb: the surface frame from how the position and the UV change across the screen, so a mesh
// needs no tangents. `n` faces the viewer; red leans along u, green against v.
fn detailed_normal(n: vec3<f32>, lean: vec3<f32>, dx: vec3<f32>, dy: vec3<f32>, du: vec2<f32>, dv: vec2<f32>) -> vec3<f32> {
  let across = cross(n, dy);
  let down = cross(n, dx);
  let t = across * du.x - down * dv.x;
  let b = down * dv.y - across * du.y;
  let longest = max(dot(t, t), dot(b, b));
  if (longest <= 0.0) {
    return n;
  }
  let k = inverseSqrt(longest);
  return normalize(t * (lean.x * k) + b * (lean.y * k) + n * lean.z);
}

struct Laid {
  color: vec4<f32>,
  // which way the surface leans, in the mesh's own axes, and how much of its normal stays
  lean: vec4<f32>,
  // red: how open, green: how rough, blue: how metallic
  surface: vec3<f32>,
};

// over how much of its height the second layer thins out
const THIN: f32 = 0.5;

fn random_at(cell: vec3<f32>) -> f32 {
  var p = fract(cell * vec3<f32>(0.1031, 0.1030, 0.0973));
  p = p + dot(p, p.yxz + 33.33);
  return fract((p.x + p.y) * p.z);
}

// smooth noise from 0 to 1, one hill about every unit
fn hills(p: vec3<f32>) -> f32 {
  let c = floor(p);
  let f = fract(p);
  let u = f * f * (3.0 - 2.0 * f);
  let low = mix(mix(random_at(c), random_at(c + vec3<f32>(1.0, 0.0, 0.0)), u.x),
    mix(random_at(c + vec3<f32>(0.0, 1.0, 0.0)), random_at(c + vec3<f32>(1.0, 1.0, 0.0)), u.x), u.y);
  let high = mix(mix(random_at(c + vec3<f32>(0.0, 0.0, 1.0)), random_at(c + vec3<f32>(1.0, 0.0, 1.0)), u.x),
    mix(random_at(c + vec3<f32>(0.0, 1.0, 1.0)), random_at(c + vec3<f32>(1.0)), u.x), u.y);
  return mix(low, high, u.z);
}

// where the second layer lies thick or thin, from 0 to 1: patches with bent outlines that fray into ever smaller ones.
// `far` is how many patches one pixel spans: what is finer than a pixel is left out
fn settled(p: vec3<f32>, far: f32) -> f32 {
  let bend = vec3<f32>(hills(p * 1.7 + 3.1), hills(p * 1.7 + 11.3), hills(p * 1.7 + 23.9)) - 0.5;
  let q = p + 0.5 * bend;
  let fine = 1.0 - smoothstep(vec3<f32>(0.25), vec3<f32>(0.6), far * vec3<f32>(3.1, 8.3, 23.0));
  let part = vec3<f32>(hills(q * 3.1 + 7.0), hills(q * 8.3 + 13.0), hills(q * 23.0 + 29.0)) - 0.5;
  let sum = 0.5 + 0.56 * (hills(q) - 0.5) + dot(part * fine, vec3<f32>(0.26, 0.2, 0.16));
  // the hills are mostly of middling height; spread evenly, a share of them is a share of the surface
  return smoothstep(0.26, 0.74, sum);
}

// one picture set seen along one axis: the texels and the lean along u and against v
fn laid_once(color: texture_2d<f32>, normal: texture_2d<f32>, surface: texture_2d<f32>, uv: vec2<f32>, dx: vec2<f32>, dy: vec2<f32>) -> Laid {
  var out: Laid;
  out.color = textureSampleGrad(color, color_sampler, uv, dx, dy);
  out.lean = vec4<f32>(textureSampleGrad(normal, color_sampler, uv, dx, dy).xyz * 2.0 - 1.0, 0.0);
  out.surface = textureSampleGrad(surface, color_sampler, uv, dx, dy).rgb;
  return out;
}

// the same, turned a quarter where `turned` says so
fn laid_side(color: texture_2d<f32>, normal: texture_2d<f32>, surface: texture_2d<f32>, uv: vec2<f32>, dx: vec2<f32>, dy: vec2<f32>, turned: f32) -> Laid {
  var out: Laid;
  if (turned < 1.0) {
    out = laid_once(color, normal, surface, uv, dx, dy);
  }
  if (turned > 0.0) {
    var other = laid_once(color, normal, surface, vec2<f32>(-uv.y, uv.x) + 0.37, vec2<f32>(-dx.y, dx.x), vec2<f32>(-dy.y, dy.x));
    other.lean = vec4<f32>(-other.lean.y, other.lean.x, other.lean.z, 0.0);
    out.color = mix(out.color, other.color, turned);
    out.lean = mix(out.lean, other.lean, turned);
    out.surface = mix(out.surface, other.surface, turned);
  }
  return out;
}

// a picture set laid from the mesh's three sides: `p` in repeats, `n` the surface normal in the mesh's axes
fn laid(color: texture_2d<f32>, normal: texture_2d<f32>, surface: texture_2d<f32>, p: vec3<f32>, dx: vec3<f32>, dy: vec3<f32>, n: vec3<f32>, turned: f32) -> Laid {
  var weight = pow(abs(n), vec3<f32>(8.0));
  weight = weight / (weight.x + weight.y + weight.z);
  weight = max(weight - 0.02, vec3<f32>(0.0));
  weight = weight / (weight.x + weight.y + weight.z);
  var out: Laid;
  if (weight.x > 0.0) {
    let s = laid_side(color, normal, surface, vec2<f32>(p.z, -p.y), vec2<f32>(dx.z, -dx.y), vec2<f32>(dy.z, -dy.y), turned);
    out.color += s.color * weight.x;
    out.lean += vec4<f32>(0.0, s.lean.y, s.lean.x, s.lean.z) * weight.x;
    out.surface += s.surface * weight.x;
  }
  if (weight.y > 0.0) {
    let s = laid_side(color, normal, surface, p.xz, dx.xz, dy.xz, turned);
    out.color += s.color * weight.y;
    out.lean += vec4<f32>(s.lean.x, 0.0, -s.lean.y, s.lean.z) * weight.y;
    out.surface += s.surface * weight.y;
  }
  if (weight.z > 0.0) {
    let s = laid_side(color, normal, surface, vec2<f32>(p.x, -p.y), vec2<f32>(dx.x, -dx.y), vec2<f32>(dy.x, -dy.y), turned);
    out.color += s.color * weight.z;
    out.lean += vec4<f32>(s.lean.x, s.lean.y, 0.0, s.lean.z) * weight.z;
    out.surface += s.surface * weight.z;
  }
  return out;
}

// What of the opaque scene stands in the mirror at `world`: its colour, and how sure the view is of it.
fn mirrored(world: vec3<f32>, n: vec3<f32>, v: vec3<f32>, roughness: f32) -> vec4<f32> {
  let away = reflect(-v, n);
  let size = vec2<f32>(textureDimensions(far_map));
  var before = 0.0;
  var t = 0.06 + 0.004 * distance(world, frame.camera_pos.xyz);
  var at = vec2<f32>(-1.0);
  var found = 0.0;
  for (var i = 0; i < 40; i++) {
    let p = world + away * t;
    let clip = frame.view_proj * vec4<f32>(p, 1.0);
    let uv = vec2<f32>(0.5 + 0.5 * clip.x / clip.w, 0.5 - 0.5 * clip.y / clip.w);
    if (clip.w <= 0.0 || any(uv < vec2<f32>(0.0)) || any(uv >= vec2<f32>(1.0))) {
      found = 0.0;
      break;
    }
    at = uv;
    // nothing met yet: the ray leaves into what the view shows there, the sky in the end
    found = 0.8;
    let there = textureLoad(far_map, vec2<i32>(uv * size), 0).r;
    let here = distance(p, frame.camera_pos.xyz);
    if (here > there) {
      if (here - there > 0.4 + 2.0 * (t - before)) {
        found = 0.0;
        break;
      }
      var low = before;
      var high = t;
      for (var k = 0; k < 5; k++) {
        let middle = 0.5 * (low + high);
        let q = world + away * middle;
        let c = frame.view_proj * vec4<f32>(q, 1.0);
        let u = vec2<f32>(0.5 + 0.5 * c.x / c.w, 0.5 - 0.5 * c.y / c.w);
        at = u;
        if (distance(q, frame.camera_pos.xyz) > textureLoad(far_map, vec2<i32>(u * size), 0).r) {
          high = middle;
        } else {
          low = middle;
        }
      }
      found = 1.0;
      break;
    }
    before = t;
    t *= 1.24;
  }
  let edge = smoothstep(vec2<f32>(0.0), vec2<f32>(0.08), at) * smoothstep(vec2<f32>(0.0), vec2<f32>(0.08), 1.0 - at);
  // as wide on the view whatever the size of the picture it reads; far_map is half the view
  let levels = floor(log2(2.0 * max(size.x, size.y)));
  let coarser = log2(2.0 * size.x / f32(textureDimensions(transmission_map, 0).x));
  let blur = max(roughness * levels * 0.9 - coarser, 0.0);
  return vec4<f32>(textureSampleLevel(transmission_map, transmission_sampler, clamp(at, vec2<f32>(0.0), vec2<f32>(1.0)), blur).rgb, found * edge.x * edge.y);
}

struct Cut {
  @location(0) color: vec4<f32>,
  @builtin(sample_mask) samples: u32,
};

@fragment
fn fs_main(in: VertexOut, @builtin(front_facing) front: bool) -> @location(0) vec4<f32> {
  return shaded(in, front);
}

@fragment
fn fs_cutout(in: VertexOut, @builtin(front_facing) front: bool) -> Cut {
  let share = kept_share(textureSample(color_map, color_sampler, in.uv).a, in.uv);
  let color = shaded(in, front);
  // the first sample comes third, so that a picture with one sample per pixel keeps what is more than half there
  var samples = array<u32, 5>(0u, 2u, 6u, 7u, 15u);
  let kept = samples[u32(round(share * 4.0))];
  if (kept == 0u) {
    discard;
  }
  return Cut(vec4<f32>(color.rgb, 1.0), kept);
}

fn shaded(in: VertexOut, front: bool) -> vec4<f32> {
  let flags = u32(object.params.w);
  let flat_shaded = (flags & FLAG_FLAT) != 0u;
  var texel = textureSample(color_map, color_sampler, in.uv);
  // derivatives before the cutout's discard, which leaves the rest of the shader in non-uniform control flow
  let face = cross(dpdx(in.world), dpdy(in.world));
  let across = dpdx(in.world);
  let down = dpdy(in.world);
  let uv_across = dpdx(in.uv);
  let uv_down = dpdy(in.uv);
  let normal_texel = textureSample(normal_map, color_sampler, in.uv).xyz;
  var surface_texel = select(vec3<f32>(1.0), textureSample(surface_map, color_sampler, in.uv).rgb, (flags & FLAG_SURFACE_MAP) != 0u);
  let size = vec3<f32>(length(object.model[0].xyz), length(object.model[1].xyz), length(object.model[2].xyz));
  let place = in.local * size;
  let place_across = dpdx(place);
  let place_down = dpdy(place);
  let axes = mat3x3<f32>(object.model[0].xyz / size.x, object.model[1].xyz / size.y, object.model[2].xyz / size.z);
  var paint = object.color;
  let level = vec4<f32>(0.0, 0.0, 0.0, 1.0);
  var lean = level;
  if (object.lay.x > 0.0) {
    let side = transpose(axes) * select(normalize(in.normal), normalize(face), flat_shaded);
    let turned = select(0.0, smoothstep(0.42, 0.58, hills(place / (object.lay.x * 1.7))), (flags & FLAG_VARY) != 0u);
    let k = 1.0 / object.lay.x;
    let under = laid(color_map, normal_map, surface_map, place * k, place_across * k, place_down * k, side, turned);
    texel = under.color;
    lean = select(level, under.lean, (flags & FLAG_NORMAL_MAP) != 0u);
    surface_texel = select(vec3<f32>(1.0), under.surface, (flags & FLAG_SURFACE_MAP) != 0u);
    if ((flags & FLAG_MAP) == 0u) {
      texel = vec4<f32>(1.0);
    }
    if (object.lay.z > 0.0) {
      let at = place / object.over.w;
      let height = settled(at, max(length(place_across), length(place_down)) / object.over.w) + 0.3 * (1.0 - surface_texel.r);
      let up = select(1.0, smoothstep(0.35, 0.8, (axes * side).y), (flags & FLAG_OVER_LIES) != 0u);
      let cover = object.lay.z * up;
      let edge = mix(1.0, -THIN, cover);
      let share = select(smoothstep(edge, edge + THIN, height), 1.0, cover >= 1.0) * step(0.001, up);
      if (share > 0.0) {
        let j = 1.0 / object.lay.w;
        let top = laid(over_color_map, over_normal_map, over_surface_map, place * j, place_across * j, place_down * j, side, turned);
        let top_color = object.over.rgb * select(vec3<f32>(1.0), top.color.rgb, (flags & FLAG_OVER_MAP) != 0u);
        texel = vec4<f32>(mix(paint.rgb * texel.rgb, top_color, share), texel.a);
        paint = vec4<f32>(1.0, 1.0, 1.0, paint.a);
        lean = mix(lean, select(level, top.lean, (flags & FLAG_OVER_NORMAL) != 0u), share);
        surface_texel = mix(surface_texel, select(vec3<f32>(1.0, 1.0, 0.0), top.surface, (flags & FLAG_OVER_SURFACE) != 0u), share);
      }
    }
  } else if ((flags & FLAG_MAP) == 0u) {
    texel = vec4<f32>(1.0);
  }
  let roughness = ibl_material_roughness(object.params.y * surface_texel.g, select(normalize(in.normal), normalize(face), flat_shaded));
  let base = paint * in.tint * texel;
  let kind = u32(object.params.z);
  if (kind == 0u || kind == 4u) {
    if ((flags & FLAG_CUTOUT) != 0u && base.a < ALPHA_TEST) {
      discard;
    }
    return fogged(finish(base.rgb, base.a), in.world, (flags & FLAG_ADDITIVE) != 0u);
  }
  var n = normalize(in.normal);
  if (flat_shaded) {
    n = normalize(face);
  }
  let v = normalize(frame.camera_pos.xyz - in.world);
  if (flat_shaded) {
    if (dot(n, v) < 0.0) { n = -n; }
  } else if (!front) {
    n = -n;
  }
  if (object.lay.x > 0.0) {
    n = normalize(n * lean.w + axes * (lean.xyz * object.physical.z));
  } else if ((flags & FLAG_NORMAL_MAP) != 0u) {
    let lean = normal_texel * 2.0 - 1.0;
    n = detailed_normal(n, vec3<f32>(lean.xy * object.physical.z, lean.z), across, down, uv_across, uv_down);
  }
  let metalness = clamp(object.params.x * surface_texel.b, 0.0, 1.0);
  let physical = kind == 2u;
  let specular = ibl_specular(base.rgb, metalness, object.physical.y, physical);
  var s: Surface;
  s.diffuse = base.rgb * (1.0 - metalness);
  s.specular = specular.rgb;
  s.roughness = roughness;
  s.toon = kind == 3u;
  if (s.toon) {
    s.diffuse = base.rgb;
  }
  let reach = select(0.0, object.custom_a.y, kind == 1u);
  // the same on every triangle: a bend measured from one to the next shows their edges
  s.wrap = select(vec3<f32>(0.0), vec3<f32>(0.25, 0.09, 0.05), reach > 0.0);
  let along_v = (down * uv_across.x - across * uv_down.x) * sign(uv_across.x * uv_down.y - uv_across.y * uv_down.x);
  s.hair = select(0.0, object.custom_a.z, kind == 1u && dot(along_v, along_v) > 0.0);
  // laid onto the round surface the normals describe, or every triangle of a bent lock shines by itself
  let round_n = normalize(in.normal);
  let lies = along_v - round_n * dot(round_n, along_v);
  let laid = lies * inverseSqrt(max(dot(lies, lies), 1e-30));
  // Scheuermann 2004: the picture leans each strand a little along itself, or a whole lock shines as one patch
  let leant = laid - n * dot(n, laid);
  s.strand = leant * inverseSqrt(max(dot(leant, leant), 1e-30));

  var diffuse = vec3<f32>(0.0);
  var spec = vec3<f32>(0.0);
  // indirect: ambient and hemisphere irradiance over a Lambert surface
  var indirect = frame.ambient.rgb;
  if (frame.hemi_sky.w > 0.5) {
    let weight = 0.5 * n.y + 0.5;
    indirect = indirect + mix(frame.hemi_ground.rgb, frame.hemi_sky.rgb, weight);
  }
  indirect = indirect + bounced(in.world, n);
  let open = mix(1.0, surface_texel.r, object.lay.y)
    * textureSampleLevel(open_map, cube_uv_sampler, in.clip.xy / (vec2<f32>(textureDimensions(open_map)) * 2.0), 0.0).r;
  diffuse = diffuse + open * indirect * s.diffuse / PI;
  // three gives scene.environment to MeshStandardMaterial and its subclass alone
  if ((kind == 1u || physical) && frame.options.w > 0.0) {
    let ibl = ibl_indirect(n, v, s.diffuse, specular.rgb, specular.w, s.roughness);
    let share = open * frame.options.w;
    diffuse = diffuse + share * ibl.diffuse;
    spec = spec + share * ibl.specular;
  }
  if ((flags & FLAG_MIRRORS) != 0u) {
    let seen = mirrored(in.world, n, v, s.roughness);
    let glance = pow(1.0 - clamp(dot(n, v), 0.0, 1.0), 5.0);
    spec = mix(spec, seen.rgb * (specular.rgb + (1.0 - specular.rgb) * glance * (1.0 - s.roughness)), seen.a * object.custom_a.x);
  }

  if (frame.dir_to_light.w > 0.5) {
    var visible = 1.0;
    var within = vec3<f32>(0.0);
    let l = normalize(frame.dir_to_light.xyz);
    if ((flags & FLAG_RECEIVE_SHADOW) != 0u) {
      visible = shadow_factor(in.shadow_coord);
      if (reach > 0.0) {
        within = shadow_passed(in.world, reach);
      }
    }
    let r = direct(s, n, v, l, frame.dir_color.rgb);
    diffuse = diffuse + max(vec3<f32>(visible), within) * r.diffuse + within * clamp(-dot(n, l), 0.0, 1.0) * frame.dir_color.rgb * s.diffuse / PI;
    spec = spec + visible * r.specular;
  }
  let count = u32(frame.options.x);
  for (var i = 0u; i < MAX_POINTS; i = i + 1u) {
    if (i >= count) { break; }
    let to_light = frame.point_pos[i].xyz - in.world;
    let distance = length(to_light);
    let cutoff = frame.point_pos[i].w;
    let decay = frame.point_color[i].w;
    var falloff = 1.0 / max(pow(distance, decay), 0.01);
    if (cutoff > 0.0) {
      let q = distance / cutoff;
      let t = clamp(1.0 - q * q * q * q, 0.0, 1.0);
      falloff = falloff * t * t;
    }
    let l = to_light / max(distance, 1e-6);
    let radiance = frame.point_color[i].rgb * falloff;
    let r = direct(s, n, v, l, radiance);
    var visible = 1.0;
    var within = vec3<f32>(0.0);
    if ((flags & FLAG_RECEIVE_SHADOW) != 0u) {
      visible = lamp_visible(i, in.world, n);
      if (reach > 0.0) {
        within = lamp_passed(i, in.world, reach);
      }
    }
    diffuse = diffuse + max(vec3<f32>(visible), within) * r.diffuse + within * clamp(-dot(n, l), 0.0, 1.0) * radiance * s.diffuse / PI;
    spec = spec + visible * r.specular;
  }
  var alpha = base.a;
  let transmission = object.physical.x;
  if (physical && transmission > 0.0) {
    let t = transmission_volume_refraction(n, v, s.roughness, s.diffuse, specular.rgb, specular.w, in.world,
      object.model, frame.view_proj, object.physical.y, 0.0, vec3<f32>(1.0), 0.0, false);
    diffuse = mix(diffuse, t.rgb, transmission);
    alpha = base.a * mix(1.0, t.a, transmission);
  }
  // what glows is a lamp's to throw about, so a point that measures bounced light does not count it again
  let own = select(object.emissive.rgb * in.tint.rgb, vec3<f32>(0.0), frame.bounce_points.w > 0.5);
  return fogged(finish(diffuse + spec + own, alpha), in.world, (flags & FLAG_ADDITIVE) != 0u);
}
