// Shared by every scene3d shader: the frame uniform, three.js's ACES fit and the sRGB encode. The lit pass follows three.js r160's physically based model (Lambert diffuse over
// pi, GGX specular with Schlick Fresnel and correlated Smith visibility, its toon ramp and its ACES fit) so scenes
// keep their look when they move from three.js to this renderer.

const MAX_POINTS: u32 = 8u;
const PI: f32 = 3.141592653589793;

struct Frame {
  view_proj: mat4x4<f32>,
  light_view_proj: mat4x4<f32>,
  camera_pos: vec4<f32>,
  ambient: vec4<f32>,
  hemi_sky: vec4<f32>,
  hemi_ground: vec4<f32>,
  dir_to_light: vec4<f32>,
  dir_color: vec4<f32>,
  shadow: vec4<f32>,
  point_pos: array<vec4<f32>, 8>,
  point_color: array<vec4<f32>, 8>,
  // x: point count, y: 1 for ACES tone mapping, z: 1 to encode sRGB in the shader, w: the strength of the bound environment, 0 without one
  options: vec4<f32>,
  // the camera's world-space right and up axes, for billboards
  camera_right: vec4<f32>,
  camera_up: vec4<f32>,
  // x: seconds on the canvas clock, y: how deep the directional light's shadow picture reaches
  clock: vec4<f32>,
  // rgb: linear fog colour, w: 1 when the scene has fog
  fog_color: vec4<f32>,
  // x: near, y: far, in world distance from the camera
  fog_range: vec4<f32>,
  // per point light: x: its row pair in the lamp map, -1 without shadows, y: bias, z: near, w: far
  point_shadow: array<vec4<f32>, 8>,
  // how wide each point light is, four to a row; 0 is a point
  point_size: array<vec4<f32>, 2>,
  // the box of points that measure bounced light: its low corner, w: 1 when there is one
  bounce_low: vec4<f32>,
  bounce_high: vec4<f32>,
  // xyz: the points along each edge, w: 1 while one of them looks round
  bounce_points: vec4<f32>,
};

@group(0) @binding(0) var<uniform> frame: Frame;

fn aces(color_in: vec3<f32>) -> vec3<f32> {
  let input_mat = mat3x3<f32>(
    vec3<f32>(0.59719, 0.07600, 0.02840),
    vec3<f32>(0.35458, 0.90834, 0.13383),
    vec3<f32>(0.04823, 0.01566, 0.83777));
  let output_mat = mat3x3<f32>(
    vec3<f32>(1.60475, -0.10208, -0.00327),
    vec3<f32>(-0.53108, 1.10813, -0.07276),
    vec3<f32>(-0.07367, -0.00605, 1.07602));
  var color = input_mat * (color_in / 0.6);
  let a = color * (color + 0.0245786) - 0.000090537;
  let b = color * (0.983729 * color + 0.4329510) + 0.238081;
  color = output_mat * (a / b);
  return clamp(color, vec3<f32>(0.0), vec3<f32>(1.0));
}

fn encode_srgb(c: vec3<f32>) -> vec3<f32> {
  let lo = c * 12.92;
  let hi = 1.055 * pow(c, vec3<f32>(1.0 / 2.4)) - 0.055;
  return select(hi, lo, c <= vec3<f32>(0.0031308));
}

fn finish(color: vec3<f32>, alpha: f32) -> vec4<f32> {
  var c = color;
  if (frame.options.y > 0.5) {
    c = aces(c);
  }
  if (frame.options.z > 0.5) {
    c = encode_srgb(clamp(c, vec3<f32>(0.0), vec3<f32>(1.0)));
  }
  return vec4<f32>(c, alpha);
}


// mixed after `finish`, in the space the frame's clear is written in, so far fog meets a background of the same colour
fn fogged(out: vec4<f32>, world: vec3<f32>, additive: bool) -> vec4<f32> {
  if (frame.fog_color.w < 0.5) {
    return out;
  }
  let f = clamp((distance(world, frame.camera_pos.xyz) - frame.fog_range.x) / (frame.fog_range.y - frame.fog_range.x), 0.0, 1.0);
  // added light fades out instead of turning into the fog colour
  if (additive) {
    return vec4<f32>(out.rgb, out.a * (1.0 - f));
  }
  var fog = frame.fog_color.rgb;
  if (frame.options.z > 0.5) {
    fog = encode_srgb(fog);
  }
  return vec4<f32>(mix(out.rgb, fog, f), out.a);
}
