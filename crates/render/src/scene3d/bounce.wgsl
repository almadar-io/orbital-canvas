// What a measuring point saw in its six pictures, gathered into the light that arrives on a surface facing each of
// six ways: one row per point, +x -x +y -y +z -z across.

const SIDE: i32 = 16;

// from a place in one of the six pictures to the way it lies
@group(0) @binding(0) var<uniform> ways: array<mat4x4<f32>, 6>;
@group(0) @binding(1) var seen_map: texture_2d<f32>;

@vertex
fn vs_whole(@builtin(vertex_index) index: u32) -> @builtin(position) vec4<f32> {
  let p = vec2<f32>(f32((index << 1u) & 2u), f32(index & 2u));
  return vec4<f32>(p * 2.0 - 1.0, 0.0, 1.0);
}

@fragment
fn fs_gather(@builtin(position) clip: vec4<f32>) -> @location(0) vec4<f32> {
  let column = i32(clip.x);
  let row = i32(clip.y);
  var facing = vec3<f32>(0.0);
  facing[column / 2] = select(1.0, -1.0, column % 2 == 1);
  var sum = vec3<f32>(0.0);
  var weights = 0.0;
  for (var face = 0; face < 6; face++) {
    for (var y = 0; y < SIDE; y++) {
      for (var x = 0; x < SIDE; x++) {
        let at = (vec2<f32>(f32(x), f32(y)) + 0.5) / f32(SIDE) * 2.0 - 1.0;
        let p = ways[face] * vec4<f32>(at.x, -at.y, 1.0, 1.0);
        let faced = dot(normalize(p.xyz), facing);
        if (faced > 0.0) {
          // a texel at the corner of a picture covers less of the round than one in its middle
          let w = faced / pow(1.0 + dot(at, at), 1.5);
          sum += w * textureLoad(seen_map, vec2<i32>(face * SIDE + x, row * SIDE + y), 0).rgb;
          weights += w;
        }
      }
    }
  }
  // the light on a surface, as `ambient` counts it: pi times what comes from everywhere alike
  return vec4<f32>(sum / weights * 3.14159265, 1.0);
}
