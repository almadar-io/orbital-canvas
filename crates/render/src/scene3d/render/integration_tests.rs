use super::Renderer3D;
use crate::gpu::drawable::{resolve, DrawableGpu};
use crate::gpu::GpuHost;
use glam::{Mat4, Vec3};
use orbital_canvas_base::scene3d::geometry;
use orbital_canvas_base::scene3d::model::*;
use orbital_core_base::gpu::GpuAnswerer;
use orbital_core_base::os::OsOp;
use orbital_core_base::value::Value;

const SIZE: u32 = 64;

fn renderer() -> Option<Renderer3D> {
    let shared = crate::device::shared_device().ok()?;
    Some(Renderer3D::new(shared.device.clone(), shared.queue.clone()))
}

fn scene(meshes: Vec<MeshInstance>) -> Scene3D {
    Scene3D {
        camera: Camera {
            eye: [0.0, 0.0, 8.0],
            target: [0.0, 0.0, 0.0],
            up: [0.0, 1.0, 0.0],
            projection: Projection::Perspective {
                fov_y_degrees: 45.0,
            },
            near: 0.1,
            far: 100.0,
        },
        background: [0.0, 0.0, 0.0, 1.0],
        lights: Lights::default(),
        shadows: false,
        tone_mapping: ToneMapping::None,
        meshes,
        grid: None,
        interaction: Interaction::default(),
        animated: false,
        environment: None,
        post: None,
        time: 0.0,
        fog: None,
        sky: None,
        drawing: None,
    }
}

fn instance(mesh: MeshData, transform: Mat4, material: Material) -> MeshInstance {
    MeshInstance {
        mesh: mesh.into(),
        pose: Vec::new(),
        transform: transform.to_cols_array(),
        material,
        cast_shadow: false,
        receive_shadow: false,
        id: None,
        glow: None,
        bones: None,
        copies: None,
        points: None,
    }
}

fn draw(renderer: &mut Renderer3D, scene: &Scene3D) -> Vec<u8> {
    let shared = crate::device::shared_device().expect("device");
    let texture = shared.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("scene3d integration target"),
        size: wgpu::Extent3d {
            width: SIZE,
            height: SIZE,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8UnormSrgb,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    shared
        .device
        .push_error_scope(wgpu::ErrorFilter::Validation);
    let mut encoder = shared.device.create_command_encoder(&Default::default());
    renderer
        .encode(&mut encoder, scene, &texture, 4)
        .expect("render");
    let rgba = crate::texture::copy_texture_to_rgba(
        &shared.device,
        &shared.queue,
        encoder,
        &texture,
        SIZE,
        SIZE,
    )
    .expect("readback");
    let errors = pollster::block_on(shared.device.pop_error_scope());
    assert!(errors.is_none(), "{errors:?}");
    rgba
}

fn pixel(rgba: &[u8], x: u32, y: u32) -> [u8; 4] {
    let i = ((y * SIZE + x) * 4) as usize;
    [rgba[i], rgba[i + 1], rgba[i + 2], rgba[i + 3]]
}

fn luma(p: [u8; 4]) -> u32 {
    p[0] as u32 + p[1] as u32 + p[2] as u32
}

#[test]
fn the_room_environment_lights_a_metal_sphere_that_no_light_reaches() {
    let Some(mut r) = renderer() else { return };
    let sphere = instance(
        geometry::sphere(2.0, 32, 16).unwrap(),
        Mat4::IDENTITY,
        Material {
            kind: MaterialKind::Standard,
            metalness: 1.0,
            roughness: 0.2,
            ..Material::default()
        },
    );
    let dark = scene(vec![sphere]);
    let lit = Scene3D {
        environment: Some(EnvironmentKind::Room),
        ..dark.clone()
    };
    let (with, without) = (draw(&mut r, &lit), draw(&mut r, &dark));
    let center = (SIZE / 2, SIZE / 2);
    assert!(
        luma(pixel(&with, center.0, center.1)) > 60,
        "the room reflects off the metal: {:?}",
        pixel(&with, center.0, center.1)
    );
    assert!(
        luma(pixel(&without, center.0, center.1)) < 6,
        "control: without the environment no light reaches it: {:?}",
        pixel(&without, center.0, center.1)
    );
    assert_eq!(
        pixel(&with, 1, 1),
        [0, 0, 0, 255],
        "the environment lights materials, not the background"
    );
}

#[test]
fn a_basic_material_ignores_the_environment() {
    let Some(mut r) = renderer() else { return };
    let gray = Material {
        kind: MaterialKind::Basic,
        color: [0.2, 0.2, 0.2],
        ..Material::default()
    };
    let plain = scene(vec![instance(
        geometry::plane(4.0, 4.0).unwrap(),
        Mat4::IDENTITY,
        gray,
    )]);
    let lit = Scene3D {
        environment: Some(EnvironmentKind::Room),
        ..plain.clone()
    };
    assert_eq!(
        pixel(&draw(&mut r, &lit), SIZE / 2, SIZE / 2),
        pixel(&draw(&mut r, &plain), SIZE / 2, SIZE / 2)
    );
}

#[test]
fn a_glow_spreads_a_shape_coverage_past_its_edge_in_its_color_under_the_shape() {
    let Some(mut r) = renderer() else { return };
    let flat = |rgb: [f32; 3]| Material {
        kind: MaterialKind::Flat(Flat::default()),
        color: rgb,
        side: Side::Double,
        ..Material::default()
    };
    let square = instance(
        geometry::plane(2.0, 2.0).unwrap(),
        Mat4::IDENTITY,
        flat([1.0, 1.0, 1.0]),
    );
    let mut glow = instance(
        geometry::plane(2.0, 2.0).unwrap(),
        Mat4::IDENTITY,
        flat([0.0, 1.0, 0.0]),
    );
    glow.glow = Some(0.3);
    let with = draw(&mut r, &scene(vec![glow, square.clone()]));
    let without = draw(&mut r, &scene(vec![square]));
    // the square spans about 19 pixels around the center; this one is a few pixels outside it
    let outside = (SIZE / 2 + 13, SIZE / 2);
    let p = pixel(&with, outside.0, outside.1);
    assert!(
        p[1] > 20 && p[0] < 8 && p[2] < 8,
        "the glow reaches past the edge in its color: {p:?}"
    );
    assert_eq!(
        pixel(&without, outside.0, outside.1),
        [0, 0, 0, 255],
        "control: without the glow nothing is drawn there"
    );
    let far = (2, 2);
    assert_eq!(
        pixel(&with, far.0, far.1),
        [0, 0, 0, 255],
        "three sigmas out the glow is gone"
    );
    let center = (SIZE / 2, SIZE / 2);
    assert_eq!(
        pixel(&with, center.0, center.1),
        pixel(&without, center.0, center.1),
        "the shape draws over its glow"
    );
}

fn glowing_square() -> Scene3D {
    scene(vec![instance(
        geometry::plane(2.0, 2.0).unwrap(),
        Mat4::IDENTITY,
        Material {
            kind: MaterialKind::Standard,
            color: [0.0, 0.0, 0.0],
            emissive: [1.0, 1.0, 1.0],
            emissive_intensity: 4.0,
            ..Material::default()
        },
    )])
}

#[test]
fn bloom_spreads_a_bright_emissive_past_its_edge() {
    let Some(mut r) = renderer() else { return };
    let plain = glowing_square();
    let bloomed = Scene3D {
        post: Some(PostSettings {
            bloom: Some(BloomSettings {
                intensity: 1.0,
                threshold: 0.9,
                smoothing: 0.3,
            }),
            vignette: None,
            ..PostSettings::default()
        }),
        ..plain.clone()
    };
    let (with, without) = (draw(&mut r, &bloomed), draw(&mut r, &plain));
    // the square spans about 19 pixels around the center; this one is a few pixels outside it
    let outside = (SIZE / 2 + 14, SIZE / 2);
    assert!(
        luma(pixel(&with, outside.0, outside.1)) > 30,
        "bloom glows past the edge: {:?}",
        pixel(&with, outside.0, outside.1)
    );
    assert_eq!(
        pixel(&without, outside.0, outside.1),
        [0, 0, 0, 255],
        "control: without post the background stays black"
    );
    assert!(
        pixel(&with, SIZE / 2, SIZE / 2)[0] == 255,
        "the square itself stays saturated"
    );
}

#[test]
fn a_vignette_alone_darkens_the_corners_and_skips_tone_mapping() {
    let Some(mut r) = renderer() else { return };
    let gray = Material {
        kind: MaterialKind::Basic,
        color: [0.5, 0.5, 0.5],
        ..Material::default()
    };
    let plain = Scene3D {
        tone_mapping: ToneMapping::Aces,
        ..scene(vec![instance(
            geometry::plane(20.0, 20.0).unwrap(),
            Mat4::IDENTITY,
            gray,
        )])
    };
    let vignetted = Scene3D {
        post: Some(PostSettings {
            bloom: None,
            vignette: Some(VignetteSettings {
                offset: 0.3,
                darkness: 0.6,
            }),
            ..PostSettings::default()
        }),
        ..plain.clone()
    };
    let (with, without) = (draw(&mut r, &vignetted), draw(&mut r, &plain));
    let corner = luma(pixel(&with, 1, 1));
    let center = luma(pixel(&with, SIZE / 2, SIZE / 2));
    assert!(corner + 30 < center, "corner {corner} center {center}");
    // linear 0.5 encodes to 188 untoned; three's ACES fit lifts it to about 197
    let untoned = pixel(&with, SIZE / 2, SIZE / 2)[0];
    assert!((185..=191).contains(&untoned), "{untoned}");
    let toned = pixel(&without, SIZE / 2, SIZE / 2)[0];
    assert!(
        toned >= 193,
        "control: without a composer ACES applies: {toned}"
    );
    let empty = Scene3D {
        post: Some(PostSettings::default()),
        ..plain.clone()
    };
    assert_eq!(
        draw(&mut r, &empty),
        without,
        "control: post with no effect mounts no composer"
    );
}

fn pane(transmission: f32, side: Side) -> Scene3D {
    let behind = instance(
        geometry::plane(20.0, 20.0).unwrap(),
        Mat4::from_translation(glam::Vec3::new(0.0, 0.0, -2.0)),
        Material {
            kind: MaterialKind::Basic,
            ..Material::default()
        },
    );
    let glass = instance(
        geometry::plane(3.0, 3.0).unwrap(),
        Mat4::IDENTITY,
        Material {
            kind: MaterialKind::Physical,
            color: [0.1, 1.0, 0.1],
            roughness: 0.0,
            transmission,
            side,
            ..Material::default()
        },
    );
    scene(vec![glass, behind])
}

#[test]
fn a_transmissive_pane_shows_what_is_behind_it_tinted() {
    let Some(mut r) = renderer() else { return };
    let (glass, opaque) = (
        draw(&mut r, &pane(1.0, Side::Front)),
        draw(&mut r, &pane(0.0, Side::Front)),
    );
    let [red, green, _, _] = pixel(&glass, SIZE / 2, SIZE / 2);
    assert!(
        green > 200 && red + 80 < green,
        "the white wall shows through, tinted green: {:?}",
        pixel(&glass, SIZE / 2, SIZE / 2)
    );
    assert!(
        luma(pixel(&opaque, SIZE / 2, SIZE / 2)) < 10,
        "control: an opaque unlit pane hides the wall: {:?}",
        pixel(&opaque, SIZE / 2, SIZE / 2)
    );
    assert_eq!(
        pixel(&glass, 2, 2),
        [255, 255, 255, 255],
        "the wall around the pane is untouched"
    );
    let double = draw(&mut r, &pane(1.0, Side::Double));
    let [_, green, _, _] = pixel(&double, SIZE / 2, SIZE / 2);
    assert!(
        green > 100,
        "a double-sided pane still transmits: {:?}",
        pixel(&double, SIZE / 2, SIZE / 2)
    );
}

fn register_png(url: &str, width: u32, height: u32) {
    let image = image::RgbaImage::from_fn(width, height, |x, y| {
        if (x + y) % 2 == 0 {
            image::Rgba([255, 255, 255, 255])
        } else {
            image::Rgba([0, 0, 0, 255])
        }
    });
    let mut bytes = Vec::new();
    image
        .write_to(
            &mut std::io::Cursor::new(&mut bytes),
            image::ImageFormat::Png,
        )
        .expect("png");
    orbital_canvas_paint::asset::register_asset(url, bytes.into(), Some("image/png"));
}

#[test]
fn linear_maps_get_a_full_mip_chain_and_nearest_ones_keep_one_level() {
    let Some(mut r) = renderer() else { return };
    let shared = crate::device::shared_device().expect("device");
    let (checker, dot) = (
        "test://scene3d/mips-checker.png",
        "test://scene3d/mips-dot.png",
    );
    register_png(checker, 8, 4);
    register_png(dot, 1, 1);
    shared
        .device
        .push_error_scope(wgpu::ErrorFilter::Validation);
    for (url, nearest) in [(checker, false), (checker, true), (dot, false)] {
        assert!(r.map(url, nearest).expect("map").is_some());
    }
    let errors = pollster::block_on(shared.device.pop_error_scope());
    assert!(errors.is_none(), "{errors:?}");
    assert_eq!(r.map_levels(checker, false), Some(4), "8x4 down to 1x1");
    assert_eq!(
        r.map_levels(checker, true),
        Some(1),
        "three's NearestFilter generates no mips"
    );
    assert_eq!(
        r.map_levels(dot, false),
        Some(1),
        "control: a 1x1 texture has one level"
    );
}

#[test]
fn a_pictures_mips_are_sent_before_the_scene_is() {
    let Some(mut r) = renderer() else { return };
    let url = "test://scene3d/mips-sent-alone.png";
    register_png(url, 256, 256);
    let plane = scene(vec![instance(
        geometry::plane(2.0, 2.0).unwrap(),
        Mat4::IDENTITY,
        Material {
            kind: MaterialKind::Basic,
            map: Some(url.into()),
            ..Material::default()
        },
    )]);
    let target = r.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("scene3d never sent"),
        size: wgpu::Extent3d { width: SIZE, height: SIZE, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8UnormSrgb,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    });
    let mut unsent = r.device.create_command_encoder(&Default::default());
    r.encode(&mut unsent, &plane, &target, 4).expect("render");
    drop(unsent);
    let [v, _, _, _] = pixel(&draw(&mut r, &plane), SIZE / 2, SIZE / 2);
    assert!((175..=200).contains(&v), "the picture's small levels are there though its first scene was never sent: {v}");
}

#[test]
fn a_mapped_plane_draws_through_its_mips() {
    let Some(mut r) = renderer() else { return };
    let url = "test://scene3d/mips-far-checker.png";
    register_png(url, 256, 256);
    let far = |nearest: bool| {
        let kind = if nearest {
            MaterialKind::Flat(Flat {
                nearest: true,
                ..Flat::default()
            })
        } else {
            MaterialKind::Basic
        };
        scene(vec![instance(
            geometry::plane(2.0, 2.0).unwrap(),
            Mat4::IDENTITY,
            Material {
                kind,
                map: Some(url.into()),
                ..Material::default()
            },
        )])
    };
    let filtered = draw(&mut r, &far(false));
    let [v, _, _, _] = pixel(&filtered, SIZE / 2, SIZE / 2);
    // a 256-texel checker over ~19 pixels averages to linear 0.5, which encodes to 188
    assert!((175..=200).contains(&v), "mipmapped average: {v}");
    let aliased = draw(&mut r, &far(true));
    let [n, _, _, _] = pixel(&aliased, SIZE / 2, SIZE / 2);
    assert!(
        !(10..=245).contains(&n),
        "control: nearest sampling picks one texel: {n}"
    );
}

// WebGL2 has multisampled renderbuffers and no multisampled textures, and the GL backend makes a renderbuffer only
// of a multisampled texture whose one usage is RENDER_ATTACHMENT; any other usage aborts the browser's fallback.
fn shaded(wgsl: &str, a: [f32; 4], blend: ShaderBlend) -> Material {
    Material {
        kind: MaterialKind::Shader,
        side: Side::Double,
        shader: Some(SurfaceShader {
            wgsl: wgsl.into(),
            a,
            b: [0.0; 4],
            since: 0.0,
            blend,
        }),
        ..Material::default()
    }
}

const PAINT_A: &str = "fn shade(px: Pixel) -> vec4<f32> { return vec4<f32>(px.a.rgb, px.a.a); }";

#[test]
fn a_shader_material_colours_its_surface_with_the_programs_wgsl() {
    let Some(mut r) = renderer() else { return };
    let red = shaded(PAINT_A, [1.0, 0.0, 0.0, 1.0], ShaderBlend::Opaque);
    let plane = instance(geometry::plane(2.0, 2.0).unwrap(), Mat4::IDENTITY, red);
    let rgba = draw(&mut r, &scene(vec![plane]));
    assert_eq!(pixel(&rgba, SIZE / 2, SIZE / 2), [255, 0, 0, 255]);
    assert_eq!(
        pixel(&rgba, 2, 2),
        [0, 0, 0, 255],
        "control: nothing outside the plane"
    );
}

#[test]
fn two_shader_materials_each_run_their_own_wgsl() {
    let Some(mut r) = renderer() else { return };
    let left = instance(
        geometry::plane(1.0, 1.0).unwrap(),
        Mat4::from_translation(glam::Vec3::new(-1.0, 0.0, 0.0)),
        shaded(PAINT_A, [0.0, 1.0, 0.0, 1.0], ShaderBlend::Opaque),
    );
    let right = instance(
        geometry::plane(1.0, 1.0).unwrap(),
        Mat4::from_translation(glam::Vec3::new(1.0, 0.0, 0.0)),
        shaded(
            "fn shade(px: Pixel) -> vec4<f32> { return vec4<f32>(0.0, 0.0, 1.0, 1.0); }",
            [0.0; 4],
            ShaderBlend::Opaque,
        ),
    );
    let rgba = draw(&mut r, &scene(vec![left, right]));
    // a unit of the scene is about 9.7 pixels here
    assert_eq!(pixel(&rgba, SIZE / 2 - 10, SIZE / 2), [0, 255, 0, 255]);
    assert_eq!(pixel(&rgba, SIZE / 2 + 10, SIZE / 2), [0, 0, 255, 255]);
}

#[test]
fn a_shader_material_reads_the_canvas_clock_and_its_place_on_the_mesh() {
    let Some(mut r) = renderer() else { return };
    let wgsl = "fn shade(px: Pixel) -> vec4<f32> { return vec4<f32>(px.time, step(0.0, px.local.x), 0.0, 1.0); }";
    let plane = instance(
        geometry::plane(2.0, 2.0).unwrap(),
        Mat4::IDENTITY,
        shaded(wgsl, [0.0; 4], ShaderBlend::Opaque),
    );
    let at = |time: f32| Scene3D {
        time,
        ..scene(vec![plane.clone()])
    };
    let start = draw(&mut r, &at(0.0));
    let later = draw(&mut r, &at(1.0));
    assert_eq!(pixel(&start, SIZE / 2 + 5, SIZE / 2), [0, 255, 0, 255]);
    assert_eq!(pixel(&later, SIZE / 2 + 5, SIZE / 2), [255, 255, 0, 255]);
    assert_eq!(
        pixel(&later, SIZE / 2 - 5, SIZE / 2),
        [255, 0, 0, 255],
        "the mesh's left half"
    );
}

#[test]
fn an_additive_shader_material_adds_to_what_is_behind_it() {
    let Some(mut r) = renderer() else { return };
    let behind = instance(
        geometry::plane(2.0, 2.0).unwrap(),
        Mat4::from_translation(glam::Vec3::new(0.0, 0.0, -1.0)),
        shaded(PAINT_A, [1.0, 0.0, 0.0, 1.0], ShaderBlend::Opaque),
    );
    let glow = |blend| {
        instance(
            geometry::plane(2.0, 2.0).unwrap(),
            Mat4::IDENTITY,
            shaded(PAINT_A, [0.0, 0.0, 1.0, 1.0], blend),
        )
    };
    let added = draw(
        &mut r,
        &scene(vec![behind.clone(), glow(ShaderBlend::Additive)]),
    );
    let over = draw(&mut r, &scene(vec![behind, glow(ShaderBlend::Opaque)]));
    assert_eq!(pixel(&added, SIZE / 2, SIZE / 2), [255, 0, 255, 255]);
    assert_eq!(
        pixel(&over, SIZE / 2, SIZE / 2),
        [0, 0, 255, 255],
        "control: opaque covers"
    );
}

#[test]
fn a_shader_that_does_not_declare_shade_is_refused_before_the_device_sees_it() {
    assert!(orbital_canvas_base::shaders::check_surface(PAINT_A).is_ok());
    let wrong = orbital_canvas_base::shaders::check_surface(
        "fn tint(px: Pixel) -> vec4<f32> { return px.a; }",
    );
    assert!(wrong.is_err_and(|e| e.contains("shade")));
    let mistyped = orbital_canvas_base::shaders::check_surface(
        "fn shade(px: Pixel) -> vec4<f32> { return px.time; }",
    );
    assert!(mistyped.is_err());
}

#[test]
fn every_multisampled_target_is_only_a_render_attachment() {
    let Some(mut r) = renderer() else { return };
    let sphere = instance(
        geometry::sphere(2.0, 16, 8).unwrap(),
        Mat4::IDENTITY,
        Material::default(),
    );
    draw(&mut r, &scene(vec![sphere]));
    let targets = r.targets.as_ref().expect("the frame made its targets");
    assert_eq!(targets.samples, 4);
    let color = targets
        .color
        .as_ref()
        .expect("the multisampled color target");
    for (name, view) in [("color", color), ("depth", &targets.depth)] {
        assert_eq!(view.texture().sample_count(), 4, "{name}");
        assert_eq!(
            view.texture().usage(),
            wgpu::TextureUsages::RENDER_ATTACHMENT,
            "{name}"
        );
    }
}

#[test]
fn control_the_shadow_map_is_a_single_sample_texture_the_shader_reads() {
    let Some(mut r) = renderer() else { return };
    let view = super::kept_depth(&r.device, &mut r.shadow_map, [256, 256], "scene3d shadow map");
    assert_eq!(view.texture().sample_count(), 1);
    assert!(view
        .texture()
        .usage()
        .contains(wgpu::TextureUsages::TEXTURE_BINDING));
}

#[test]
fn fog_covers_a_far_mesh_and_leaves_the_background() {
    let Some(mut r) = renderer() else { return };
    let black = Material {
        kind: MaterialKind::Basic,
        color: [0.0; 3],
        ..Material::default()
    };
    let plain = scene(vec![instance(
        geometry::plane(2.0, 2.0).unwrap(),
        Mat4::IDENTITY,
        black,
    )]);
    let fogged = Scene3D {
        fog: Some(Fog {
            color: [1.0; 3],
            near: 1.0,
            far: 2.0,
        }),
        ..plain.clone()
    };
    let (with, without) = (draw(&mut r, &fogged), draw(&mut r, &plain));
    let center = (SIZE / 2, SIZE / 2);
    assert_eq!(pixel(&with, center.0, center.1), [255, 255, 255, 255]);
    assert_eq!(pixel(&without, center.0, center.1), [0, 0, 0, 255]);
    assert_eq!(pixel(&with, 1, 1), [0, 0, 0, 255]);
}

#[test]
fn a_program_that_keeps_out_of_the_fog_shows_its_own_colour_far_away() {
    let Some(mut r) = renderer() else { return };
    let mut far_plane = |fog: bool| {
        let red = Material {
            fog,
            ..shaded(PAINT_A, [1.0, 0.0, 0.0, 1.0], ShaderBlend::Opaque)
        };
        let plane = instance(geometry::plane(2.0, 2.0).unwrap(), Mat4::IDENTITY, red);
        let hazy = Scene3D {
            fog: Some(Fog {
                color: [1.0; 3],
                near: 1.0,
                far: 2.0,
            }),
            ..scene(vec![plane])
        };
        pixel(&draw(&mut r, &hazy), SIZE / 2, SIZE / 2)
    };
    assert_eq!(far_plane(false), [255, 0, 0, 255]);
    assert_eq!(far_plane(true), [255, 255, 255, 255]);
}

#[test]
fn a_sky_paints_a_gradient_from_the_top_of_the_view_to_the_bottom() {
    let Some(mut r) = renderer() else { return };
    let sky = Scene3D {
        sky: Some(Sky {
            top: [1.0, 0.0, 0.0, 1.0],
            bottom: [0.0, 0.0, 1.0, 1.0],
        }),
        ..scene(Vec::new())
    };
    let rgba = draw(&mut r, &sky);
    let (top, bottom) = (pixel(&rgba, SIZE / 2, 0), pixel(&rgba, SIZE / 2, SIZE - 1));
    assert!(top[0] > 240 && top[2] < 40, "{top:?}");
    assert!(bottom[2] > 240 && bottom[0] < 40, "{bottom:?}");
}

/// Milliseconds the processor spends encoding one frame, the median of 30 after 5 to warm up.
fn encode_ms(renderer: &mut Renderer3D, mut scene_at: impl FnMut(usize) -> Scene3D) -> f64 {
    let mut times: Vec<f64> = (0..35)
        .map(|i| {
            let scene = scene_at(i);
            let start = std::time::Instant::now();
            draw_only(renderer, &scene);
            start.elapsed().as_secs_f64() * 1000.0
        })
        .skip(5)
        .collect();
    times.sort_by(f64::total_cmp);
    times[times.len() / 2]
}

fn draw_only(renderer: &mut Renderer3D, scene: &Scene3D) {
    let shared = crate::device::shared_device().expect("device");
    let texture = shared.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("scene3d cost target"),
        size: wgpu::Extent3d {
            width: SIZE,
            height: SIZE,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8UnormSrgb,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    });
    let mut encoder = shared.device.create_command_encoder(&Default::default());
    renderer
        .encode(&mut encoder, scene, &texture, 4)
        .expect("render");
    shared.queue.submit([encoder.finish()]);
}

/// A piece without triangles is left out and the rest of the scene is drawn as without it.
#[test]
fn a_mesh_without_triangles_leaves_the_rest_of_the_scene() {
    let Some(mut renderer) = renderer() else {
        return;
    };
    let ball = || {
        instance(
            geometry::sphere(1.0, 16, 16).expect("sphere"),
            Mat4::IDENTITY,
            Material {
                kind: MaterialKind::Basic,
                color: [0.2, 0.2, 0.2],
                ..Material::default()
            },
        )
    };
    let mut hidden = geometry::sphere(1.0, 16, 16).expect("sphere");
    hidden.indices.clear();
    let hidden = instance(hidden, Mat4::IDENTITY, Material::default());
    let without = draw(&mut renderer, &scene(vec![ball()]));
    let with = draw(&mut renderer, &scene(vec![hidden, ball()]));
    assert_eq!(with, without);
    assert!(luma(pixel(&with, SIZE / 2, SIZE / 2)) > 0);
}

/// The frame cost of still copies of one model, light and heavy. Run by hand: `--ignored --nocapture frame_cost`.
#[test]
#[ignore = "G-ORBITAL-GAME-RENDERER-044: prints timings, run by hand"]
fn frame_cost_of_still_models() {
    let Some(mut renderer) = renderer() else {
        return;
    };
    for (rings, copies) in [(48, 60), (48, 120), (170, 20)] {
        let ball = geometry::sphere(0.2, rings, rings).expect("sphere");
        let triangles = ball.indices.len() / 3;
        let still = scene(
            (0..copies)
                .map(|i| {
                    instance(
                        ball.clone(),
                        Mat4::from_translation(glam::Vec3::new(i as f32 * 0.02 - 1.0, 0.0, 0.0)),
                        Material::default(),
                    )
                })
                .collect(),
        );
        println!(
            "{copies} copies of {triangles} triangles: {:.2} ms",
            encode_ms(&mut renderer, |_| still.clone())
        );
    }
}

/// A tall strip whose lower half follows bone 0 and upper half bone 1, blended across the middle; `extra` unused
/// bones come first.
fn limb(extra: usize) -> (MeshData, orbital_canvas_base::scene3d::Influences) {
    let rows = 9;
    let mut data = MeshData::default();
    let (mut joints, mut weights) = (Vec::new(), Vec::new());
    for row in 0..rows {
        let t = row as f32 / (rows - 1) as f32;
        for x in [-0.5, 0.5] {
            data.positions.push([x, t * 4.0 - 2.0, 0.0]);
            data.normals.push([0.0, 0.0, 1.0]);
            data.uvs.push([x + 0.5, t]);
            joints.push([extra as u16, extra as u16 + 1, 0, 0]);
            weights.push([1.0 - t, t, 0.0, 0.0]);
        }
        if row > 0 {
            let a = (row as u32 - 1) * 2;
            data.indices.extend([a, a + 1, a + 2, a + 1, a + 3, a + 2]);
        }
    }
    (
        data,
        orbital_canvas_base::scene3d::Influences { joints, weights },
    )
}

fn bend(extra: usize, angle: f32) -> Vec<Mat4> {
    let mut pose = vec![Mat4::from_scale(glam::Vec3::splat(9.0)); extra];
    pose.extend([
        Mat4::from_rotation_y(angle * 0.5),
        Mat4::from_rotation_z(angle) * Mat4::from_translation(glam::Vec3::new(0.3, 0.0, 0.4)),
    ]);
    pose
}

/// The limb over a floor its shadow falls on.
fn limb_scene(limb: MeshInstance) -> Scene3D {
    let floor = MeshInstance {
        receive_shadow: true,
        ..instance(
            geometry::cuboid(12.0, 0.2, 12.0).unwrap(),
            Mat4::from_translation(glam::Vec3::new(0.0, -2.2, 0.0)),
            Material {
                kind: MaterialKind::Standard,
                color: [0.9, 0.9, 0.9],
                ..Material::default()
            },
        )
    };
    let mut scene = scene(vec![
        MeshInstance {
            cast_shadow: true,
            ..limb
        },
        floor,
    ]);
    scene.camera.eye = [2.0, 3.0, 7.0];
    scene.shadows = true;
    scene.lights.directional = Some(DirectionalLight {
        position: [4.0, 8.0, 4.0],
        target: [0.0; 3],
        color: [1.0; 3],
        intensity: 3.0,
        shadow: Some(ShadowSettings {
            map_size: 256,
            extent: 8.0,
            near: 0.1,
            far: 30.0,
            bias: 0.0,
            normal_bias: 0.02,
        }),
    });
    scene
}

fn furthest(a: &[u8], b: &[u8]) -> u8 {
    a.iter()
        .zip(b)
        .map(|(a, b)| a.abs_diff(*b))
        .max()
        .unwrap_or(0)
}

#[test]
fn a_mesh_posed_in_the_shader_is_the_mesh_posed_on_the_processor() {
    let Some(mut r) = renderer() else { return };
    let paint = || Material {
        kind: MaterialKind::Standard,
        color: [0.9, 0.3, 0.1],
        side: Side::Double,
        ..Material::default()
    };
    // the second skin has more bones than the shader holds
    for extra in [0, super::MAX_BONES] {
        let (data, influences) = limb(extra);
        let shared =
            orbital_canvas_base::scene3d::SharedMesh::skinned(data.clone(), influences).unwrap();
        let posed = |angle: f32| MeshInstance {
            mesh: shared.clone(),
            pose: bend(extra, angle),
            ..instance(MeshData::default(), Mat4::from_rotation_y(0.3), paint())
        };
        let by_hand = |angle: f32| {
            let i = posed(angle);
            MeshInstance {
                mesh: i.posed().unwrap().into_owned().into(),
                pose: Vec::new(),
                ..i
            }
        };
        let (shader, processor) = (
            draw(&mut r, &limb_scene(posed(0.9))),
            draw(&mut r, &limb_scene(by_hand(0.9))),
        );
        assert!(
            furthest(&shader, &processor) <= 3,
            "{extra} spare bones: {} apart",
            furthest(&shader, &processor)
        );
        let straight = draw(&mut r, &limb_scene(posed(0.0)));
        assert!(furthest(&shader, &straight) > 60, "control: the pose shows");
    }
}

/// A buffer a program made, holding `pose` as bone rows from byte `offset`; the host and handle keep it alive.
fn program_bones(pose: &[Mat4], offset: u64) -> (GpuHost, Value, BoneSource) {
    let rows: Vec<f32> = pose.iter().flat_map(|m| rows_of(*m)).collect();
    program_buffer(&rows, offset, &["copy-src", "copy-dst"])
}

fn rows_of(m: Mat4) -> [f32; 12] {
    let rows = m.transpose().to_cols_array();
    std::array::from_fn(|i| rows[i])
}

fn program_buffer(words: &[f32], offset: u64, usage: &[&str]) -> (GpuHost, Value, BoneSource) {
    let host = GpuHost::new();
    let device = host
        .answer(OsOp::GpuDeviceOpen, &[crate::gpu::record([])])
        .expect("device")
        .get("device")
        .cloned()
        .expect("device handle");
    let size = offset + std::mem::size_of_val(words) as u64;
    let usage = Value::array(
        usage
            .iter()
            .map(|u| Value::string((*u).to_string()))
            .collect::<Vec<_>>(),
    );
    let buffer = host
        .answer(
            OsOp::GpuBufferCreate,
            &[
                device.clone(),
                crate::gpu::record([("size", Value::Int(size as i64)), ("usage", usage)]),
            ],
        )
        .expect("buffer")
        .get("buffer")
        .cloned()
        .expect("buffer handle");
    let source = BoneSource {
        id: buffer.as_int().expect("buffer id") as u64,
        device: device.as_int().expect("device id") as u64,
        offset,
    };
    let Ok(DrawableGpu::Buffer { buffer: made, .. }) = resolve(source.id, source.device) else {
        panic!("the new buffer does not resolve");
    };
    crate::device::shared_device()
        .expect("device")
        .queue
        .write_buffer(&made, offset, bytemuck::cast_slice(words));
    (host, buffer, source)
}

#[test]
fn a_programs_bone_buffer_replaces_the_pose_of_a_skin() {
    let Some(mut r) = renderer() else { return };
    let (data, influences) = limb(0);
    let mesh = orbital_canvas_base::scene3d::SharedMesh::skinned(data, influences).unwrap();
    let posed = |angle: f32| MeshInstance {
        mesh: mesh.clone(),
        pose: bend(0, angle),
        ..instance(
            MeshData::default(),
            Mat4::from_rotation_y(0.3),
            Material {
                kind: MaterialKind::Standard,
                color: [0.9, 0.3, 0.1],
                side: Side::Double,
                ..Material::default()
            },
        )
    };
    let (_host, _buffer, source) = program_bones(&bend(0, -0.9), 96);
    let driven = draw(
        &mut r,
        &limb_scene(MeshInstance {
            bones: Some(source),
            ..posed(0.9)
        }),
    );
    let wanted = draw(&mut r, &limb_scene(posed(-0.9)));
    assert!(
        furthest(&driven, &wanted) <= 3,
        "{} apart",
        furthest(&driven, &wanted)
    );
    let clip = draw(&mut r, &limb_scene(posed(0.9)));
    assert!(furthest(&driven, &clip) > 60, "control: the two poses differ");
}

#[test]
fn a_mesh_without_a_skin_rides_on_its_first_bone() {
    let Some(mut r) = renderer() else { return };
    let (data, _) = limb(0);
    let at = |transform: Mat4| {
        instance(
            data.clone(),
            transform,
            Material {
                kind: MaterialKind::Standard,
                color: [0.9, 0.3, 0.1],
                side: Side::Double,
                ..Material::default()
            },
        )
    };
    let shift = Mat4::from_translation(glam::Vec3::new(0.8, 0.5, 0.0));
    let (_host, _buffer, source) = program_bones(&[shift], 0);
    let driven = draw(
        &mut r,
        &limb_scene(MeshInstance {
            bones: Some(source),
            ..at(Mat4::IDENTITY)
        }),
    );
    let moved = draw(&mut r, &limb_scene(at(shift)));
    assert!(
        furthest(&driven, &moved) <= 3,
        "{} apart",
        furthest(&driven, &moved)
    );
    let still = draw(&mut r, &limb_scene(at(Mat4::IDENTITY)));
    assert!(furthest(&driven, &still) > 60, "control: the shift shows");
}

fn red() -> Material {
    Material {
        kind: MaterialKind::Standard,
        color: [0.9, 0.3, 0.1],
        side: Side::Double,
        ..Material::default()
    }
}

#[test]
fn a_mesh_its_bones_carry_into_view_is_drawn() {
    let Some(mut r) = renderer() else { return };
    let (data, _) = limb(0);
    let away = glam::Vec3::new(60.0, 0.0, 0.0);
    let (_host, _buffer, source) = program_bones(&[Mat4::from_translation(-away)], 0);
    let driven = draw(
        &mut r,
        &limb_scene(MeshInstance {
            bones: Some(source),
            ..instance(data.clone(), Mat4::from_translation(away), red())
        }),
    );
    let here = draw(
        &mut r,
        &limb_scene(instance(data.clone(), Mat4::IDENTITY, red())),
    );
    assert!(furthest(&driven, &here) <= 3, "{} apart", furthest(&driven, &here));
    let there = draw(
        &mut r,
        &limb_scene(instance(data, Mat4::from_translation(away), red())),
    );
    assert!(furthest(&here, &there) > 60, "control: out there nothing shows");
}

#[test]
fn a_program_places_and_colours_the_copies_of_a_mesh() {
    let Some(mut r) = renderer() else { return };
    let (data, _) = limb(0);
    let places = [
        Mat4::from_scale_rotation_translation(
            glam::Vec3::splat(0.5),
            glam::Quat::from_rotation_z(0.7),
            glam::Vec3::new(0.8, 0.4, 0.0),
        ),
        Mat4::from_scale_rotation_translation(
            glam::Vec3::splat(0.4),
            glam::Quat::IDENTITY,
            glam::Vec3::new(-0.8, -0.2, 0.0),
        ),
        Mat4::from_scale(glam::Vec3::ZERO),
    ];
    let words: Vec<f32> = places
        .iter()
        .zip([[1.0, 1.0, 1.0, 1.0], [0.0, 2.0, 1.0, 1.0], [1.0; 4]])
        .flat_map(|(m, tint)| rows_of(*m).into_iter().chain(tint))
        .collect();
    let (_host, _buffer, at) = program_buffer(&words, 64, &["vertex", "copy-dst"]);
    let copies = draw(
        &mut r,
        &limb_scene(MeshInstance {
            copies: Some(Box::new(CopySource {
                at: CopyRows::Program(at),
                count: 3,
                whole: false,
            })),
            ..instance(data.clone(), Mat4::IDENTITY, red())
        }),
    );
    let mut each = limb_scene(instance(data.clone(), places[0], red()));
    each.meshes.push(MeshInstance {
        cast_shadow: true,
        ..instance(
            data.clone(),
            places[1],
            Material {
                color: [0.0, 0.6, 0.1],
                ..red()
            },
        )
    });
    let wanted = draw(&mut r, &each);
    assert!(furthest(&copies, &wanted) <= 3, "{} apart", furthest(&copies, &wanted));
    let one = draw(&mut r, &limb_scene(instance(data, Mat4::IDENTITY, red())));
    assert!(furthest(&copies, &one) > 60, "control: the copies show");
}

#[test]
fn the_copies_of_a_finished_model_keep_its_own_size_and_turn() {
    let Some(mut r) = renderer() else { return };
    let (data, _) = limb(0);
    let own = Mat4::from_scale_rotation_translation(
        glam::Vec3::new(0.5, 0.9, 0.5),
        glam::Quat::from_rotation_z(0.6),
        glam::Vec3::new(0.0, 0.3, 0.0),
    );
    let place = Mat4::from_rotation_translation(glam::Quat::from_rotation_z(-0.9), glam::Vec3::new(0.6, 0.2, 0.0));
    let words: Vec<f32> = rows_of(place).into_iter().chain([1.0; 4]).collect();
    let (_host, _buffer, at) = program_buffer(&words, 64, &["vertex", "copy-dst"]);
    let mut shown = |whole: bool| {
        draw(
            &mut r,
            &limb_scene(MeshInstance {
                copies: Some(Box::new(CopySource {
                    at: CopyRows::Program(at),
                    count: 1,
                    whole,
                })),
                ..instance(data.clone(), own, red())
            }),
        )
    };
    let (outside, inside) = (shown(true), shown(false));
    let given = draw(
        &mut r,
        &limb_scene(MeshInstance {
            copies: Some(Box::new(CopySource {
                at: CopyRows::Given(words.iter().map(|w| w.to_bits()).collect()),
                count: 1,
                whole: true,
            })),
            ..instance(data.clone(), own, red())
        }),
    );
    assert!(furthest(&given, &outside) == 0, "places given with the scene stand where a program's do");
    let wanted = draw(&mut r, &limb_scene(instance(data, place * own, red())));
    assert!(furthest(&outside, &wanted) <= 3, "{} apart", furthest(&outside, &wanted));
    assert!(furthest(&inside, &wanted) > 60, "control: in the mesh's own space it stands elsewhere");
}

#[test]
fn a_program_moves_the_vertices_of_a_mesh() {
    let Some(mut r) = renderer() else { return };
    let (data, _) = limb(0);
    let turn = Mat4::from_rotation_z(0.6) * Mat4::from_translation(glam::Vec3::new(0.5, 0.0, 0.0));
    let words = |colour: f32| -> Vec<f32> {
        data.positions
            .iter()
            .zip(&data.normals)
            .flat_map(|(p, n)| {
                let p = turn.transform_point3((*p).into());
                let n = turn.transform_vector3((*n).into());
                [p.x, p.y, p.z, 1.0, n.x, n.y, n.z, colour]
            })
            .collect()
    };
    let (_host, _buffer, at) = program_buffer(&words(0.0), 32, &["vertex", "copy-dst"]);
    let moved = draw(
        &mut r,
        &limb_scene(MeshInstance {
            points: Some(at),
            ..instance(data.clone(), Mat4::IDENTITY, red())
        }),
    );
    let wanted = draw(&mut r, &limb_scene(instance(data.clone(), turn, red())));
    assert!(furthest(&moved, &wanted) <= 3, "{} apart", furthest(&moved, &wanted));
    let still = draw(&mut r, &limb_scene(instance(data.clone(), Mat4::IDENTITY, red())));
    assert!(furthest(&moved, &still) > 60, "control: the move shows");
    let plain = |color: [f32; 3]| Material { color, ..red() };
    let (_host, _buffer, at) = program_buffer(&words(1.0 + 255.0), 32, &["vertex", "copy-dst"]);
    let coloured = draw(
        &mut r,
        &limb_scene(MeshInstance {
            points: Some(at),
            ..instance(data.clone(), Mat4::IDENTITY, plain([1.0; 3]))
        }),
    );
    let wanted = draw(&mut r, &limb_scene(instance(data, turn, plain([1.0, 0.0, 0.0]))));
    assert!(furthest(&coloured, &wanted) <= 3, "a corner's colour multiplies: {}", furthest(&coloured, &wanted));
}

#[test]
fn a_released_bone_buffer_is_refused_by_name() {
    let Some(mut r) = renderer() else { return };
    let (data, _) = limb(0);
    let (host, buffer, source) = program_bones(&[Mat4::IDENTITY], 0);
    host.answer(OsOp::GpuRelease, &[buffer]).expect("release");
    let driven = MeshInstance {
        bones: Some(source),
        ..instance(data, Mat4::IDENTITY, Material::default())
    };
    let shared = crate::device::shared_device().expect("device");
    let target = shared.device.create_texture(&wgpu::TextureDescriptor {
        label: None,
        size: wgpu::Extent3d {
            width: 8,
            height: 8,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8UnormSrgb,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    });
    let mut encoder = shared.device.create_command_encoder(&Default::default());
    let refused = r.encode(&mut encoder, &scene(vec![driven]), &target, 1);
    assert!(
        matches!(refused, Err(super::Render3DError::Invalid(ref m)) if m.contains("is not a live buffer or texture")),
        "{refused:?}"
    );
}

#[test]
fn walking_people_share_one_mesh_on_the_device() {
    let Some(mut r) = renderer() else { return };
    let (data, influences) = limb(0);
    let shared = orbital_canvas_base::scene3d::SharedMesh::skinned(data, influences).unwrap();
    for step in 0..5 {
        let people = (0..4)
            .map(|i| MeshInstance {
                mesh: shared.clone(),
                pose: bend(0, step as f32 * 0.2 + i as f32),
                ..instance(
                    MeshData::default(),
                    Mat4::from_translation(glam::Vec3::new(i as f32 - 2.0, 0.0, 0.0)),
                    Material::default(),
                )
            })
            .collect();
        draw_only(&mut r, &scene(people));
    }
    assert_eq!(r.meshes.len(), 1, "a pose uploads bones, never vertices");
}

#[test]
fn a_pose_short_of_its_skins_bones_is_refused() {
    let Some(mut r) = renderer() else { return };
    let (data, influences) = limb(0);
    let mesh = orbital_canvas_base::scene3d::SharedMesh::skinned(data, influences).unwrap();
    let short = MeshInstance {
        mesh,
        pose: vec![Mat4::IDENTITY],
        ..instance(MeshData::default(), Mat4::IDENTITY, Material::default())
    };
    let shared = crate::device::shared_device().expect("device");
    let target = shared.device.create_texture(&wgpu::TextureDescriptor {
        label: None,
        size: wgpu::Extent3d {
            width: 8,
            height: 8,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8UnormSrgb,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    });
    let mut encoder = shared.device.create_command_encoder(&Default::default());
    let refused = r.encode(&mut encoder, &scene(vec![short]), &target, 1);
    assert!(
        matches!(refused, Err(super::Render3DError::Invalid(ref m)) if m.contains("1 bones pose a skin of 2")),
        "{refused:?}"
    );
}

#[test]
fn what_is_out_of_view_is_not_drawn_and_what_only_casts_a_shadow_into_it_still_does() {
    let Some(mut r) = renderer() else { return };
    let (data, _) = limb(0);
    let base = limb_scene(instance(
        data,
        Mat4::IDENTITY,
        Material {
            side: Side::Double,
            ..Material::default()
        },
    ));
    let alone = draw(&mut r, &base);
    // a block between the light and the floor, above the top of the frame
    let mut shaded = base.clone();
    let block = |at: [f32; 3]| MeshInstance {
        cast_shadow: true,
        ..instance(
            geometry::cuboid(1.5, 0.2, 1.5).unwrap(),
            Mat4::from_translation(at.into()),
            Material::default(),
        )
    };
    shaded.meshes.push(block([3.0, 5.5, 3.0]));
    let with_block = draw(&mut r, &shaded);
    assert_eq!(
        r.drawn,
        (2, 2),
        "the block is lit nowhere in the frame, its shadow is"
    );
    assert!(
        furthest(&alone, &with_block) > 40,
        "the shadow falls into the frame"
    );
    let mut behind = base.clone();
    behind
        .meshes
        .extend((0..20).map(|i| block([i as f32, 0.0, 60.0])));
    assert_eq!(
        draw(&mut r, &behind),
        alone,
        "what is behind the camera changes no pixel"
    );
    assert_eq!(
        r.drawn,
        (1, 2),
        "and is not drawn, for the frame or the shadow"
    );
}

#[test]
fn a_wide_ground_is_painted_after_what_stands_on_it() {
    let Some(mut r) = renderer() else { return };
    let put = |size: [f32; 3], at: [f32; 3]| {
        instance(geometry::cuboid(size[0], size[1], size[2]).unwrap(), Mat4::from_translation(at.into()), Material::default())
    };
    let ground = put([40.0, 0.2, 40.0], [0.0, -1.1, 0.0]);
    let (near, far) = (put([0.5; 3], [0.0, -0.5, 1.0]), put([0.5; 3], [0.0, -0.5, -2.0]));
    let given = scene(vec![ground, far, near]);
    draw(&mut r, &given);
    assert_eq!(r.painted, [2, 1, 0], "the nearer box, the farther one, then the ground that reaches past both");
}

#[test]
fn a_box_is_out_of_view_only_when_it_all_lies_beyond_one_side() {
    let view = Mat4::perspective_rh(1.0, 1.0, 0.1, 50.0);
    let at = |x: f32, y: f32, z: f32, half: f32| {
        orbital_canvas_base::scene3d::Extent {
            min: glam::Vec3::new(x - half, y - half, z - half),
            max: glam::Vec3::new(x + half, y + half, z + half),
        }
        .corners()
    };
    assert!(super::in_view(&view, &at(0.0, 0.0, -5.0, 0.5)));
    assert!(
        super::in_view(&view, &at(3.0, 0.0, -5.0, 0.5)),
        "half across the right edge"
    );
    assert!(
        super::in_view(&view, &at(0.0, 0.0, 0.0, 40.0)),
        "the camera stands inside it"
    );
    for (why, corners) in [
        ("right", at(9.0, 0.0, -5.0, 0.5)),
        ("left", at(-9.0, 0.0, -5.0, 0.5)),
        ("above", at(0.0, 9.0, -5.0, 0.5)),
        ("below", at(0.0, -9.0, -5.0, 0.5)),
        ("behind", at(0.0, 0.0, 5.0, 0.5)),
        ("too far", at(0.0, 0.0, -60.0, 0.5)),
    ] {
        assert!(!super::in_view(&view, &corners), "{why}");
    }
}

fn register_flat_png(url: &str, rgb: [u8; 3]) {
    let image = image::RgbaImage::from_pixel(8, 8, image::Rgba([rgb[0], rgb[1], rgb[2], 255]));
    let mut bytes = Vec::new();
    image
        .write_to(
            &mut std::io::Cursor::new(&mut bytes),
            image::ImageFormat::Png,
        )
        .expect("png");
    orbital_canvas_paint::asset::register_asset(url, bytes.into(), Some("image/png"));
}

/// A plane whose picture stands as a glTF one does, v growing downwards.
fn lit_plane(material: Material, towards: [f32; 3]) -> Scene3D {
    let mut plane = geometry::plane(4.0, 4.0).unwrap();
    for uv in &mut plane.uvs {
        uv[1] = 1.0 - uv[1];
    }
    let mut s = scene(vec![instance(plane, Mat4::IDENTITY, material)]);
    s.lights.points = vec![PointLight {
        color: [1.0; 3],
        intensity: 60.0,
        position: towards,
        distance: 0.0,
        decay: 2.0,
        shadow: None,
    }];
    s
}

#[test]
fn a_normal_map_turns_the_light_towards_where_its_texels_point() {
    let Some(mut r) = renderer() else { return };
    // red leans along u, green against v
    let (right, up) = (
        "test://scene3d/normal-right.png",
        "test://scene3d/normal-up.png",
    );
    register_flat_png(right, [218, 128, 218]);
    register_flat_png(up, [128, 218, 218]);
    let leaning = |url: Option<&str>, scale: f32| Material {
        normal_map: url.map(|u| NormalMap {
            map: u.into(),
            scale,
        }),
        ..Material::default()
    };
    let mut at = |material: Material, light: [f32; 3]| {
        luma(pixel(
            &draw(&mut r, &lit_plane(material, light)),
            SIZE / 2,
            SIZE / 2,
        ))
    };
    let (east, west, north, south) = (
        [5.0, 0.0, 5.0],
        [-5.0, 0.0, 5.0],
        [0.0, 5.0, 5.0],
        [0.0, -5.0, 5.0],
    );
    let flat = at(leaning(None, 1.0), east);
    assert!(flat > 0 && flat < 700, "control: the plane is lit: {flat}");
    for (url, to, from) in [(right, east, west), (up, north, south)] {
        let flat = at(leaning(None, 1.0), to);
        let (toward, away) = (
            at(leaning(Some(url), 1.0), to),
            at(leaning(Some(url), 1.0), from),
        );
        assert!(
            toward > flat + 20 && away + 20 < flat,
            "{url}: toward {toward}, flat {flat}, away {away}"
        );
        let off = at(leaning(Some(url), 0.0), to);
        assert!(
            off.abs_diff(flat) <= 3,
            "{url} at scale 0: {off}, flat {flat}"
        );
    }
}

#[test]
fn a_surface_map_sets_how_rough_and_how_metallic_each_texel_is() {
    let Some(mut r) = renderer() else { return };
    let (smooth, rough, metal) = (
        "test://scene3d/surface-smooth.png",
        "test://scene3d/surface-rough.png",
        "test://scene3d/surface-metal.png",
    );
    register_flat_png(smooth, [0, 77, 0]);
    register_flat_png(rough, [0, 255, 0]);
    register_flat_png(metal, [0, 255, 255]);
    let mut at = |surface_map: Option<&str>, roughness: f32, metalness: f32| {
        let m = Material {
            color: [0.2; 3],
            roughness,
            metalness,
            surface_map: surface_map.map(Into::into),
            ..Material::default()
        };
        luma(pixel(
            &draw(&mut r, &lit_plane(m, [0.0, 0.0, 6.0])),
            SIZE / 2,
            SIZE / 2,
        ))
    };
    let same = |a: u32, b: u32| a.abs_diff(b) <= 3;
    let (rough_m, smooth_m) = (at(None, 1.0, 0.0), at(None, 77.0 / 255.0, 0.0));
    assert!(
        smooth_m > rough_m + 20,
        "control: a smooth plane mirrors the light: {smooth_m}, {rough_m}"
    );
    assert!(same(at(Some(smooth), 1.0, 0.0), smooth_m));
    assert!(same(at(Some(rough), 1.0, 0.0), rough_m));
    let (metal_m, coated) = (at(None, 1.0, 1.0), at(Some(metal), 1.0, 1.0));
    assert!(!same(metal_m, rough_m), "control: metal looks different");
    assert!(same(coated, metal_m));
    assert!(
        same(at(Some(rough), 1.0, 1.0), rough_m),
        "a texel without metal is none"
    );
}

/// Black left half, white right half.
fn register_split_png(url: &str) {
    let image = image::RgbaImage::from_fn(64, 64, |x, _| {
        let v = if x < 32 { 0 } else { 255 };
        image::Rgba([v, v, v, 255])
    });
    let mut bytes = Vec::new();
    image
        .write_to(
            &mut std::io::Cursor::new(&mut bytes),
            image::ImageFormat::Png,
        )
        .expect("png");
    orbital_canvas_paint::asset::register_asset(url, bytes.into(), Some("image/png"));
}

/// How often the middle of the middle row changes between dark and bright.
fn stripes(rgba: &[u8]) -> usize {
    // the columns a wall four units wide fills
    let row: Vec<bool> = (14..50)
        .map(|x| luma(pixel(rgba, x, SIZE / 2)) > 150)
        .collect();
    row.windows(2).filter(|w| w[0] != w[1]).count()
}

#[test]
fn a_tiled_picture_repeats_by_metres_whatever_the_size_of_the_mesh() {
    let Some(mut r) = renderer() else { return };
    let url = "test://scene3d/split.png";
    register_split_png(url);
    let wall = |tile: Option<f32>, wide: f32| {
        let material = Material {
            map: Some(url.into()),
            lay: tile.map(|tile| Lay { tile, vary: false }),
            ..Material::default()
        };
        let mut s = lit_plane(material, [0.0, 0.0, 9.0]);
        s.meshes[0].transform = Mat4::from_scale(glam::Vec3::new(wide, 1.0, 1.0)).to_cols_array();
        s
    };
    let mut count = |tile, wide| stripes(&draw(&mut r, &wall(tile, wide)));
    let (one, half) = (count(Some(1.0), 1.0), count(Some(0.5), 1.0));
    assert!(one >= 4, "a repeat every metre: {one} changes");
    assert!(
        half >= one * 2 - 2,
        "twice as many at half the size: {half}, {one}"
    );
    assert_eq!(
        count(Some(1.0), 2.0),
        one,
        "a mesh stretched to twice its width keeps the size of the repeat"
    );
    assert!(
        count(None, 1.0) <= 2,
        "control: without a size the picture spans the mesh once"
    );
}

#[test]
fn a_tiled_normal_map_leans_as_an_unwrapped_one_does() {
    let Some(mut r) = renderer() else { return };
    let (right, up) = (
        "test://scene3d/tiled-right.png",
        "test://scene3d/tiled-up.png",
    );
    register_flat_png(right, [218, 128, 218]);
    register_flat_png(up, [128, 218, 218]);
    let mut at = |url: &str, tile: Option<f32>, vary: bool, light: [f32; 3]| {
        let material = Material {
            normal_map: Some(NormalMap {
                map: url.into(),
                scale: 1.0,
            }),
            lay: tile.map(|tile| Lay { tile, vary }),
            ..Material::default()
        };
        luma(pixel(
            &draw(&mut r, &lit_plane(material, light)),
            SIZE / 2,
            SIZE / 2,
        ))
    };
    for (url, light) in [
        (right, [5.0, 0.0, 5.0]),
        (right, [-5.0, 0.0, 5.0]),
        (up, [0.0, 5.0, 5.0]),
        (up, [0.0, -5.0, 5.0]),
    ] {
        let (unwrapped, tiled) = (at(url, None, false, light), at(url, Some(0.7), false, light));
        assert!(
            unwrapped.abs_diff(tiled) <= 6,
            "{url} lit from {light:?}: {tiled}, unwrapped {unwrapped}"
        );
    }
}

#[test]
fn the_cracks_of_a_surface_map_dim_only_the_light_from_all_around() {
    let Some(mut r) = renderer() else { return };
    let cracked = "test://scene3d/cracked.png";
    register_flat_png(cracked, [0, 255, 0]);
    let mut at = |occlusion: f32, sun: bool| {
        let mut s = lit_plane(
            Material {
                surface_map: Some(cracked.into()),
                occlusion,
                ..Material::default()
            },
            [0.0, 0.0, 6.0],
        );
        if !sun {
            s.lights.points.clear();
            s.lights.ambient = Some(AmbientLight {
                color: [1.0; 3],
                intensity: 1.5,
            });
        }
        luma(pixel(&draw(&mut r, &s), SIZE / 2, SIZE / 2))
    };
    let (open, half, dark) = (at(0.0, false), at(0.5, false), at(1.0, false));
    assert!(open > half + 20 && half > dark + 20, "{open}, {half}, {dark}");
    assert!(
        at(0.0, true).abs_diff(at(1.0, true)) <= 2,
        "control: a lamp shines into a crack"
    );
}

#[test]
fn a_layer_over_a_material_covers_as_much_of_it_as_it_says() {
    let Some(mut r) = renderer() else { return };
    let mut share = |cover: f32, lies: bool| {
        let material = Material {
            color: [0.0, 0.0, 1.0],
            lay: Some(Lay {
                tile: 1.0,
                vary: false,
            }),
            over: Some(Over {
                map: None,
                normal_map: None,
                surface_map: None,
                color: [1.0, 0.0, 0.0],
                tile: 1.0,
                cover,
                patch: 0.6,
                lies,
            }),
            ..Material::default()
        };
        let rgba = draw(&mut r, &lit_plane(material, [0.0, 0.0, 9.0]));
        let red = (0..SIZE * SIZE)
            .filter(|i| {
                let p = pixel(&rgba, i % SIZE, i / SIZE);
                p[0] > p[2]
            })
            .count();
        red as f32 / (SIZE * SIZE) as f32
    };
    let (none, half, all) = (share(0.0, false), share(0.5, false), share(1.0, false));
    assert!(none == 0.0 && all > 0.3, "{none}, {all}");
    assert!(
        half > all * 0.25 && half < all * 0.75,
        "half of it lies under the layer: {half} of {all}"
    );
    assert_eq!(share(1.0, true), 0.0, "what lies does not stay on an upright wall");
}

#[test]
fn the_edge_of_a_layer_is_ragged_and_thins_out() {
    let Some(mut r) = renderer() else { return };
    let material = Material {
        color: [0.0, 0.0, 1.0],
        lay: Some(Lay {
            tile: 1.0,
            vary: false,
        }),
        over: Some(Over {
            map: None,
            normal_map: None,
            surface_map: None,
            color: [1.0, 0.0, 0.0],
            tile: 1.0,
            cover: 0.5,
            patch: 1.0,
            lies: false,
        }),
        ..Material::default()
    };
    let rgba = draw(&mut r, &lit_plane(material, [0.0, 0.0, 9.0]));
    let (mut covered, mut edges, mut thin) = (0, 0, 0);
    for y in 0..SIZE {
        for x in 1..SIZE {
            let (p, q) = (pixel(&rgba, x, y), pixel(&rgba, x - 1, y));
            if p[0].max(p[2]) < 20 {
                continue;
            }
            covered += 1;
            edges += usize::from((p[0] > p[2]) != (q[0] > q[2]));
            thin += usize::from(p[0].min(p[2]) > 40);
        }
    }
    assert!(
        edges * 16 > covered && thin * 5 > covered,
        "{edges} edges, {thin} thin of {covered}"
    );
}

#[test]
fn meshes_of_one_material_share_its_pictures_on_the_gpu() {
    let Some(mut r) = renderer() else { return };
    let map = "test://scene3d/shared-surface.png";
    register_flat_png(map, [128, 128, 255]);
    let material = |scale: f32| Material {
        normal_map: Some(NormalMap {
            map: map.into(),
            scale,
        }),
        lay: Some(Lay {
            tile: 1.0,
            vary: false,
        }),
        ..Material::default()
    };
    let ball = || geometry::sphere(0.3, 8, 6).unwrap();
    let s = scene(vec![
        instance(ball(), Mat4::IDENTITY, material(1.0)),
        instance(ball(), Mat4::from_translation([1.0, 0.0, 0.0].into()), material(1.0)),
        instance(ball(), Mat4::from_translation([0.0, 1.0, 0.0].into()), material(0.5)),
    ]);
    draw(&mut r, &s);
    draw(&mut r, &s);
    assert_eq!(r.made_picture_groups(), 1);
}

#[test]
fn a_picture_of_a_sky_lights_a_mirror_from_the_side_it_shows() {
    let Some(mut r) = renderer() else { return };
    let url = "test://scene3d/sky.png";
    // u 0.5 looks along +x, v 0 is up: green overhead, red to +x, blue to -x
    let image = image::RgbaImage::from_fn(256, 128, |x, y| {
        if y < 32 {
            image::Rgba([0, 255, 0, 255])
        } else if (64..192).contains(&x) {
            image::Rgba([255, 0, 0, 255])
        } else {
            image::Rgba([0, 0, 255, 255])
        }
    });
    let mut bytes = Vec::new();
    image
        .write_to(
            &mut std::io::Cursor::new(&mut bytes),
            image::ImageFormat::Png,
        )
        .expect("png");
    orbital_canvas_paint::asset::register_asset(url, bytes.into(), Some("image/png"));
    let ball = |turn: f32, strength: f32| Scene3D {
        environment: Some(EnvironmentKind::Picture {
            map: url.into(),
            strength,
            turn,
        }),
        ..scene(vec![instance(
            geometry::sphere(1.5, 32, 24).unwrap(),
            Mat4::IDENTITY,
            Material {
                metalness: 1.0,
                roughness: 0.1,
                ..Material::default()
            },
        )])
    };
    let lit = draw(&mut r, &ball(0.0, 1.0));
    let (right, left, top) = (
        pixel(&lit, SIZE * 5 / 8, SIZE / 2),
        pixel(&lit, SIZE * 3 / 8, SIZE / 2),
        pixel(&lit, SIZE / 2, SIZE * 5 / 16),
    );
    assert!(right[0] > right[2] + 40, "red from the right: {right:?}");
    assert!(left[2] > left[0] + 40, "blue from the left: {left:?}");
    assert!(top[1] > top[0].max(top[2]), "green from above: {top:?}");
    let turned = pixel(
        &draw(&mut r, &ball(std::f32::consts::PI, 1.0)),
        SIZE * 5 / 8,
        SIZE / 2,
    );
    assert!(
        turned[2] > turned[0] + 40,
        "half a turn swaps the sides: {turned:?}"
    );
    let dim = pixel(&draw(&mut r, &ball(0.0, 0.2)), SIZE * 5 / 8, SIZE / 2);
    assert!(dim[0] + 30 < right[0], "weaker: {dim:?}, {right:?}");
}

#[test]
fn a_corner_is_darker_than_the_open_wall_beside_it() {
    let Some(mut r) = renderer() else { return };
    let corner = |strength: Option<f32>| {
        let mut s = scene(vec![
            instance(
                geometry::plane(8.0, 8.0).unwrap(),
                Mat4::IDENTITY,
                Material::default(),
            ),
            instance(
                geometry::cuboid(1.0, 8.0, 1.0).unwrap(),
                Mat4::from_translation(glam::Vec3::new(1.0, 0.0, 0.5)),
                Material::default(),
            ),
        ]);
        s.lights.ambient = Some(AmbientLight {
            color: [1.0; 3],
            intensity: 1.5,
        });
        s.post = Some(PostSettings {
            occlusion: strength.map(|strength| OcclusionSettings {
                radius: 1.5,
                strength,
            }),
            ..PostSettings::default()
        });
        s
    };
    let wall = |rgba: &[u8]| {
        let row: Vec<u32> = (0..SIZE / 2 + 8)
            .map(|x| luma(pixel(rgba, x, SIZE / 2)))
            .collect();
        (row[4], *row.iter().min().unwrap())
    };
    let (open, darkest) = wall(&draw(&mut r, &corner(Some(1.0))));
    assert!(
        open > darkest + 60,
        "the foot of the pillar is darker: {darkest}, open wall {open}"
    );
    let (plain, same) = wall(&draw(&mut r, &corner(None)));
    assert!(plain.abs_diff(same) <= 3, "control: without it all is even");
    assert!(plain.abs_diff(open) <= 12, "the open wall keeps its light");
}

/// A lit floor at y = -1 under the camera of [`scene`], with a red lit wall behind it.
fn floor_and_wall(mirrors: f32) -> Scene3D {
    let mut s = scene(vec![
        instance(
            geometry::cuboid(20.0, 0.2, 20.0).unwrap(),
            Mat4::from_translation(glam::Vec3::new(0.0, -1.1, 0.0)),
            Material {
                color: [0.02; 3],
                roughness: 0.0,
                mirrors,
                ..Material::default()
            },
        ),
        instance(
            geometry::cuboid(20.0, 6.0, 0.2).unwrap(),
            Mat4::from_translation(glam::Vec3::new(0.0, 1.0, -3.0)),
            Material {
                kind: MaterialKind::Basic,
                color: [1.0, 0.0, 0.0],
                ..Material::default()
            },
        ),
    ]);
    s.camera.eye = [0.0, 0.2, 8.0];
    s
}

#[test]
fn a_wet_floor_mirrors_the_wall_behind_it() {
    let Some(mut r) = renderer() else { return };
    let red = |r: &mut Renderer3D, mirrors: f32| {
        let rgba = draw(r, &floor_and_wall(mirrors));
        pixel(&rgba, SIZE / 2, SIZE * 5 / 8)
    };
    let (dry, wet) = (red(&mut r, 0.0), red(&mut r, 1.0));
    assert!(dry[0] < 40, "control: a dry floor shows no wall: {dry:?}");
    assert!(
        wet[0] > dry[0] + 60 && wet[0] > 2 * wet[1],
        "a wet one does: {wet:?}"
    );
}

#[test]
fn haze_lies_low_and_grows_with_the_distance() {
    use orbital_canvas_base::scene3d::model::AirSettings;
    let Some(mut r) = renderer() else { return };
    let mut s = floor_and_wall(0.0);
    s.meshes[1].material.color = [0.0; 3];
    let clear = draw(&mut r, &s);
    s.post = Some(PostSettings {
        air: Some(AirSettings {
            color: [0.5; 3],
            dense: 0.08,
            base: -1.0,
            height: 0.8,
            shafts: 0.0,
            reach: 100.0,
        }),
        ..PostSettings::default()
    });
    let hazy = draw(&mut r, &s);
    let gain = |x: u32, y: u32| {
        luma(pixel(&hazy, x, y)) as i32 - luma(pixel(&clear, x, y)) as i32
    };
    let (low, high) = (gain(SIZE / 2, SIZE * 9 / 16), gain(SIZE / 2, SIZE / 8));
    let near = gain(SIZE / 2, SIZE - 2);
    assert!(low > high + 25, "low {low} high {high}");
    assert!(low > near + 25, "far {low} near {near}");
}

#[test]
fn a_lens_blurs_the_haze_together_with_what_lies_behind_it() {
    use orbital_canvas_base::scene3d::model::{AirSettings, FocusSettings};
    let Some(mut r) = renderer() else { return };
    let mut s = floor_and_wall(0.0);
    let haze = PostSettings {
        air: Some(AirSettings {
            color: [0.5; 3],
            dense: 0.08,
            base: -1.0,
            height: 0.8,
            shafts: 0.0,
            reach: 100.0,
        }),
        ..PostSettings::default()
    };
    let mut seen = |post: PostSettings| {
        s.post = Some(post);
        draw(&mut r, &s)
    };
    let clear = seen(PostSettings::default());
    let hazy = seen(haze);
    let soft = seen(PostSettings {
        focus: Some(FocusSettings { at: 1.0, range: 0.1, blur: 30.0 }),
        ..haze
    });
    let at = |rgba: &[u8]| luma(pixel(rgba, SIZE / 2, SIZE / 4)) as i32;
    assert!(at(&hazy) > at(&clear) + 8, "control: {} over {}", at(&hazy), at(&clear));
    assert!(
        (at(&soft) - at(&hazy)).abs() <= 6,
        "far from an edge the unsharp wall keeps its haze: {} for {}",
        at(&soft),
        at(&hazy)
    );
}

#[test]
fn a_grade_and_a_lens_change_only_what_they_name() {
    use orbital_canvas_base::scene3d::model::{FocusSettings, GradeSettings};
    let Some(mut r) = renderer() else { return };
    let mut s = floor_and_wall(0.0);
    let grade = GradeSettings {
        exposure: 1.0,
        contrast: 1.0,
        saturation: 1.0,
        shade: [1.0; 3],
        light: [1.0; 3],
    };
    let seen = |r: &mut Renderer3D, s: &mut Scene3D, post: PostSettings| {
        s.post = Some(post);
        draw(r, s)
    };
    let neutral = seen(&mut r, &mut s, PostSettings { grade: Some(grade), ..Default::default() });
    let grey = seen(
        &mut r,
        &mut s,
        PostSettings { grade: Some(GradeSettings { saturation: 0.0, ..grade }), ..Default::default() },
    );
    let (red, faded) = (pixel(&neutral, SIZE / 2, SIZE / 4), pixel(&grey, SIZE / 2, SIZE / 4));
    assert!(red[0] > 250 && red[1] < 5, "a neutral grade keeps the wall: {red:?}");
    assert!(faded[0].abs_diff(faded[1]) < 3, "no saturation is grey: {faded:?}");

    // the wall's lower edge, sharp in focus and soft out of it
    let edge = |rgba: &[u8]| {
        (0..SIZE).filter(|&y| (12..240).contains(&pixel(rgba, SIZE / 2, y)[0])).count()
    };
    let lens = |at: f32| PostSettings {
        focus: Some(FocusSettings { at, range: 1.5, blur: 60.0 }),
        ..Default::default()
    };
    let (sharp, soft) = (edge(&seen(&mut r, &mut s, lens(11.0))), edge(&seen(&mut r, &mut s, lens(2.0))));
    assert!(soft > sharp + 2, "sharp {sharp} soft {soft}");
}

#[test]
fn ink_draws_a_line_where_a_shape_ends_and_none_across_a_flat_floor() {
    use orbital_canvas_base::scene3d::model::InkSettings;
    let Some(mut r) = renderer() else { return };
    let mut s = floor_and_wall(0.0);
    s.meshes[0].material.color = [1.0; 3];
    let ink = InkSettings { color: [0.0, 0.0, 1.0], width: 12.0, detail: 0.0, paint: 0.0, tones: 0.0, hatch: 0.0 };
    let mut seen = |ink: Option<InkSettings>| {
        s.post = Some(PostSettings { ink, ..Default::default() });
        draw(&mut r, &s)
    };
    let (plain, inked) = (seen(None), seen(Some(ink)));
    let changed = |y: u32| pixel(&plain, SIZE / 2, y) != pixel(&inked, SIZE / 2, y);
    let lines = (0..SIZE).filter(|&y| changed(y)).count() as u32;
    // the wall has two edges, and the thinnest line is three rows of the half-size depth
    assert!((1..=2 * 6).contains(&lines), "a line, not a wash: {lines} of {SIZE} rows");
    assert!(!changed(SIZE - 2) && !changed(SIZE / 4), "flat floor and wall stay as they are");
    // the depth is read from a picture half as large: the line still lies on the edge it marks
    let edge = |y: u32| y + 1 < SIZE && luma(pixel(&plain, SIZE / 2, y)).abs_diff(luma(pixel(&plain, SIZE / 2, y + 1))) > 8;
    for y in (0..SIZE).filter(|&y| changed(y)) {
        assert!((y.saturating_sub(4)..=y + 4).any(edge), "row {y} has a line and no edge near it");
    }
}

#[test]
fn ink_draws_the_picture_the_way_the_program_says() {
    use orbital_canvas_base::scene3d::model::InkSettings;
    let Some(mut r) = renderer() else { return };
    let mut s = floor_and_wall(0.0);
    let ink = InkSettings { color: [0.0, 0.0, 1.0], width: 12.0, detail: 0.0, paint: 0.0, tones: 0.0, hatch: 0.0 };
    s.post = Some(PostSettings { ink: Some(ink), ..Default::default() });
    let mut middle = |wgsl: Option<&str>| {
        s.drawing = wgsl.map(Into::into);
        pixel(&draw(&mut r, &s), SIZE / 2, SIZE / 4)
    };
    let own = "fn draw(at: vec2<f32>) -> vec4<f32> { return vec4<f32>(seen_at(at).brg, 1.0); }";
    let (before, turned, after) = (middle(None), middle(Some(own)), middle(None));
    assert!(before[0] > 100 && before[1] < 40, "control: the wall is red: {before:?}");
    assert!(turned[1] > 100 && turned[0] < 40, "its colours are turned: {turned:?}");
    assert_eq!(before, after, "and stay as they are without it");
}

/// A wall seen from the front, a lamp before it at `lamp`, and a small block between the lamp and the wall's middle.
fn wall_behind_a_block(lamp: [f32; 3], casts: bool) -> Scene3D {
    let mut wall = instance(
        geometry::plane(12.0, 12.0).unwrap(),
        Mat4::IDENTITY,
        Material::default(),
    );
    wall.receive_shadow = true;
    let mut block = instance(
        geometry::cuboid(0.4, 0.4, 0.4).unwrap(),
        Mat4::from_translation(Vec3::from(lamp) * 0.5),
        Material::default(),
    );
    block.cast_shadow = true;
    let mut s = scene(vec![wall, block]);
    s.shadows = true;
    s.lights.points = vec![PointLight {
        color: [1.0; 3],
        intensity: 40.0,
        position: lamp,
        distance: 0.0,
        decay: 2.0,
        shadow: casts.then_some(PointShadow {
            map_size: 256,
            light_size: 0.0,
            bias: 0.02,
            near: 0.05,
            far: 30.0,
        }),
    }];
    s
}

#[test]
fn a_lamp_with_shadows_leaves_the_wall_behind_a_block_dark() {
    let Some(mut r) = renderer() else { return };
    // beside the camera's line, so that the shadow falls next to the block that throws it
    let lamp = [3.0, 0.0, 3.0];
    let (with, without) = (
        draw(&mut r, &wall_behind_a_block(lamp, true)),
        draw(&mut r, &wall_behind_a_block(lamp, false)),
    );
    let middle = (SIZE / 2, SIZE / 2);
    assert!(luma(pixel(&with, middle.0, middle.1)) < 10, "{:?}", pixel(&with, middle.0, middle.1));
    assert!(luma(pixel(&without, middle.0, middle.1)) > 100);
    let open = (SIZE / 2, SIZE / 8);
    assert_eq!(pixel(&with, open.0, open.1), pixel(&without, open.0, open.1), "the open wall is lit as before");
}

#[test]
fn a_lamp_throws_its_shadows_in_each_of_the_six_directions() {
    let Some(mut r) = renderer() else { return };
    for way in [Vec3::X, Vec3::NEG_X, Vec3::Y, Vec3::NEG_Y, Vec3::Z, Vec3::NEG_Z] {
        let turn = Mat4::from_quat(glam::Quat::from_rotation_arc(Vec3::NEG_Z, way));
        let mut s = wall_behind_a_block([0.6, 0.4, 3.0], true);
        for mesh in &mut s.meshes {
            mesh.transform = (turn * Mat4::from_cols_array(&mesh.transform)).to_cols_array();
        }
        let turned = |p: [f32; 3]| turn.transform_point3(Vec3::from(p)).to_array();
        s.lights.points[0].position = turned(s.lights.points[0].position);
        // from the side, past the block
        s.camera.eye = turned([-4.0, 0.0, 7.0]);
        s.camera.up = turn.transform_vector3(Vec3::Y).to_array();
        let dark = luma(pixel(&draw(&mut r, &s), SIZE / 2, SIZE / 2));
        s.lights.points[0].shadow = None;
        let lit = luma(pixel(&draw(&mut r, &s), SIZE / 2, SIZE / 2));
        assert!(dark < 10 && lit > 100, "{way}: {dark} with shadows, {lit} without");
    }
}

#[test]
fn skin_takes_the_light_round_its_edge_red_the_furthest() {
    let Some(mut r) = renderer() else { return };
    let mut ball = |skin: f32| {
        let mut s = scene(vec![instance(
            geometry::sphere(2.0, 64, 48).unwrap(),
            Mat4::IDENTITY,
            Material { skin, ..Material::default() },
        )]);
        s.lights.points = vec![PointLight {
            color: [1.0; 3],
            intensity: 400.0,
            position: [10.0, 0.0, 0.0],
            distance: 0.0,
            decay: 2.0,
            shadow: None,
        }];
        // just past where the ball turns away from the light, which reaches this side only up to there
        pixel(&draw(&mut r, &s), SIZE / 2 + SIZE / 32, SIZE / 2)
    };
    let (hard, soft) = (ball(0.0), ball(1.0));
    assert_eq!(luma(hard), 0, "without skin that side is dark: {hard:?}");
    assert!(soft[0] > 20 && soft[0] > soft[2] + 10, "{soft:?}");
}

#[test]
fn a_thin_ear_glows_red_with_the_light_behind_it_and_a_thick_head_does_not() {
    let Some(mut r) = renderer() else { return };
    let mut seen = |thick: f32, skin: f32| {
        let mut slab = instance(
            geometry::cuboid(4.0, 4.0, thick).unwrap(),
            Mat4::IDENTITY,
            Material { skin, ..Material::default() },
        );
        slab.cast_shadow = true;
        slab.receive_shadow = true;
        let mut s = scene(vec![slab]);
        s.shadows = true;
        s.lights.points = vec![PointLight {
            color: [1.0; 3],
            intensity: 60.0,
            position: [0.0, 0.0, -3.0],
            distance: 0.0,
            decay: 2.0,
            shadow: Some(PointShadow { map_size: 512, light_size: 0.0, bias: 0.02, near: 0.05, far: 30.0 }),
        }];
        pixel(&draw(&mut r, &s), SIZE / 2, SIZE / 2)
    };
    let ear = seen(0.1, 0.2);
    assert!(ear[0] > 60 && ear[0] > ear[2] + 30, "{ear:?}");
    assert!(luma(seen(1.5, 0.2)) < 6, "the light does not get through");
    assert!(luma(seen(0.1, 0.0)) < 6, "what is not skin lets none through");
}

#[test]
fn a_wide_lamp_softens_a_shadow_away_from_what_throws_it() {
    let Some(mut r) = renderer() else { return };
    // how many pixels along the middle row are neither lit nor dark
    let mut edge = |size: f32| {
        let mut s = wall_behind_a_block([3.0, 0.0, 3.0], true);
        s.lights.points[0].shadow.as_mut().unwrap().light_size = size;
        let picture = draw(&mut r, &s);
        let lit = luma(pixel(&picture, SIZE / 2, SIZE / 8));
        assert!(luma(pixel(&picture, SIZE / 2, SIZE / 2)) < lit / 4, "its middle stays dark");
        (0..SIZE / 2)
            .filter(|y| (lit / 6..lit * 4 / 5).contains(&luma(pixel(&picture, SIZE / 2, *y))))
            .count()
    };
    // halfway to the wall, the block's shadow gets an edge as wide as the lamp: five pixels here
    let (sharp, soft) = (edge(0.0), edge(0.5));
    assert!(soft >= sharp + 2, "{sharp} pixels of edge from a point, {soft} from a wide lamp");
}

#[test]
fn hair_shines_across_its_strands_and_lets_light_through() {
    let Some(mut r) = renderer() else { return };
    // strands run up the wall, along v
    let mut wall = |hair: f32, intensity: f32, lamp: [f32; 3]| {
        let mut s = scene(vec![instance(
            geometry::plane(6.0, 6.0).unwrap(),
            Mat4::IDENTITY,
            Material { hair, color: [0.1, 0.03, 0.01], roughness: 0.5, ..Material::default() },
        )]);
        s.lights.points = vec![PointLight {
            color: [1.0; 3],
            intensity,
            position: lamp,
            distance: 0.0,
            decay: 2.0,
            shadow: None,
        }];
        pixel(&draw(&mut r, &s), SIZE / 2, SIZE / 2)
    };
    let (beside, above, behind) = ([4.0, 0.0, 4.0], [0.0, 4.0, 4.0], [0.0, 0.0, -4.0]);
    let plain = (luma(wall(0.0, 200.0, beside)), luma(wall(0.0, 200.0, above)));
    assert!(plain.0.abs_diff(plain.1) * 10 < plain.0, "a plain wall is lit alike from both: {plain:?}");
    let shine = (luma(wall(0.3, 200.0, beside)), luma(wall(0.3, 200.0, above)));
    assert!(shine.0 * 2 > shine.1 * 3, "{shine:?}");
    let through = wall(0.3, 4.0, behind);
    assert!(through[0] > 20 && through[0] > through[2] + 10, "{through:?}");
    assert_eq!(luma(wall(0.0, 200.0, behind)), 0, "what is not hair lets none through");
}

#[test]
fn dark_hair_keeps_the_colour_of_its_picture() {
    let Some(mut r) = renderer() else { return };
    // lit from beside the camera and far off the shine, by a lamp that shows a plain wall in the middle of its range
    let mut wall = |hair: f32| {
        let mut s = scene(vec![instance(
            geometry::plane(6.0, 6.0).unwrap(),
            Mat4::IDENTITY,
            Material { hair, color: [0.1, 0.03, 0.01], roughness: 1.0, ..Material::default() },
        )]);
        s.lights.points = vec![PointLight {
            color: [1.0; 3],
            intensity: 200.0,
            position: [0.0, 4.0, 3.0],
            distance: 0.0,
            decay: 2.0,
            shadow: None,
        }];
        pixel(&draw(&mut r, &s), SIZE / 2, SIZE / 2)
    };
    let (plain, hair) = (wall(0.0), wall(0.3));
    assert!(luma(hair) <= luma(plain) + 12, "hair is not brighter than its picture: {hair:?} beside {plain:?}");
    let red = |c: [u8; 4]| i32::from(c[0]) * 10 / i32::from(c[2]).max(1);
    assert!(red(hair) * 3 >= red(plain) * 2, "hair keeps its hue: {hair:?} beside {plain:?}");
}

#[test]
fn a_fold_across_a_lock_of_hair_does_not_show_in_its_shine() {
    let Some(mut r) = renderer() else { return };
    // two leaves bent back from a fold across the middle, lit as one round lock by the normals they share
    let mut lock = orbital_canvas_base::scene3d::model::MeshData {
        positions: Vec::new(),
        normals: Vec::new(),
        uvs: Vec::new(),
        indices: vec![0, 2, 1, 1, 2, 3, 2, 4, 3, 3, 4, 5],
    };
    for (y, z, up, v) in [(2.0, -1.0, 0.6, 0.0), (0.0, 0.0, 0.0, 0.5), (-2.0, -1.0, -0.6, 1.0)] {
        for (x, u) in [(-2.0, 0.0), (2.0, 1.0)] {
            lock.positions.push([x, y, z]);
            lock.normals.push([0.0, up, 0.8]);
            lock.uvs.push([u, v]);
        }
    }
    lock.normals[2] = [0.0, 0.0, 1.0];
    lock.normals[3] = [0.0, 0.0, 1.0];
    let mut s = scene(vec![instance(
        lock,
        Mat4::IDENTITY,
        Material { hair: 0.3, color: [0.1, 0.03, 0.01], ..Material::default() },
    )]);
    s.lights.points = vec![PointLight {
        color: [1.0; 3],
        intensity: 200.0,
        position: [0.0, 3.0, 5.0],
        distance: 0.0,
        decay: 2.0,
        shadow: None,
    }];
    let seen = draw(&mut r, &s);
    let row = |y: u32| i64::from(luma(pixel(&seen, SIZE / 2, y)));
    let mid = SIZE / 2;
    // the light falls off along the lock by itself: over the fold no faster than on either side of it
    let (over, beside) = ((row(mid - 2) - row(mid + 2)).abs(), (row(mid - 6) - row(mid - 2)).abs().max((row(mid + 2) - row(mid + 6)).abs()));
    let column: Vec<i64> = (mid - 8..mid + 8).map(row).collect();
    assert!(row(mid - 2) > 60, "the lock is lit: {column:?}");
    assert!(over * 2 < beside * 3, "the fold shows, {over} over it and {beside} beside: {column:?}");
}

#[test]
fn a_picture_leans_strands_of_hair_along_themselves_and_moves_their_shine() {
    let Some(mut r) = renderer() else { return };
    // the lamp stands 45 degrees above: strands leant up by half of that throw its shine at the camera
    let mut wall = |lean: Option<f32>| {
        let normal_map = lean.map(|up| {
            let map = format!("test://scene3d/strands-lean-{up}.png");
            register_flat_png(&map, [0.0, up.to_radians().sin(), up.to_radians().cos()].map(|c| (c * 127.5 + 127.5).round() as u8));
            NormalMap { map, scale: 1.0 }
        });
        let s = lit_plane(Material { hair: 0.3, color: [0.1, 0.03, 0.01], normal_map, ..Material::default() }, [0.0, 4.0, 4.0]);
        i64::from(luma(pixel(&draw(&mut r, &s), SIZE / 2, SIZE / 2)))
    };
    let (none, flat, up, down) = (wall(None), wall(Some(0.0)), wall(Some(22.5)), wall(Some(-22.5)));
    assert!((none - flat).abs() <= 3, "a flat picture changes nothing: {none} {flat}");
    assert!(up * 2 > flat * 3 && flat > down, "up {up}, flat {flat}, down {down}");
}

#[test]
fn a_cutout_leaves_out_its_picture_and_its_shadow_where_the_cover_is_thin() {
    let Some(mut r) = renderer() else { return };
    let url = "test://scene3d/strands.png";
    // the left half covers nothing, the right half everything
    let strands = image::RgbaImage::from_fn(8, 8, |x, _| image::Rgba([255, 255, 255, if x < 4 { 0 } else { 255 }]));
    let mut bytes = Vec::new();
    strands.write_to(&mut std::io::Cursor::new(&mut bytes), image::ImageFormat::Png).expect("png");
    orbital_canvas_paint::asset::register_asset(url, bytes.into(), Some("image/png"));
    let mut seen = |alpha_test: f32| {
        let mut card = instance(
            geometry::plane(2.0, 2.0).unwrap(),
            Mat4::from_translation(Vec3::new(0.0, 0.0, 1.0)),
            Material { map: Some(url.into()), alpha_test, color: [1.0, 0.0, 0.0], ..Material::default() },
        );
        card.cast_shadow = true;
        let mut wall = instance(geometry::plane(8.0, 8.0).unwrap(), Mat4::IDENTITY, Material::default());
        wall.receive_shadow = true;
        let mut s = wall_behind_a_block([0.0, 0.0, 6.0], true);
        s.meshes = vec![wall, card];
        draw(&mut r, &s)
    };
    let (left, right) = ((SIZE / 2 - SIZE / 16, SIZE / 2), (SIZE / 2 + SIZE / 16, SIZE / 2));
    // the card shines a little white, the wall is white all over
    let red = |p: [u8; 4]| p[0] > 40 && u32::from(p[1]) * 4 < u32::from(p[0]);
    let whole = seen(0.0);
    let both = [pixel(&whole, left.0, left.1), pixel(&whole, right.0, right.1)];
    assert!(both.into_iter().all(red), "control: nothing is cut out: {both:?}");
    let cut = seen(0.5);
    let (wall, strand) = (pixel(&cut, left.0, left.1), pixel(&cut, right.0, right.1));
    assert!(red(strand), "{strand:?}");
    assert!(wall[1] > 40 && !red(wall), "through the thin half the wall shows, lit: {wall:?}");
}

#[test]
fn a_steady_picture_calms_bars_finer_than_a_pixel() {
    let Some(mut r) = renderer() else { return };
    // how much the picture changes from one to the next while the bars move by a twentieth of a pixel
    let mut flicker = |steady: Option<f32>| {
        let mut before: Option<Vec<u8>> = None;
        let mut changed = 0;
        for i in 0..24 {
            let bars = (0..40).map(|b| {
                let x = (b as f32 - 20.0) * 0.17 + i as f32 * 0.005;
                instance(
                    geometry::plane(0.02, 5.0).unwrap(),
                    Mat4::from_translation(Vec3::new(x, 0.0, 0.0)),
                    Material { kind: MaterialKind::Basic, ..Material::default() },
                )
            });
            let mut s = scene(bars.collect());
            s.post = Some(PostSettings { steady, ..PostSettings::default() });
            let picture = draw(&mut r, &s);
            // the first pictures are still settling
            if let Some(b) = before.filter(|_| i > 12) {
                changed += (0..SIZE).map(|x| luma(pixel(&b, x, SIZE / 2)).abs_diff(luma(pixel(&picture, x, SIZE / 2)))).sum::<u32>();
            }
            before = Some(picture);
        }
        changed
    };
    let (alone, steady) = (flicker(None), flicker(Some(0.9)));
    assert!(alone > 0 && steady * 2 < alone, "alone {alone} steady {steady}");
}

#[test]
fn a_steady_picture_keeps_no_trail_and_follows_the_camera() {
    let Some(mut r) = renderer() else { return };
    let ball = |x: f32| {
        let mut s = scene(vec![instance(
            geometry::sphere(0.8, 32, 16).unwrap(),
            Mat4::from_translation(Vec3::new(x, 0.0, 0.0)),
            Material { kind: MaterialKind::Basic, ..Material::default() },
        )]);
        s.post = Some(PostSettings { steady: Some(0.9), ..PostSettings::default() });
        s
    };
    let left = (SIZE / 5, SIZE / 2);
    for _ in 0..8 {
        draw(&mut r, &ball(-2.0));
    }
    assert!(luma(pixel(&draw(&mut r, &ball(-2.0)), left.0, left.1)) > 700, "a ball that stays is there");
    assert!(luma(pixel(&draw(&mut r, &ball(2.0)), left.0, left.1)) < 20, "one that left is gone at once");
    // two scenes drawn in turn, each with its own past
    for _ in 0..8 {
        for (place, x) in [("one", -2.0), ("two", 2.0)] {
            r.show_at(place);
            last_of(&mut r, &ball(x), left, x < 0.0);
        }
    }
    r.show_at("");
    // the camera slides past a ball: its picture stays as sharp as one drawn alone
    let slid = |steady: bool, x: f32| {
        let mut s = ball(0.0);
        s.camera.eye[0] = x;
        s.camera.target[0] = x;
        if !steady {
            s.post = None;
        }
        s
    };
    let mut last = Vec::new();
    for i in 0..16 {
        last = draw(&mut r, &slid(true, i as f32 * 0.05));
    }
    let alone = draw(&mut r, &slid(false, 0.75));
    let off: u32 = (0..SIZE).map(|x| luma(pixel(&last, x, SIZE / 2)).abs_diff(luma(pixel(&alone, x, SIZE / 2)))).sum();
    assert!(off < 2 * 765, "{off}");
}

/// Draws `s` and checks whether something bright stands at `at`.
fn last_of(r: &mut Renderer3D, s: &Scene3D, at: (u32, u32), bright: bool) {
    let seen = luma(pixel(&draw(r, s), at.0, at.1));
    assert!(if bright { seen > 700 } else { seen < 5 }, "{seen}");
}

#[test]
fn a_red_wall_throws_red_light_on_what_no_lamp_reaches() {
    let Some(mut r) = renderer() else { return };
    // the lamp shines past the box at the wall; the side of the box towards the camera lies in the dark
    let room = |red: bool, bounce: Option<[u32; 3]>| {
        let mut s = scene(vec![
            instance(geometry::cuboid(1.5, 1.5, 1.0).unwrap(), Mat4::IDENTITY, Material::default()),
            instance(
                geometry::plane(8.0, 8.0).unwrap(),
                Mat4::from_translation(Vec3::new(-3.0, 0.0, 1.0)) * Mat4::from_rotation_y(std::f32::consts::FRAC_PI_2),
                Material { color: if red { [0.8, 0.02, 0.02] } else { [0.0; 3] }, ..Material::default() },
            ),
        ]);
        s.lights.points = vec![PointLight {
            color: [1.0; 3],
            intensity: 80.0,
            position: [3.0, 0.0, 0.0],
            distance: 0.0,
            decay: 2.0,
            shadow: None,
        }];
        s.lights.bounce = bounce.map(|points| Bounce { low: [-2.0; 3], high: [2.0; 3], points });
        s
    };
    let middle = |r: &mut Renderer3D, s: &Scene3D| pixel(&draw(r, s), SIZE / 2, SIZE / 2);
    assert_eq!(luma(middle(&mut r, &room(true, None))), 0, "without it that side is black");
    let lit = middle(&mut r, &room(true, Some([3, 3, 3])));
    assert!(lit[0] > 25 && lit[0] > lit[1] + 15, "{lit:?}");
    // the wall turns black: the points look again one a picture, and the red goes
    let mut last = lit;
    for _ in 0..27 {
        last = middle(&mut r, &room(false, Some([3, 3, 3])));
    }
    assert!(last[0] < lit[0] / 3, "{lit:?} then {last:?}");
}
