use super::*;
use serde_json::json;

const TOL: f32 = 1e-4;

fn close(actual: [f32; 3], expected: [f32; 3]) {
    for i in 0..3 {
        assert!(
            (actual[i] - expected[i]).abs() < TOL,
            "{actual:?} != {expected:?}"
        );
    }
}

fn scene(props: Value) -> Result<Scene3D, CanvasSceneError> {
    let mut canvas = json!({"type": "canvas", "mode": "3d", "showGrid": false});
    for (key, value) in props.as_object().unwrap() {
        canvas[key] = value.clone();
    }
    scene_from_canvas_node(&canvas, 800.0, 600.0)
}

fn scene_at(props: Value, elapsed_ms: f64) -> Result<Scene3D, CanvasSceneError> {
    let mut canvas = json!({"type": "canvas", "mode": "3d", "showGrid": false});
    for (key, value) in props.as_object().unwrap() {
        canvas[key] = value.clone();
    }
    scene_from_canvas_node_at(&canvas, 800.0, 600.0, &SceneTheme::default(), elapsed_ms)
}

#[test]
fn a_grid_tone_with_alpha_draws_and_keeps_its_alpha() {
    let mut theme = SceneTheme::default();
    theme
        .tones
        .insert("grid".into(), "rgba(30,34,53,0.10)".into());
    theme.tones.insert("axis".into(), "#ffffff".into());
    let node = json!({"type": "canvas", "mode": "3d"});
    let grid = scene_from_canvas_node_themed(&node, 800.0, 600.0, &theme)
        .unwrap()
        .grid
        .unwrap();
    let alpha = |color: &[f32]| color.get(3).copied().unwrap();
    assert!((alpha(&grid.cell_color) - 0.10).abs() < 0.01);
    assert!((alpha(&grid.section_color) - 1.0).abs() < TOL);
}

fn message(result: Result<Scene3D, CanvasSceneError>) -> String {
    match result {
        Err(CanvasSceneError::Unsupported3DContract(m)) => m,
        other => panic!("expected an unsupported-contract error, got {other:?}"),
    }
}

fn two_meshes_camera(camera: Value) -> Camera {
    scene(json!({
        "camera": camera,
        "drawables": [
            {"type": "draw-mesh", "position": {"x": 0, "y": 0}},
            {"type": "draw-mesh", "position": {"x": 6, "y": 2}}
        ]
    }))
    .unwrap()
    .camera
}

#[test]
fn camera_framing_matches_each_three_host_mode() {
    let target = [3.0, 0.0, 1.0];
    for (mode, eye) in [
        ("isometric", [9.0, 4.8, 7.0]),
        ("perspective", [9.0, 6.0, 7.0]),
        ("top-down", [3.0, 12.0, 3.1]),
        ("front", [3.0, 1.92, 7.9]),
    ] {
        let camera = two_meshes_camera(json!({"mode": mode}));
        close(camera.eye, eye);
        close(camera.target, target);
        assert_eq!(camera.up, [0.0, 1.0, 0.0]);
        assert_eq!(
            camera.projection,
            Projection::Perspective {
                fov_y_degrees: 45.0
            }
        );
        assert_eq!((camera.near, camera.far), (0.1, 1000.0));
    }
    let follow = two_meshes_camera(json!({"mode": "follow"}));
    close(follow.eye, [3.0, 12.0, 15.0]);
    close(follow.target, target);
    let chase = two_meshes_camera(json!({"mode": "chase", "fov": 60}));
    close(chase.eye, [3.0, 4.0, -6.0]);
    assert_eq!(
        chase.projection,
        Projection::Perspective {
            fov_y_degrees: 60.0
        }
    );
    let tracked =
        two_meshes_camera(json!({"mode": "follow", "target": {"x": 2, "y": 1, "z": 0.5}}));
    close(tracked.eye, [2.0, 12.5, 15.0]);
    close(tracked.target, [2.0, 0.5, 1.0]);
    let orbited = two_meshes_camera(
        json!({"mode": "perspective", "zoom": 2, "azimuth": std::f64::consts::FRAC_PI_2}),
    );
    close(orbited.eye, [0.0, 3.0, 4.0]);
}

fn camera_error(camera: Value) -> String {
    message(scene(json!({"camera": camera, "drawables": []})))
}

#[test]
fn camera_projection_orthographic_spans_its_declared_height_and_control_perspective_keeps_its_fov() {
    let pose = json!({"x": 9, "y": 9, "z": 9});
    let flat = two_meshes_camera(json!({"pos": pose, "projection": "orthographic", "height": 8}));
    assert_eq!(flat.projection, Projection::Orthographic { height: 8.0 });
    let lens = two_meshes_camera(json!({"pos": pose, "projection": "perspective", "fov": 30}));
    assert_eq!(
        lens.projection,
        Projection::Perspective {
            fov_y_degrees: 30.0
        }
    );
    close(flat.eye, lens.eye);
}

#[test]
fn camera_projection_height_is_in_scene_units_like_a_position() {
    let camera = scene(json!({
        "pixelsPerUnit": 32,
        "camera": {"projection": "orthographic", "height": 256},
        "drawables": [{"type": "draw-mesh", "position": {"x": 320, "y": 0}}]
    }))
    .unwrap()
    .camera;
    assert_eq!(camera.projection, Projection::Orthographic { height: 8.0 });
}

#[test]
fn camera_projection_refuses_a_missing_or_stray_height_and_an_unknown_name() {
    for (camera, path) in [
        (json!({"projection": "orthographic"}), "canvas.camera.height"),
        (json!({"projection": "orthographic", "height": 0}), "canvas.camera.height"),
        (json!({"height": 8}), "canvas.camera.height"),
        (json!({"projection": "orthographic", "height": 8, "fov": 40}), "canvas.camera.fov"),
        (json!({"projection": "fisheye"}), "canvas.camera.projection"),
    ] {
        let error = camera_error(camera.clone());
        assert!(error.contains(path), "{camera}: {error}");
    }
}

#[test]
fn camera_roll_leans_the_view_to_the_right_and_control_no_roll_stays_upright() {
    let front = |roll: f64| {
        two_meshes_camera(json!({"pos": {"x": 3, "y": 9, "z": 0}, "target": {"x": 3, "y": 1, "z": 0}, "roll": roll}))
    };
    close(front(std::f64::consts::FRAC_PI_2).up, [1.0, 0.0, 0.0]);
    close(front(0.0).up, [0.0, 1.0, 0.0]);
}

#[test]
fn camera_straight_down_keeps_the_far_side_of_the_ground_at_the_top() {
    let s = scene(json!({
        "camera": {"pos": {"x": 3, "y": 1, "z": 12}, "target": {"x": 3, "y": 1, "z": 0}},
        "drawables": [
            {"type": "draw-mesh", "id": "a", "shape": "box", "position": {"x": 0, "y": 0}},
            {"type": "draw-mesh", "id": "b", "shape": "box", "position": {"x": 6, "y": 2}}
        ]
    }))
    .unwrap();
    close(s.camera.up, [0.0, 0.0, -1.0]);
    let picker = orbital_canvas_base::scene3d::ScenePicker::new(&s);
    let ground = |y: f32| picker.pick(800.0, 600.0, 400.0, y).unwrap().ground.unwrap();
    assert!(ground(200.0)[1] < ground(400.0)[1]);
}

#[test]
fn orbit_controls_cap_the_polar_angle_and_the_distance() {
    let grazing = two_meshes_camera(json!({"mode": "perspective", "elevation": 0}));
    close(grazing.eye, [8.970025, 0.847115, 6.970025]);
    let close_in = two_meshes_camera(json!({"mode": "isometric", "zoom": 10}));
    let offset = [
        close_in.eye[0] - 3.0,
        close_in.eye[1],
        close_in.eye[2] - 1.0,
    ];
    let distance = (offset[0] * offset[0] + offset[1] * offset[1] + offset[2] * offset[2]).sqrt();
    assert!((distance - 2.0).abs() < TOL);
    assert!((offset[1] / offset[0] - 0.8).abs() < TOL);
    assert!((offset[2] - offset[0]).abs() < TOL);
}

#[test]
fn pixels_per_unit_scales_framing_and_positions() {
    let s = scene(json!({
        "pixelsPerUnit": 32,
        "drawables": [
            {"type": "draw-mesh", "position": {"x": 0, "y": 0}, "pivot": "center"},
            {"type": "draw-mesh", "position": {"x": 320, "y": 64, "z": 3}, "pivot": "center"}
        ]
    }))
    .unwrap();
    close(s.camera.eye, [15.0, 8.0, 11.0]);
    close(s.camera.target, [5.0, 0.0, 1.0]);
    let t = s.meshes[1].transform;
    close([t[12], t[13], t[14]], [10.0, 3.0, 2.0]);
}

#[test]
fn polyhedron_swaps_scene_axes_and_rewinds_faces() {
    let s = scene(json!({
        "drawables": [{
            "type": "draw-mesh",
            "shape": "polyhedron",
            "position": {"x": 2, "y": 3, "z": 0.5},
            "vertices": [[0, 0, -1], [1, 0, -1], [0, 1, -1]],
            "faces": [[0, 1, 2]]
        }]
    }))
    .unwrap();
    let mesh = &s.meshes[0];
    assert_eq!(
        mesh.mesh.positions,
        vec![[0.0, -1.0, 0.0], [1.0, -1.0, 0.0], [0.0, -1.0, 1.0]]
    );
    assert_eq!(mesh.mesh.indices, vec![0, 2, 1]);
    for normal in &mesh.mesh.normals {
        close(*normal, [0.0, 1.0, 0.0]);
    }
    let t = mesh.transform;
    close([t[12], t[13], t[14]], [0.0, 1.5, 0.0]);
}

#[test]
fn groups_compose_transforms_and_multiply_opacity() {
    let s = scene(json!({
        "drawables": [{
            "type": "draw-group",
            "position": {"x": 0, "y": 0},
            "rotate": std::f64::consts::FRAC_PI_2,
            "scale": 2,
            "opacity": 0.5,
            "items": [{
                "type": "draw-group",
                "position": {"x": 1, "y": 0},
                "opacity": 0.5,
                "items": [{
                    "type": "draw-mesh",
                    "position": {"x": 1, "y": 0},
                    "pivot": "center",
                    "opacity": 0.8,
                    "material": {"opacity": 0.5}
                }]
            }]
        }]
    }))
    .unwrap();
    let mesh = &s.meshes[0];
    let t = mesh.transform;
    close([t[12], t[13], t[14]], [0.0, 0.0, 4.0]);
    close([t[0], t[1], t[2]], [0.0, 0.0, 2.0]);
    close([t[4], t[5], t[6]], [0.0, 2.0, 0.0]);
    assert!((mesh.material.opacity - 0.1).abs() < 1e-6);
    assert!(mesh.material.is_transparent());
}

#[test]
fn omitted_lighting_is_the_three_host_rig_under_the_theme_fallbacks() {
    let s = scene(json!({})).unwrap();
    let lights = s.lights;
    assert_eq!(
        lights.ambient,
        Some(AmbientLight {
            color: [1.0; 3],
            intensity: 0.55
        })
    );
    assert_eq!(
        lights.directional,
        Some(DirectionalLight {
            position: [10.0, 20.0, 10.0],
            target: [0.0; 3],
            color: [1.0; 3],
            intensity: 1.0,
            shadow: Some(ShadowSettings {
                map_size: 2048,
                bias: -0.0004,
                normal_bias: 0.04,
                extent: 5.0,
                near: 0.5,
                far: 500.0,
            }),
        })
    );
    let channel = |byte: u8| srgb_to_linear(byte as f32 / 255.0);
    assert_eq!(
        lights.hemisphere,
        Some(HemisphereLight {
            sky: [channel(0x87), channel(0xce), channel(0xeb)],
            ground: [channel(0x36), channel(0x2d), channel(0x1d)],
            intensity: 0.3,
        })
    );
    assert!(lights.points.is_empty());
    assert!(s.shadows);
    assert_eq!(s.tone_mapping, ToneMapping::Aces);
    assert_eq!(s.background, [0.0; 4]);
    close(s.camera.target, [5.0, 0.0, 5.0]);
    assert!(s.meshes.is_empty());

    let unshadowed = scene(json!({"shadows": false})).unwrap();
    assert!(!unshadowed.shadows);
    assert_eq!(unshadowed.lights.directional.unwrap().shadow, None);
}

#[test]
fn a_material_with_every_field_maps_each_one() {
    let s = scene(json!({
        "drawables": [{
            "type": "draw-mesh",
            "shape": "sphere",
            "position": {"x": 0, "y": 0},
            "opacity": 0.5,
            "castShadow": false,
            "receiveShadow": false,
            "material": {
                "kind": "physical",
                "color": "#ff0000",
                "metalness": 0.25,
                "roughness": 0.75,
                "emissive": "#00ff00",
                "emissiveIntensity": 2,
                "opacity": 0.5,
                "transmission": 0.3,
                "ior": 1.33,
                "flatShading": true,
                "side": "double",
                "map": "textures/rock.png"
            }
        }]
    }))
    .unwrap();
    let mesh = &s.meshes[0];
    assert_eq!(
        mesh.material,
        Material {
            kind: MaterialKind::Physical,
            color: [1.0, 0.0, 0.0],
            opacity: 0.25,
            metalness: 0.25,
            roughness: 0.75,
            emissive: [0.0, 1.0, 0.0],
            emissive_intensity: 2.0,
            transmission: 0.3,
            ior: 1.33,
            flat_shading: true,
            side: Side::Double,
            map: Some("textures/rock.png".into()),
            normal_map: None,
            surface_map: None,
            occlusion: 0.0,
            lay: None,
            over: None,
            shader: None,
            fog: true,
            mirrors: 0.0,
            skin: 0.0,
            hair: 0.0,
            alpha_test: 0.0,
            name: None,
        }
    );
    assert!(!mesh.cast_shadow);
    assert!(!mesh.receive_shadow);
    let t = mesh.transform;
    close([t[12], t[13], t[14]], [0.0, 0.4, 0.0]);

    let defaulted =
        scene(json!({"drawables": [{"type": "draw-mesh", "position": {"x": 0, "y": 0}}]})).unwrap();
    let m = &defaulted.meshes[0].material;
    assert_eq!(
        (m.kind, m.roughness, m.metalness, m.flat_shading),
        (MaterialKind::Standard, 0.6, 0.0, false)
    );
    assert!(defaulted.meshes[0].cast_shadow && defaulted.meshes[0].receive_shadow);
}

#[test]
fn a_ground_shape_lies_flat_facing_up() {
    let s = scene(json!({"drawables": [{"type": "draw-mesh", "shape": "plane", "position": {"x": 0, "y": 0}}]})).unwrap();
    let t = s.meshes[0].transform;
    // three's plane faces +Z in its own frame; the ground rotation turns that face up (+Y)
    close([t[0], t[1], t[2]], [1.0, 0.0, 0.0]);
    close([t[8], t[9], t[10]], [0.0, 1.0, 0.0]);
    close([t[4], t[5], t[6]], [0.0, 0.0, -1.0]);
}

#[test]
fn control_unknown_or_undrawn_fields_error_by_name() {
    let unknown = message(scene(json!({
        "drawables": [{"type": "draw-mesh", "position": {"x": 0, "y": 0}, "wobble": 1}]
    })));
    assert_eq!(unknown, "drawables[0].wobble: not a declared prop");
    let gradient = message(scene(json!({
        "drawables": [{"type": "draw-shape", "shape": "rect", "position": {"x": 0, "y": 0},
            "gradient": {"kind": "linear", "stops": []}}]
    })));
    assert_eq!(
        gradient,
        "drawables[0].gradient: not yet drawn by orbital-canvas (P-025 step 4)"
    );
    let grid = scene_from_canvas_node(&json!({"type": "canvas", "mode": "3d"}), 800.0, 600.0)
        .unwrap()
        .grid
        .unwrap();
    assert_eq!(
        (grid.center, grid.size),
        ([4.5, 0.0, 4.5], [12.0, 12.0]),
        "the empty scene's 0..10 bounds"
    );
    let shadow = message(scene(json!({"drawables": [{"type": "draw-sprite",
        "position": {"x": 0, "y": 0}, "asset": {"url": "a.png", "role": "unit", "category": "c"},
        "shadow": {"color": "#000000", "blur": 2}}]})));
    assert_eq!(
        shadow,
        "drawables[0].shadow: not yet drawn by orbital-canvas (P-025 step 4)"
    );
    let ignored = message(scene(json!({
        "drawables": [{"type": "draw-mesh", "position": {"x": 0, "y": 0}, "material": {"kind": "basic", "metalness": 1}}]
    })));
    assert!(
        ignored.starts_with("drawables[0].material.metalness: "),
        "{ignored}"
    );
    assert!(scene(
        json!({"keyMap": {"KeyW": "UP"}, "tileClickEvent": "TILE", "camera": {"controls": false}})
    )
    .is_ok());
}

fn shader_mesh(material: Value) -> Value {
    json!({"drawables": [{"type": "draw-mesh", "shape": "plane", "position": {"x": 0, "y": 0}, "material": material}]})
}

const SHADE: &str = "fn shade(px: Pixel) -> vec4<f32> { return vec4<f32>(px.a.rgb, 1.0); }";
const CLOCKED: &str = "fn shade(px: Pixel) -> vec4<f32> { return vec4<f32>(fract(px.time), 0.0, 0.0, 1.0); }";

#[test]
fn a_shader_material_carries_its_wgsl_its_two_vectors_and_its_blend() {
    let mapped = scene(shader_mesh(json!({
        "kind": "shader", "wgsl": SHADE, "blend": "additive",
        "uniforms": {"a": [1, 0.5, 0, 2], "b": [0, 0, 0, 9]}
    })))
    .expect("a shader material");
    let material = &mapped.meshes[0].material;
    assert_eq!(material.kind, MaterialKind::Shader);
    assert_eq!(
        material.shader,
        Some(SurfaceShader {
            wgsl: SHADE.into(),
            a: [1.0, 0.5, 0.0, 2.0],
            b: [0.0, 0.0, 0.0, 9.0],
            since: 0.0,
            blend: ShaderBlend::Additive,
        })
    );
    assert!(!mapped.animated, "control: a surface that reads no clock asks for no more frames");
    let fog = |material: Value| scene(shader_mesh(material)).expect("a scene").meshes[0].material.fog;
    assert!(fog(json!({"kind": "shader", "wgsl": SHADE})));
    assert!(!fog(json!({"kind": "shader", "wgsl": SHADE, "fog": false})));
    let clocked = scene(shader_mesh(json!({"kind": "shader", "wgsl": CLOCKED}))).expect("a scene");
    assert!(clocked.animated, "one that reads the clock keeps the canvas drawing");
}

fn shader_scene(material: Value, epoch_ms: Option<f64>) -> Result<Scene3D, CanvasSceneError> {
    let canvas = json!({"type": "canvas", "mode": "3d", "showGrid": false,
        "drawables": [{"type": "draw-mesh", "shape": "plane", "position": {"x": 0, "y": 0}, "material": material}]});
    match epoch_ms {
        Some(epoch) => scene_from_canvas_node_at_epoch(
            &canvas,
            800.0,
            600.0,
            &SceneTheme::default(),
            0.0,
            epoch,
        ),
        None => scene_from_canvas_node(&canvas, 800.0, 600.0),
    }
}

fn shader_since(material: Value, epoch_ms: Option<f64>) -> f32 {
    let s = shader_scene(material, epoch_ms).expect("a scene");
    s.meshes[0]
        .material
        .shader
        .as_ref()
        .expect("a shader")
        .since
}

#[test]
fn anchor_since_is_seconds_from_the_anchor_to_the_frame_epoch() {
    let material = json!({"kind": "shader", "wgsl": SHADE, "anchor": 1_700_000_000_000.0});
    assert_eq!(
        shader_since(material.clone(), Some(1_700_000_002_500.0)),
        2.5
    );
    assert_eq!(
        shader_since(material, Some(1_699_999_999_000.0)),
        -1.0,
        "before the anchor is negative"
    );
}

#[test]
fn anchor_since_is_zero_without_an_anchor_or_without_an_epoch() {
    let plain = json!({"kind": "shader", "wgsl": SHADE});
    assert_eq!(shader_since(plain, Some(1_700_000_002_500.0)), 0.0);
    let anchored = json!({"kind": "shader", "wgsl": SHADE, "anchor": 1_700_000_000_000.0});
    assert_eq!(shader_since(anchored, None), 0.0);
}

#[test]
fn anchor_since_refuses_a_non_finite_anchor_and_a_kind_that_does_not_draw_it() {
    let bad_anchor = shader_scene(
        json!({"kind": "shader", "wgsl": SHADE, "anchor": "soon"}),
        None,
    );
    assert!(message(bad_anchor).starts_with("drawables[0].material.anchor: "));
    let other = shader_scene(json!({"kind": "standard", "anchor": 5}), None);
    assert!(message(other).starts_with("drawables[0].material.anchor: "));
}

#[test]
fn a_shader_material_reads_the_canvas_clock_in_seconds() {
    let at = scene_at(
        shader_mesh(json!({"kind": "shader", "wgsl": CLOCKED})),
        2500.0,
    )
    .expect("a scene");
    assert_eq!(at.time, 2.5);
    let painted = scene_at(shader_mesh(json!({"kind": "shader", "wgsl": SHADE})), 2500.0).expect("a scene");
    assert_eq!(painted.time, 0.0, "a surface that reads no clock leaves the scene the same at every instant");
    let plain = scene_at(shader_mesh(json!({"kind": "standard"})), 2500.0).expect("a scene");
    assert_eq!(
        plain.time, 0.0,
        "control: without a shader the scene does not carry the clock"
    );
}

#[test]
fn a_shader_material_is_refused_without_wgsl_with_wgsl_that_does_not_check_or_with_a_bad_vector() {
    assert!(message(scene(shader_mesh(json!({"kind": "shader"}))))
        .starts_with("drawables[0].material.wgsl: "));
    assert!(message(scene(shader_mesh(
        json!({"kind": "shader", "wgsl": "fn shade(px: Pixel) -> vec4<f32> { return 1.0; }"})
    )))
    .starts_with("drawables[0].material.wgsl: "));
    assert!(message(scene(shader_mesh(
        json!({"kind": "shader", "wgsl": SHADE, "uniforms": {"a": [1, 2, 3]}})
    )))
    .starts_with("drawables[0].material.uniforms.a: "));
    assert!(message(scene(shader_mesh(
        json!({"kind": "shader", "wgsl": SHADE, "blend": "screen"})
    )))
    .starts_with("drawables[0].material.blend: "));
}

#[test]
fn control_another_material_kind_does_not_take_wgsl() {
    assert!(message(scene(shader_mesh(
        json!({"kind": "standard", "wgsl": SHADE})
    )))
    .starts_with("drawables[0].material.wgsl: "));
    assert!(
        !scene(shader_mesh(json!({"kind": "standard"})))
            .expect("a scene")
            .animated
    );
}

#[test]
fn a_gesture_map_is_an_input_prop_and_changes_no_scene() {
    let plain = scene(json!({"camera": {"controls": false}})).expect("a scene");
    let mapped = scene(json!({"gestureMap": {"WheelDown": "NEXT", "SwipeLeft": "NEXT"}, "camera": {"controls": false}})).expect("a scene with a gesture map");
    assert_eq!(format!("{plain:?}"), format!("{mapped:?}"));
}

#[test]
fn control_an_undeclared_prop_is_still_refused_by_name() {
    assert!(
        message(scene(json!({"gestureMaps": {"WheelDown": "NEXT"}})))
            .starts_with("canvas.gestureMaps")
    );
}

fn pulsing_box(animation: Value) -> Value {
    json!({"drawables": [{
        "type": "draw-mesh",
        "position": {"x": 0, "y": 0},
        "opacity": 0.9,
        "material": {"color": "#ffffff", "emissive": "#000000"},
        "animation": animation
    }]})
}

fn pulse() -> Value {
    json!({
        "durationMs": 1000,
        "keyframes": [
            {"at": 0, "offsetX": 0, "offsetY": 0, "offsetZ": 0, "scale": 1, "opacity": 1,
             "emissive": "#ff0000", "emissiveIntensity": 0},
            {"at": 1, "offsetX": 2, "offsetY": 4, "offsetZ": 1, "scale": 3, "opacity": 0.5,
             "emissive": "#00ff00", "emissiveIntensity": 2}
        ]
    })
}

#[test]
fn a_mesh_animation_moves_scales_fades_and_glows_at_the_canvas_clock() {
    let s = scene_at(pulsing_box(pulse()), 500.0).unwrap();
    assert!(s.animated);
    let mesh = &s.meshes[0];
    let t = mesh.transform;
    // offset (1, 2, 0.5) cells → world (1, 0.5, 2); the ×2 scale also doubles the 0.5 pivot lift
    close([t[12], t[13], t[14]], [1.0, 1.5, 2.0]);
    close([t[0], t[5], t[10]], [2.0, 2.0, 2.0]);
    assert!(
        (mesh.material.opacity - 0.75).abs() < 1e-6,
        "the track replaces node opacity"
    );
    assert!(mesh.material.is_transparent());
    close(mesh.material.emissive, [1.0, 0.0, 0.0]);
    assert!((mesh.material.emissive_intensity - 1.0).abs() < 1e-6);
    close(mesh.material.color, [1.0, 1.0, 1.0]);

    let looped = scene_at(pulsing_box(pulse()), 1500.0).unwrap();
    assert_eq!(looped.meshes, s.meshes);
}

#[test]
fn a_mesh_rotation_track_adds_to_the_authored_and_ground_rotation() {
    let spin = json!({"durationMs": 1000, "keyframes": [
        {"at": 0, "rotateX": 0, "color": "#ff0000"},
        {"at": 1, "rotateX": std::f64::consts::PI, "color": "#0000ff"}
    ]});
    let s = scene_at(
        json!({"drawables": [{
            "type": "draw-mesh", "shape": "plane", "position": {"x": 0, "y": 0}, "animation": spin
        }]}),
        500.0,
    )
    .unwrap();
    let t = s.meshes[0].transform;
    // −π/2 ground rotation + π/2 from the track: the plane stands back up, facing +Z
    close([t[8], t[9], t[10]], [0.0, 0.0, 1.0]);
    close(s.meshes[0].material.color, [1.0, 0.0, 0.0]);
}

#[test]
fn a_group_animation_carries_its_children() {
    let s = scene_at(
        json!({"drawables": [{
            "type": "draw-group",
            "position": {"x": 0, "y": 0},
            "scale": 2,
            "animation": {"durationMs": 1000, "keyframes": [
                {"at": 0, "rotateY": 0, "offsetZ": 0, "scale": 1},
                {"at": 1, "rotateY": std::f64::consts::PI, "offsetZ": 2, "scale": 2}
            ]},
            "items": [{"type": "draw-mesh", "position": {"x": 1, "y": 0}, "pivot": "center"}]
        }]}),
        500.0,
    )
    .unwrap();
    assert!(s.animated);
    let t = s.meshes[0].transform;
    // yaw π/2 turns +X to −Z; scale 2 × 1.5; offsetZ 1 cell up
    close([t[12], t[13], t[14]], [0.0, 1.0, -3.0]);
    close([t[1], t[5], t[9]], [0.0, 3.0, 0.0]);
}

#[test]
fn control_no_animation_or_no_clock_is_the_unanimated_scene() {
    let still = json!({"drawables": [{
        "type": "draw-group", "position": {"x": 1, "y": 2}, "rotate": 0.3, "scale": 1.5, "opacity": 0.5,
        "items": [{"type": "draw-mesh", "shape": "circle", "position": {"x": 1, "y": 0},
                   "rotation": [0.1, 0.2, 0.3], "opacity": 0.8,
                   "material": {"emissive": "#102030", "emissiveIntensity": 2}}]
    }]});
    let rest = scene(still.clone()).unwrap();
    assert!(!rest.animated);
    assert_eq!(scene_at(still, 1234.0).unwrap(), rest);

    let at_rest = scene(pulsing_box(pulse())).unwrap();
    assert!(at_rest.animated);
    let mut plain = pulsing_box(Value::Null);
    plain["drawables"][0]
        .as_object_mut()
        .unwrap()
        .remove("animation");
    let plain = scene(plain).unwrap();
    assert_eq!(at_rest.meshes, plain.meshes);
}

fn fading_group(animation: Value) -> Value {
    let mut group = json!({
        "type": "draw-group", "position": {"x": 0, "y": 0},
        "items": [{"type": "draw-mesh", "position": {"x": 0, "y": 0}}]
    });
    if !animation.is_null() {
        group["animation"] = animation;
    }
    json!({"drawables": [group]})
}

#[test]
fn a_group_opacity_multiplies_into_its_mesh_material_opacity() {
    let mut scene_json = fading_group(Value::Null);
    scene_json["drawables"][0]["opacity"] = json!(0.5);
    scene_json["drawables"][0]["items"][0]["material"] = json!({"opacity": 0.8});
    let s = scene(scene_json).unwrap();
    assert!((s.meshes[0].material.opacity - 0.4).abs() < 1e-6);
    assert!(s.meshes[0].material.is_transparent());
}

#[test]
fn a_group_opacity_animation_fades_its_child_at_the_canvas_clock() {
    let fade = json!({"durationMs": 1000, "keyframes": [
        {"at": 0, "opacity": 1}, {"at": 1, "opacity": 0}]});
    let s = scene_at(fading_group(fade), 500.0).unwrap();
    assert!((s.meshes[0].material.opacity - 0.5).abs() < 1e-6);
    assert!(s.meshes[0].material.is_transparent());
    let control = scene_at(fading_group(Value::Null), 500.0).unwrap();
    assert!((control.meshes[0].material.opacity - 1.0).abs() < 1e-6);
    assert!(!control.meshes[0].material.is_transparent());
}

#[test]
fn control_animation_tracks_three_ignores_error_by_name() {
    let basic_glow = message(scene(json!({"drawables": [{
        "type": "draw-mesh", "position": {"x": 0, "y": 0}, "material": {"kind": "basic"},
        "animation": {"durationMs": 100, "keyframes": [{"at": 0, "emissive": "#ff0000"}]}
    }]})));
    assert!(
        basic_glow.starts_with("drawables[0].animation.keyframes[0].emissive: "),
        "{basic_glow}"
    );
    let dark_intensity = message(scene(json!({"drawables": [{
        "type": "draw-mesh", "position": {"x": 0, "y": 0},
        "animation": {"durationMs": 100, "keyframes": [{"at": 0, "emissiveIntensity": 2}]}
    }]})));
    assert!(
        dark_intensity.starts_with("drawables[0].animation.keyframes[0].emissiveIntensity: "),
        "{dark_intensity}"
    );
    let bad_color = message(scene(pulsing_box(json!({
        "durationMs": 100, "keyframes": [{"at": 0, "color": "not-a-color"}]
    }))));
    assert!(
        bad_color.starts_with("drawables[0].animation.keyframes[0].color: "),
        "{bad_color}"
    );
    assert!(scene_at(pulsing_box(pulse()), -1.0).is_err());
}

fn rig_group(tip_scope: bool, bones: Value) -> Value {
    let tip = json!({"type": "draw-group", "position": {"x": 2, "y": 0}, "bone": "tip",
        "rotation": [0, 0, std::f64::consts::FRAC_PI_2], "items": []});
    let tip = if tip_scope {
        json!({"type": "draw-group", "position": {"x": 0, "y": 0}, "skeleton": true, "items": [tip]})
    } else {
        tip
    };
    json!({"drawables": [{"type": "draw-group", "position": {"x": 0, "y": 0}, "skeleton": true, "items": [
        {"type": "draw-group", "position": {"x": 0, "y": 0}, "bone": "root", "items": []},
        tip,
        {"type": "draw-mesh", "shape": "polyhedron", "position": {"x": 0, "y": 0},
            "vertices": [[0, 0, 0], [1, 0, 0], [0, 1, 0]], "faces": [[0, 1, 2]],
            "skin": {"bones": bones,
                "inverseBindMatrices": [
                    [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1],
                    [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, -2, 0, 0, 1]
                ],
                "indices": [[0], [1], [0]],
                "weights": [[1], [1], [1]]}}
    ]}]})
}

#[test]
fn a_skinned_polyhedron_follows_its_named_bone_groups() {
    let s = scene(rig_group(false, json!(["root", "tip"]))).unwrap();
    assert_eq!(s.meshes.len(), 1);
    let mesh = &s.meshes[0];
    // scene [x, y, z] -> three [x, z, y]; vertex 1 rides `tip`: (1,0,0) - 2 = (-1,0,0), turned a quarter about
    // Z is (0,-1,0), back at x = 2
    close(mesh.mesh.positions[0], [0.0, 0.0, 0.0]);
    close(mesh.mesh.positions[1], [2.0, -1.0, 0.0]);
    close(mesh.mesh.positions[2], [0.0, 0.0, 1.0]);
    assert_eq!(mesh.transform, Mat4::IDENTITY.to_cols_array());
}

#[test]
fn control_skin_bones_resolve_only_inside_their_skeleton_scope() {
    let scoped_away = message(scene(rig_group(true, json!(["root", "tip"]))));
    assert_eq!(
        scoped_away,
        "drawables[0].items[2].skin.bones[1]: no draw-group in this skeleton scope declares bone `tip` (the three host never binds the skin)"
    );
    let unknown = message(scene(rig_group(false, json!(["root", "ghost"]))));
    assert!(unknown.contains("bone `ghost`"), "{unknown}");
    let mut turned = rig_group(false, json!(["root", "tip"]));
    turned["drawables"][0]["items"][2]["rotation"] = json!([0, 1, 0]);
    assert_eq!(
        message(scene(turned)),
        "drawables[0].items[2].rotation: a skinned mesh is placed by its bones alone (the three host ignores it)"
    );
    let boxed = message(scene(
        json!({"drawables": [{"type": "draw-mesh", "position": {"x": 0, "y": 0},
        "skin": {"bones": [], "inverseBindMatrices": [], "indices": [], "weights": []}}]}),
    ));
    assert!(
        boxed.starts_with("drawables[0].skin: only a polyhedron is skinned"),
        "{boxed}"
    );
}

fn register_model(url: &str, bytes: Vec<u8>) {
    orbital_canvas_paint::asset::register_asset(url, bytes.into(), Some("model/gltf-binary"));
}

fn model_sprite(url: &str, extra: Value) -> Value {
    let mut sprite = json!({"type": "draw-sprite", "id": "knight", "position": {"x": 0, "y": 0},
        "asset": {"url": url, "role": "unit", "category": "character", "dimension": "3d"},
        "width": 2, "animation": "walk"});
    for (key, value) in extra.as_object().unwrap() {
        sprite[key] = value.clone();
    }
    json!({"drawables": [sprite]})
}

#[test]
fn a_tint_colours_one_copy_of_a_model_and_leaves_the_others_and_their_mesh_alone() {
    use orbital_canvas_paint::scene3d::gltf::fixtures::{rig, rig_material};
    let url = "test://canvas-scene3d/tinted.glb";
    register_model(url, rig(rig_material()));
    let plain = scene(model_sprite(url, json!({}))).unwrap();
    let tinted = scene(model_sprite(url, json!({"tint": "#ff0000"}))).unwrap();
    let (plain, tinted) = (&plain.meshes[0], &tinted.meshes[0]);
    let own = plain.material.color;
    assert!(own[0] > 0.0 && own[1] > 0.0, "control: {own:?}");
    assert_eq!(tinted.material.color, [own[0], 0.0, 0.0]);
    assert_eq!(tinted.material.map, plain.material.map);
    assert_eq!(tinted.mesh.key(), plain.mesh.key(), "one mesh on the device");
    let refused = scene(model_sprite(url, json!({"tint": "nope"})));
    assert!(message(refused).starts_with("drawables[0].tint"));
}

#[test]
fn a_model_lets_light_into_the_material_its_line_names_and_no_other_name() {
    use orbital_canvas_paint::scene3d::gltf::fixtures::{rig, rig_material};
    let url = "test://canvas-scene3d/skin.glb";
    let mut face = rig_material();
    face["name"] = json!("face");
    register_model(url, rig(face));
    assert_eq!(scene(model_sprite(url, json!({}))).unwrap().meshes[0].material.skin, 0.0);
    let skin = scene(model_sprite(url, json!({"skin": {"face": 0.25}}))).unwrap();
    assert_eq!(skin.meshes[0].material.skin, 0.25);
    assert!(message(scene(model_sprite(url, json!({"skin": {"hand": 0.25}})))).contains("has no material `hand`"));
    assert!(message(scene(model_sprite(url, json!({"skin": {"face": 0}})))).starts_with("drawables[0].skin.face"));
}

#[test]
fn a_model_has_hair_only_where_its_line_names_a_material() {
    use orbital_canvas_paint::scene3d::gltf::fixtures::{rig, rig_material};
    let url = "test://canvas-scene3d/hair.glb";
    let mut locks = rig_material();
    locks["name"] = json!("locks");
    register_model(url, rig(locks));
    assert_eq!(scene(model_sprite(url, json!({}))).unwrap().meshes[0].material.hair, 0.0);
    let hair = scene(model_sprite(url, json!({"hair": {"locks": 0.3}}))).unwrap();
    assert_eq!(hair.meshes[0].material.hair, 0.3);
    assert!(message(scene(model_sprite(url, json!({"hair": {"beard": 0.3}})))).contains("has no material `beard`"));
    for wrong in [json!({"hair": {"locks": 1.5}}), json!({"hair": {"locks": 0.3}, "skin": {"locks": 0.1}})] {
        assert!(message(scene(model_sprite(url, wrong))).starts_with("drawables[0].hair.locks"));
    }
}

#[test]
fn a_model_is_drawn_at_every_place_a_program_gives_it() {
    use orbital_canvas_paint::scene3d::gltf::fixtures::{rig, rig_material};
    let url = "test://canvas-scene3d/stone.glb";
    register_model(url, rig(rig_material()));
    let buffer = json!({"id": 7, "device": 1});
    let made = scene(model_sprite(url, json!({"copies": {"buffer": buffer, "offset": 64, "count": 300}}))).unwrap();
    let copies = made.meshes[0].copies.as_deref().unwrap();
    let CopyRows::Program(at) = &copies.at else { panic!("{copies:?}") };
    assert_eq!((at.id, at.offset, copies.count), (7, 64, 300));
    assert!(copies.whole, "the finished model is placed, not each of its parts in its own space");
    assert!(scene(model_sprite(url, json!({}))).unwrap().meshes[0].copies.is_none(), "control");
    let both = json!({"copies": {"buffer": buffer, "offset": 0, "count": 1}, "bones": {"buffer": buffer, "offset": 0}});
    assert!(message(scene(model_sprite(url, both))).contains("copies"));
    let flat = message(scene(json!({"drawables": [{"type": "draw-sprite", "id": "s", "position": {"x": 0, "y": 0},
        "asset": {"url": "test://sheet.png"}, "width": 1, "copies": {"buffer": buffer, "offset": 0, "count": 1}}]})));
    assert!(flat.contains("copies"), "{flat}");
}

#[test]
fn a_model_asks_for_all_its_textures_at_once_and_waits_for_the_last() {
    use orbital_canvas_paint::asset::{record_asked, register_asset};
    use orbital_canvas_paint::scene3d::gltf::fixtures::{glb, png, rig_material, rig_parts};
    let url = "test://canvas-scene3d/textured.glb";
    let mut material = rig_material();
    material["normalTexture"] = json!({"index": 1});
    material["pbrMetallicRoughness"]["metallicRoughnessTexture"] = json!({"index": 2});
    let (mut json, bin) = rig_parts(material);
    json["textures"] = json!([{"source": 0}, {"source": 1}, {"source": 2}]);
    json["images"] = json!([{"uri": "textured-c.png"}, {"uri": "textured-n.png"}, {"uri": "textured-s.png"}]);
    register_model(url, glb(&json, &bin));
    let maps = ["c", "n", "s"].map(|m| format!("test://canvas-scene3d/textured-{m}.png"));
    let (first, asked) = record_asked(|| scene(model_sprite(url, json!({}))).unwrap());
    assert!(first.meshes.is_empty(), "nothing stands before its textures are there");
    for map in &maps {
        assert!(asked.contains(map), "{map} waits for another texture: {asked:?}");
    }
    for map in &maps {
        register_asset(map, png().into(), Some("image/png"));
    }
    assert_eq!(scene(model_sprite(url, json!({}))).unwrap().meshes.len(), 1);
}

#[test]
fn a_3d_sprite_draws_its_model_posed_by_the_named_clip_on_the_canvas_clock() {
    use orbital_canvas_paint::scene3d::gltf::fixtures::{rig, rig_material};
    let url = "test://canvas-scene3d/knight.glb";
    register_model(url, rig(rig_material()));
    let rest = scene(model_sprite(url, json!({}))).unwrap();
    assert_eq!(rest.meshes.len(), 1);
    let mesh = &rest.meshes[0];
    close(mesh.mesh.positions[2], [0.0, 1.0, 0.0]);
    // the rest pose spans one unit, so the sprite's width 2 is the scale
    let t = mesh.transform;
    close([t[0], t[5], t[10]], [2.0, 2.0, 2.0]);
    assert_eq!(mesh.id.as_deref(), Some("knight"));
    assert_eq!(
        mesh.material.map.as_deref(),
        Some("test://canvas-scene3d/knight.glb#gltf-image-0")
    );
    assert!(
        rest.animated,
        "a playing clip keeps the host mapping frames"
    );

    let walking = scene_at(model_sprite(url, json!({})), 500.0).unwrap();
    close(
        walking.meshes[0].posed().unwrap().positions[2],
        [1.0 - std::f32::consts::SQRT_2, 0.0, 0.0],
    );
    let turned = scene(model_sprite(url, json!({"rotation": 90}))).unwrap();
    let t = turned.meshes[0].transform;
    // ModelLoader reads the rotation in degrees: a quarter turn about Y
    close([t[0], t[1], t[2]], [0.0, 0.0, -2.0]);
    let unknown = scene_at(model_sprite(url, json!({"animation": "run"})), 500.0).unwrap();
    close(unknown.meshes[0].mesh.positions[2], [0.0, 1.0, 0.0]);
    assert!(
        !unknown.animated,
        "control: an unknown clip leaves the model at rest"
    );
}

#[test]
fn a_model_plays_a_clip_from_the_instant_its_play_names() {
    use orbital_canvas_paint::scene3d::gltf::fixtures::{rig, rig_material};
    let url = "test://canvas-scene3d/fighter.glb";
    register_model(url, rig(rig_material()));
    let theme = SceneTheme::default();
    let at = |play: Value, epoch: f64| {
        let mut canvas = json!({"type": "canvas", "mode": "3d", "showGrid": false});
        canvas["drawables"] = model_sprite(url, json!({ "play": play }))["drawables"].clone();
        scene_from_canvas_node_at_epoch(&canvas, 800.0, 600.0, &theme, epoch, epoch)
    };
    let tip = |play: Value, epoch: f64| at(play, epoch).unwrap().meshes[0].posed().unwrap().positions[2];
    let half = [1.0 - std::f32::consts::SQRT_2, 0.0, 0.0];
    close(tip(json!({"anchor": 7000, "loop": false}), 7000.0), [0.0, 1.0, 0.0]);
    close(tip(json!({"anchor": 7000, "loop": false}), 7500.0), half);
    close(tip(json!({"anchor": 7000, "loop": false, "speed": 2}), 7250.0), half);
    close(tip(json!({"anchor": 7000}), 8500.0), half);
    close(
        tip(json!({"anchor": 7000, "loop": false}), 9500.0),
        tip(json!({"anchor": 7000, "loop": false}), 8000.0),
    );
    // taking over from a clip that had reached its middle starts from that pose
    let from = json!({"animation": "walk", "anchor": 6500, "loop": false});
    close(tip(json!({"anchor": 7000, "loop": false, "fadeMs": 100, "from": from}), 7000.0), half);
    assert!(at(json!({"anchor": 7000}), 7100.0).unwrap().animated);
    assert!(message(at(json!({"loop": false}), 7000.0)).starts_with("drawables[0].play.anchor"));
    assert!(message(at(json!({"anchor": 7000, "sped": 2}), 7000.0)).starts_with("drawables[0].play"));
}

#[test]
fn a_model_carries_drawables_on_a_bone_through_its_clip() {
    use orbital_canvas_paint::scene3d::gltf::fixtures::{rig, rig_material};
    let url = "test://canvas-scene3d/bearer.glb";
    register_model(url, rig(rig_material()));
    let blade = json!({"type": "draw-mesh", "id": "blade", "shape": "box", "pivot": "center",
        "position": {"x": 1, "y": 0}, "width": 1, "height": 1, "depth": 1});
    let carries = |bone: &str| json!({"carries": [{"bone": bone, "items": [blade]}]});
    let held = |s: &Scene3D| {
        let t = s.meshes[1].transform;
        ([t[0], t[1], t[2]], [t[12], t[13], t[14]])
    };
    // the hand stands one unit out and the sprite draws the model at twice its size
    let rest = scene(model_sprite(url, carries("hand"))).unwrap();
    assert_eq!(rest.meshes.len(), 2);
    let (side, place) = held(&rest);
    close(place, [3.0, 0.0, 0.0]);
    close(side, [1.0, 0.0, 0.0]);
    // halfway through the clip the hand has turned by 45 degrees, and what it carries with it, at its own size
    let s = std::f32::consts::FRAC_1_SQRT_2;
    let swung = scene_at(model_sprite(url, carries("hand")), 500.0).unwrap();
    let (side, place) = held(&swung);
    close(place, [2.0 + s, s, 0.0]);
    close(side, [s, s, 0.0]);
    let still = scene_at(model_sprite(url, carries("arm")), 500.0).unwrap();
    close(held(&still).1, [1.0, 0.0, 0.0]);
    let empty = scene(model_sprite(url, json!({}))).unwrap();
    assert_eq!(empty.meshes.len(), 1, "control: nothing carried draws the model alone");
    assert_eq!(empty.meshes[0].transform, rest.meshes[0].transform);
    let nobody = message(scene(model_sprite(url, carries("tail"))));
    assert_eq!(nobody, format!("drawables[0].carries[0].bone: {url} has no bone `tail`"));
    let bare = message(scene(model_sprite(url, json!({"carries": [{"bone": "hand"}]}))));
    assert!(bare.starts_with("drawables[0].carries[0].items: "), "{bare}");
}

#[test]
fn a_model_takes_its_bone_matrices_from_the_buffer_its_sprite_names() {
    use orbital_canvas_paint::scene3d::gltf::fixtures::{rig, rig_material};
    let url = "test://canvas-scene3d/ragdoll.glb";
    register_model(url, rig(rig_material()));
    let handle = json!({"id": 7, "device": 3, "size": 4096});
    let plain = scene_at(model_sprite(url, json!({})), 500.0).unwrap();
    let held = scene_at(model_sprite(url, json!({"bones": {"buffer": handle, "offset": 96}})), 500.0).unwrap();
    assert_eq!(held.meshes.len(), plain.meshes.len());
    for (held, plain) in held.meshes.iter().zip(&plain.meshes) {
        let source = held.bones.expect("every mesh of the model takes the handle");
        assert_eq!((source.id, source.device, source.offset), (7, 3, 96));
        assert_eq!(held.pose, plain.pose, "the clip's pose stays for bounds and sorting");
        assert!(plain.bones.is_none(), "control: nothing stated, nothing set");
    }
    let refused = |bones: Value| message(scene(model_sprite(url, json!({ "bones": bones }))));
    let no_handle = refused(json!({"buffer": 3, "offset": 0}));
    assert!(no_handle.starts_with("drawables[0].bones.buffer: "), "{no_handle}");
    let skewed = refused(json!({"buffer": handle, "offset": 6}));
    assert!(skewed.starts_with("drawables[0].bones.offset: "), "{skewed}");
    let flat = message(scene(json!({"drawables": [{"type": "draw-sprite", "position": {"x": 0, "y": 0},
        "asset": {"url": "test://sheet.png"}, "width": 1, "bones": {"buffer": handle, "offset": 0}}]})));
    assert!(flat.starts_with("drawables[0].bones: "), "{flat}");
}

#[test]
fn a_model_wears_the_face_shapes_its_sprite_names() {
    use orbital_canvas_paint::scene3d::gltf::fixtures::{face_rig, rig, rig_material};
    let (url, plain) = ("test://canvas-scene3d/face.glb", "test://canvas-scene3d/faceless.glb");
    register_model(url, face_rig());
    register_model(plain, rig(rig_material()));
    let top = |shapes: Value| {
        let drawn = scene(model_sprite(url, json!({"animation": "none", "shapes": shapes}))).unwrap();
        let top = drawn.meshes[0].posed().unwrap().positions[2];
        top
    };
    close(top(json!({})), [0.0, 1.0, 0.0]);
    close(top(json!({"open": 0.5})), [0.0, 1.5, 0.0]);
    let refused = |url: &str, shapes: Value| message(scene(model_sprite(url, json!({"shapes": shapes}))));
    let unknown = refused(url, json!({"frown": 1}));
    assert!(unknown.starts_with("drawables[0].shapes") && unknown.contains("frown"), "{unknown}");
    assert!(refused(url, json!({"open": "wide"})).starts_with("drawables[0].shapes.open"));
    assert!(refused(plain, json!({"open": 1})).starts_with("drawables[0].shapes"));
    let sheet = message(scene(json!({"drawables": [{"type": "draw-sprite", "position": {"x": 0, "y": 0},
        "asset": {"url": "test://sheet.png"}, "width": 1, "shapes": {"open": 1}}]})));
    assert!(sheet.starts_with("drawables[0].shapes"), "{sheet}");
}

#[test]
fn a_ground_anchored_model_stands_on_its_lowest_rest_point() {
    use orbital_canvas_paint::scene3d::gltf::fixtures::{f32s, rig, rig_material};
    let url = "test://canvas-scene3d/grounded.glb";
    // the rig's triangle, moved half a unit under its own origin
    let mut bytes = rig(rig_material());
    let level = f32s(&[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0]);
    let sunk = f32s(&[0.0, -0.5, 0.0, 1.0, -0.5, 0.0, 0.0, 0.5, 0.0]);
    let at = bytes
        .windows(level.len())
        .position(|w| w == level.as_slice())
        .unwrap();
    bytes[at..at + sunk.len()].copy_from_slice(&sunk);
    register_model(url, bytes);
    let lowest = |extra: Value| {
        let drawn = scene(model_sprite(url, extra)).unwrap();
        let mesh = &drawn.meshes[0];
        let t = mesh.transform;
        mesh.mesh
            .positions
            .iter()
            .map(|p| t[1] * p[0] + t[5] * p[1] + t[9] * p[2] + t[13])
            .fold(f32::INFINITY, f32::min)
    };
    assert!(lowest(json!({"anchor": "ground"})).abs() < 1e-5);
    assert!(
        lowest(json!({})) < -0.5,
        "control: without it the model hangs under the floor"
    );
    let refused = scene(model_sprite(url, json!({"anchor": "top-left"})));
    assert!(refused.is_err(), "control: any other anchor is refused");
}

#[test]
fn a_broken_model_draws_the_three_error_box_and_an_undrawn_one_errors_by_name() {
    let broken = "test://canvas-scene3d/broken.glb";
    register_model(broken, b"not a glb".to_vec());
    let s = scene(model_sprite(broken, json!({}))).unwrap();
    assert_eq!(s.meshes.len(), 1);
    let t = s.meshes[0].transform;
    close([t[12], t[13], t[14]], [0.0, 0.5, 0.0]);
    let channel = |byte: u8| srgb_to_linear(byte as f32 / 255.0);
    assert_eq!(
        s.meshes[0].material.color,
        [channel(0xff), channel(0x44), channel(0x44)]
    );

    use orbital_canvas_paint::scene3d::gltf::fixtures::rig;
    let blended = "test://canvas-scene3d/blended.glb";
    register_model(blended, rig(json!({"alphaMode": "BLEND"})));
    assert_eq!(
        message(scene(model_sprite(blended, json!({})))),
        "drawables[0].asset.url: test://canvas-scene3d/blended.glb: glTF materials[0].alphaMode BLEND (three's transparent pass without depth writes): not yet drawn by orbital-canvas"
    );
    let faded = message(scene(model_sprite(broken, json!({"opacity": 0.5}))));
    assert_eq!(
        faded,
        "drawables[0].opacity: a 3D model does not draw it (the three host ignores it)"
    );
    let dimension = message(scene(
        json!({"drawables": [{"type": "draw-sprite", "position": {"x": 0, "y": 0},
        "asset": {"url": "a.png", "role": "unit", "category": "c", "dimension": "4d"}}]}),
    ));
    assert_eq!(dimension, "drawables[0].asset.dimension: must be 2d or 3d");
}

#[test]
fn a_skinned_2d_rig_lies_on_the_scene_plane_as_the_2d_painter_poses_it() {
    let s = scene(json!({"drawables": [{
        "type": "draw-skinned-mesh",
        "position": {"x": 1, "y": 2, "z": 0.5},
        "asset": {"url": "unused", "role": "unit", "category": "c"},
        "weightsOverlay": true,
        "mesh": {"vertices": [
            {"x": 0, "y": 0, "u": 0, "v": 0, "weights": [{"bone": 0, "w": 1}]},
            {"x": 1, "y": 0, "u": 1, "v": 0, "weights": [{"bone": 0, "w": 1}]},
            {"x": 0, "y": 1, "u": 0, "v": 1, "weights": [{"bone": 0, "w": 1}]}
        ], "triangles": [[0, 1, 2]]},
        "bones": [{"name": "root", "pivot": [0, 0], "tip": [1, 0]}],
        "pose": {"root": 90}
    }]}))
    .unwrap();
    assert_eq!(s.meshes.len(), 1);
    let mesh = &s.meshes[0];
    // posed (0,0), (0,1), (-1,0) about position (1,2); the hull's minimum (0,2) anchors the bounds
    close(mesh.mesh.positions[0], [1.0, 0.5, 0.0]);
    close(mesh.mesh.positions[1], [1.0, 0.5, 1.0]);
    close(mesh.mesh.positions[2], [0.0, 0.5, 0.0]);
    assert_eq!(
        (
            mesh.material.kind,
            mesh.material.side,
            mesh.material.opacity
        ),
        (MaterialKind::Basic, Side::Double, 1.0)
    );
    let ghost = message(scene(json!({"drawables": [{
        "type": "draw-skinned-mesh", "position": {"x": 0, "y": 0},
        "ghost": {"frame": 0, "opacity": 0.5}
    }]})));
    assert!(ghost.starts_with("drawables[0].ghost"), "{ghost}");
}

fn flat(m: &Material) -> Flat {
    match m.kind {
        MaterialKind::Flat(flat) => flat,
        other => panic!("expected a flat material, got {other:?}"),
    }
}

fn origin(t: [f32; 16]) -> [f32; 3] {
    [t[12], t[13], t[14]]
}

fn png(width: u32, height: u32, rgba: [u8; 4]) -> Vec<u8> {
    let image = image::RgbaImage::from_pixel(width, height, image::Rgba(rgba));
    let mut out = Vec::new();
    image
        .write_to(&mut std::io::Cursor::new(&mut out), image::ImageFormat::Png)
        .unwrap();
    out
}

fn register_png(url: &str, width: u32, height: u32) {
    orbital_canvas_paint::asset::register_asset(
        url,
        png(width, height, [255, 255, 255, 255]).into(),
        Some("image/png"),
    );
}

fn shape_scene(shape: Value) -> Result<Scene3D, CanvasSceneError> {
    let mut node = json!({"type": "draw-shape", "position": {"x": 0, "y": 0}});
    for (key, value) in shape.as_object().unwrap() {
        node[key] = value.clone();
    }
    scene(json!({ "drawables": [node] }))
}

#[test]
fn a_shape_shadow_draws_a_glow_of_its_coverage_under_it() {
    let s = shape_scene(
        json!({"shape": "rect", "width": 1, "height": 1, "fill": "#ffffff",
        "stroke": "#000000", "strokeWidth": 4, "shadow": {"color": "#ff0000", "blur": 0.2}}),
    )
    .unwrap();
    let [glow, body, edge] = s.meshes.as_slice() else {
        panic!("expected glow, body, edge: {} meshes", s.meshes.len());
    };
    let xs = body.mesh.positions.iter().map(|p| p[0]);
    let cell = xs.clone().fold(f32::MIN, f32::max) - xs.fold(f32::MAX, f32::min);
    assert!(
        (glow.glow.unwrap() - 0.2 * cell / 2.0).abs() < 1e-6,
        "sigma is half the blur, in cells"
    );
    assert_eq!(
        glow.mesh.indices.len(),
        body.mesh.indices.len() + edge.mesh.indices.len()
    );
    assert_eq!(glow.transform, body.transform);
    assert_eq!(glow.material.color, [1.0, 0.0, 0.0]);
    assert!(glow.id.is_none(), "a glow is never picked");
    assert_eq!((body.glow, edge.glow), (None, None));
}

#[test]
fn control_a_shadow_canvas_would_not_draw_adds_no_glow_and_a_bad_one_is_refused() {
    for shadow in [
        json!({"color": "#ff0000", "blur": 0}),
        json!({"color": "rgba(255,0,0,0)", "blur": 1}),
    ] {
        let s =
            shape_scene(json!({"shape": "ellipse", "fill": "#ffffff", "shadow": shadow})).unwrap();
        assert_eq!(s.meshes.len(), 1);
        assert_eq!(s.meshes[0].glow, None);
    }
    let refused = message(shape_scene(json!({"shape": "ellipse", "fill": "#ffffff",
        "shadow": {"color": "#ff0000", "blur": -1}})));
    assert!(refused.starts_with("drawables[0].shadow.blur"), "{refused}");
}

#[test]
fn each_shape_kind_lies_flat_lifted_unlit_in_its_fill() {
    for (shape, extra, vertices) in [
        ("cell", json!({}), 4),
        ("rect", json!({"width": 2, "height": 1}), 4),
        ("ellipse", json!({"radiusX": 0.5}), 34),
        (
            "poly",
            json!({"points": [{"x": 0, "y": 0}, {"x": 1, "y": 0}, {"x": 0, "y": 1}]}),
            3,
        ),
        ("path", json!({"d": "M0 0 L1 0 L1 1 Z"}), 3),
    ] {
        let mut node = json!({"shape": shape, "fill": "#ff0000", "opacity": 0.5});
        for (key, value) in extra.as_object().unwrap() {
            node[key] = value.clone();
        }
        let s = shape_scene(node).unwrap();
        assert_eq!(s.meshes.len(), 1, "{shape}");
        let mesh = &s.meshes[0];
        assert_eq!(mesh.mesh.positions.len(), vertices, "{shape}");
        assert_eq!(flat(&mesh.material), Flat::default(), "{shape}");
        assert_eq!(mesh.material.color, [1.0, 0.0, 0.0], "{shape}");
        assert_eq!(
            (mesh.material.opacity, mesh.material.side),
            (0.5, Side::Double)
        );
        assert!(!mesh.cast_shadow && !mesh.receive_shadow);
        let t = mesh.transform;
        close(origin(t), [0.0, 0.02, 0.0]);
        // three's local +Y runs to world −Z, its face up
        close([t[4], t[5], t[6]], [0.0, 0.0, -1.0]);
        close([t[8], t[9], t[10]], [0.0, 1.0, 0.0]);
    }
    let cell = shape_scene(json!({"shape": "cell"})).unwrap();
    assert_eq!(cell.meshes[0].mesh.positions[1], [0.475, 0.475, 0.0]);
    assert_eq!(
        cell.meshes[0].material.color,
        [1.0, 1.0, 1.0],
        "control: no paint is white"
    );
}

#[test]
fn a_stroke_only_ellipse_is_three_ring_and_control_a_filled_one_adds_a_stroke_band() {
    let ring =
        shape_scene(json!({"shape": "ellipse", "radiusX": 0.5, "stroke": "#00ff00"})).unwrap();
    assert_eq!(ring.meshes.len(), 1);
    let radii: Vec<f32> = ring.meshes[0]
        .mesh
        .positions
        .iter()
        .map(|p| p[0].hypot(p[1]))
        .collect();
    let (lo, hi) = radii
        .iter()
        .fold((f32::MAX, 0.0f32), |(a, b), r| (a.min(*r), b.max(*r)));
    assert!(
        (lo - 0.42).abs() < 1e-5 && (hi - 0.5).abs() < 1e-5,
        "{lo} {hi}"
    );
    assert_eq!(ring.meshes[0].material.color, [0.0, 1.0, 0.0]);

    let both = shape_scene(
        json!({"shape": "rect", "fill": "#ff0000", "stroke": "#0000ff", "strokeWidth": 25.6}),
    )
    .unwrap();
    assert_eq!(both.meshes.len(), 2);
    assert_eq!(both.meshes[1].material.color, [0.0, 0.0, 1.0]);
    let edge_x = both.meshes[1]
        .mesh
        .positions
        .iter()
        .map(|p| p[0])
        .fold(0.0f32, f32::max);
    // 25.6 painter px is a tenth of a cell, centered on the 0.5 edge
    assert!((edge_x - 0.55).abs() < 1e-5, "{edge_x}");
    assert!(both.meshes[1].transform[13] > both.meshes[0].transform[13]);
}

#[test]
fn a_shape_offset_rotation_and_animation_move_it_on_the_ground() {
    let s = shape_scene(
        json!({"shape": "cell", "offsetX": 1, "offsetY": 2, "rotate": std::f64::consts::FRAC_PI_2}),
    )
    .unwrap();
    let t = s.meshes[0].transform;
    close(origin(t), [1.0, 0.02, 2.0]);
    // the yaw is −rotate (2D turns clockwise): a quarter turn takes the shape's X to world +Z
    close([t[0], t[1], t[2]], [0.0, 0.0, 1.0]);
    let moving = json!({"shape": "cell", "animation": {"durationMs": 1000, "keyframes": [
        {"at": 0, "offsetX": 0, "fill": "#ff0000"}, {"at": 1, "offsetX": 2, "fill": "#0000ff"}]}});
    let at_rest = shape_scene(moving.clone()).unwrap();
    assert!(at_rest.animated);
    close(origin(at_rest.meshes[0].transform), [0.0, 0.02, 0.0]);
    let mut canvas = json!({"type": "canvas", "mode": "3d", "showGrid": false,
        "drawables": [{"type": "draw-shape", "position": {"x": 0, "y": 0}}]});
    for (key, value) in moving.as_object().unwrap() {
        canvas["drawables"][0][key] = value.clone();
    }
    let half =
        scene_from_canvas_node_at(&canvas, 800.0, 600.0, &SceneTheme::default(), 500.0).unwrap();
    close(origin(half.meshes[0].transform), [1.0, 0.02, 0.0]);
    assert_eq!(
        half.meshes[0].material.color,
        [1.0, 0.0, 0.0],
        "a color track holds until the next key"
    );
}

#[test]
fn control_shape_props_without_a_3d_drawing_error_by_name() {
    let cases = [
        (
            json!({"shape": "rect", "anchor": "top-left"}),
            "drawables[0].anchor: ",
        ),
        (
            json!({"shape": "rect", "stroke": "#fff", "strokeWidth": 2}),
            "drawables[0].strokeWidth: ",
        ),
        (
            json!({"shape": "cell", "radiusX": 1}),
            "drawables[0].radiusX: ",
        ),
        (
            json!({"shape": "rect", "blendMode": "multiply"}),
            "drawables[0].blendMode: ",
        ),
        (
            json!({"shape": "rect", "strokeDash": [2, 2]}),
            "drawables[0].strokeDash: ",
        ),
        (
            json!({"shape": "poly", "points": [{"x": 0, "y": 0}, {"x": 1, "y": 1}]}),
            "drawables[0].points: ",
        ),
        (
            json!({"shape": "path", "d": "M0 0 L1 1 L1 0 L0 1 Z"}),
            "drawables[0]: path: ",
        ),
        (
            json!({"shape": "cell", "animation": {"durationMs": 100, "keyframes": [{"at": 0, "blur": 2}]}}),
            "drawables[0].animation.keyframes[0].blur: ",
        ),
    ];
    for (shape, prefix) in cases {
        let m = message(shape_scene(shape));
        assert!(m.starts_with(prefix), "{m}");
    }
    let lighter = shape_scene(json!({"shape": "cell", "blendMode": "lighter"})).unwrap();
    assert!(flat(&lighter.meshes[0].material).additive);
}

#[test]
fn a_label_is_a_billboard_lifted_over_its_position_and_control_empty_text_draws_nothing() {
    let s = scene(
        json!({"drawables": [{"type": "draw-text", "id": "hp", "text": "HP 3",
        "position": {"x": 0, "y": 0}, "color": "#ffcc00", "opacity": 0.5}]}),
    )
    .unwrap();
    assert_eq!(s.meshes.len(), 1);
    let mesh = &s.meshes[0];
    assert_eq!(
        flat(&mesh.material),
        Flat {
            billboard: true,
            ..Flat::default()
        }
    );
    close(origin(mesh.transform), [0.0, 1.2, 0.0]);
    assert_eq!(mesh.material.opacity, 0.5);
    assert_eq!(mesh.id.as_deref(), Some("hp"));
    let key = mesh.material.map.clone().unwrap();
    assert!(
        orbital_canvas_paint::asset::image_info(&key).is_some(),
        "the label raster is in the asset cache"
    );
    // the quad is centered: troika's anchorX center / anchorY middle
    let xs: Vec<f32> = mesh.mesh.positions.iter().map(|p| p[0]).collect();
    assert!((xs[0] + xs[1]).abs() < 1e-5);
    let empty = scene(
        json!({"drawables": [{"type": "draw-text", "text": "", "position": {"x": 0, "y": 0}}]}),
    )
    .unwrap();
    assert!(empty.meshes.is_empty());
    let aligned = scene(
        json!({"drawables": [{"type": "draw-text", "text": "HP 3", "align": "left",
        "position": {"x": 0, "y": 0}}]}),
    )
    .unwrap();
    let left = aligned.meshes[0]
        .mesh
        .positions
        .iter()
        .map(|p| p[0])
        .fold(f32::MAX, f32::min);
    assert!(
        left < 0.0 && left > -0.05,
        "a left-aligned label starts at its position: {left}"
    );
    let font = message(scene(
        json!({"drawables": [{"type": "draw-text", "text": "x",
        "font": "12px Papyrus", "position": {"x": 0, "y": 0}}]}),
    ));
    assert!(font.starts_with("drawables[0].font: "), "{font}");
}

#[test]
fn a_lighter_sprite_is_additive_and_control_a_plain_one_is_not() {
    let url = "test://canvas-scene3d/lighter.png";
    register_png(url, 32, 16);
    let sprite = |extra: serde_json::Value| {
        let mut d = json!({"type": "draw-sprite", "position": {"x": 0, "y": 0},
            "asset": {"url": url, "role": "tile", "category": "c"}, "width": 2});
        for (k, v) in extra.as_object().unwrap() {
            d[k] = v.clone();
        }
        scene(json!({"drawables": [d]}))
    };
    assert!(flat(&sprite(json!({"blendMode": "lighter"})).unwrap().meshes[0].material).additive);
    assert!(!flat(&sprite(json!({})).unwrap().meshes[0].material).additive);
    assert!(!flat(&sprite(json!({"blendMode": "source-over"})).unwrap().meshes[0].material).additive);
    assert!(message(sprite(json!({"blendMode": "multiply"}))).starts_with("drawables[0].blendMode: "));
}

#[test]
fn a_smooth_sprite_is_sampled_softly_with_its_faint_edges_and_control_a_plain_one_is_not() {
    let url = "test://canvas-scene3d/smooth.png";
    register_png(url, 32, 16);
    let sprite = |extra: serde_json::Value| {
        let mut d = json!({"type": "draw-sprite", "position": {"x": 0, "y": 0},
            "asset": {"url": url, "role": "tile", "category": "c"}, "width": 2});
        for (k, v) in extra.as_object().unwrap() {
            d[k] = v.clone();
        }
        scene(json!({"drawables": [d]}))
    };
    let of = |extra| {
        let f = flat(&sprite(extra).unwrap().meshes[0].material);
        (f.nearest, f.cutout)
    };
    assert_eq!(of(json!({"smooth": true})), (false, false));
    assert_eq!(of(json!({"smooth": false})), (true, true));
    assert_eq!(of(json!({})), (true, true));
    assert!(message(sprite(json!({"smooth": 1}))).starts_with("drawables[0].smooth: "));
}

#[test]
fn a_sprite_is_a_nearest_cut_out_ground_decal_by_default_and_a_billboard_when_standing() {
    let url = "test://canvas-scene3d/tile.png";
    register_png(url, 32, 16);
    let asset = json!({"url": url, "role": "tile", "category": "c"});
    let decal = scene(
        json!({"drawables": [{"type": "draw-sprite", "position": {"x": 0, "y": 0},
        "asset": asset, "width": 2}]}),
    )
    .unwrap();
    let mesh = &decal.meshes[0];
    assert_eq!(
        flat(&mesh.material),
        Flat {
            nearest: true,
            cutout: true,
            ..Flat::default()
        }
    );
    assert_eq!(mesh.material.map.as_deref(), Some(url));
    close(origin(mesh.transform), [1.0, 0.01, 0.5]);
    close(
        [mesh.transform[8], mesh.transform[9], mesh.transform[10]],
        [0.0, 1.0, 0.0],
    );

    let standing = scene(
        json!({"drawables": [{"type": "draw-sprite", "position": {"x": 0, "y": 0},
        "asset": asset, "anchor": "ground", "height": 2, "flipX": true,
        "frame": {"x": 8, "y": 0, "w": 8, "h": 16}}]}),
    )
    .unwrap();
    let mesh = &standing.meshes[0];
    assert!(flat(&mesh.material).billboard);
    close(origin(mesh.transform), [0.0, 1.0, 0.0]);
    // the frame's 1:2 aspect makes it one cell wide; flipX mirrors its u range
    assert!((mesh.mesh.positions[1][0] - 0.5).abs() < 1e-5);
    assert_eq!(mesh.mesh.uvs[0], [0.5, 0.0]);
    assert_eq!(mesh.mesh.uvs[1], [0.25, 0.0]);
}

#[test]
fn a_failed_sprite_draws_three_red_placeholder_and_no_asset_draws_the_fallback_box() {
    let broken = "test://canvas-scene3d/broken.png";
    orbital_canvas_paint::asset::register_asset(
        broken,
        b"not a png".to_vec().into(),
        Some("image/png"),
    );
    let s = scene(
        json!({"drawables": [{"type": "draw-sprite", "position": {"x": 0, "y": 0},
        "asset": {"url": broken, "role": "unit", "category": "c"}, "anchor": "center"}]}),
    )
    .unwrap();
    let mesh = &s.meshes[0];
    let channel = |byte: u8| srgb_to_linear(byte as f32 / 255.0);
    assert_eq!(
        mesh.material.color,
        [channel(0xff), channel(0x44), channel(0x44)]
    );
    assert!((mesh.material.opacity - 0.6).abs() < 1e-6);
    assert!(
        !flat(&mesh.material).billboard,
        "three's placeholder is a plain plane"
    );
    assert_eq!(mesh.material.map, None);

    let unset =
        scene(json!({"drawables": [{"type": "draw-sprite", "position": {"x": 0, "y": 0}}]}))
            .unwrap();
    let mesh = &unset.meshes[0];
    assert_eq!(mesh.material.kind, MaterialKind::Standard);
    assert_eq!(
        mesh.material.color,
        [channel(0x9b), channel(0x8f), channel(0x7f)]
    );
    assert_eq!(mesh.mesh.positions.len(), 24, "a box");
}

#[test]
fn layers_draw_each_item_as_its_atom_picked_by_its_id() {
    let s = scene(json!({"drawables": [
        {"type": "draw-shape-layer", "items": [
            {"type": "draw-shape", "id": "a", "shape": "cell", "position": {"x": 0, "y": 0}},
            {"type": "draw-shape", "id": "b", "shape": "cell", "position": {"x": 4, "y": 2}}
        ]},
        {"type": "draw-text-layer", "items": [
            {"type": "draw-text", "text": "hi", "position": {"x": 1, "y": 1}}
        ]}
    ]}))
    .unwrap();
    assert_eq!(s.meshes.len(), 3);
    assert_eq!(s.meshes[0].id.as_deref(), Some("a"));
    assert_eq!(s.meshes[1].id.as_deref(), Some("b"));
    close(origin(s.meshes[1].transform), [4.0, 0.02, 2.0]);
    // the layer items frame the camera as collectDrawnItems counts them
    close(s.camera.target, [2.0, 0.0, 1.0]);
    assert_eq!(s.interaction.cells.len(), 2);
    let wrong = message(scene(
        json!({"drawables": [{"type": "draw-shape-layer", "items": [
        {"type": "draw-text", "text": "x", "position": {"x": 0, "y": 0}}]}]}),
    ));
    assert_eq!(wrong, "drawables[0].items[0].type: must be `draw-shape`");
}

#[test]
fn a_mesh_outline_is_a_scaled_back_face_hull_and_on_a_polyhedron_a_pushed_out_shell() {
    let s = scene(
        json!({"drawables": [{"type": "draw-mesh", "position": {"x": 0, "y": 0},
        "opacity": 0.5, "outline": {"color": "#00ff00", "width": 0.1}}]}),
    )
    .unwrap();
    assert_eq!(s.meshes.len(), 2);
    let hull = &s.meshes[1];
    assert_eq!(
        (
            hull.material.kind,
            hull.material.side,
            hull.material.color,
            hull.material.opacity
        ),
        (MaterialKind::Basic, Side::Back, [0.0, 1.0, 0.0], 0.5)
    );
    assert_eq!(hull.mesh, s.meshes[0].mesh);
    let t = hull.transform;
    close([t[0], t[5], t[10]], [1.1, 1.1, 1.1]);
    close(origin(t), [0.0, 0.5, 0.0]);
    assert!(!hull.cast_shadow);

    let poly = scene(json!({"drawables": [{"type": "draw-mesh", "shape": "polyhedron",
        "position": {"x": 0, "y": 0}, "vertices": [[0, 0, 0], [1, 0, 0], [0, 1, 0]], "faces": [[0, 1, 2]],
        "outline": {"width": 0.25}}]}))
    .unwrap();
    let (body, shell) = (&poly.meshes[0].mesh, &poly.meshes[1].mesh);
    for (p, q) in body.positions.iter().zip(&shell.positions) {
        close(*q, [p[0], p[1] + 0.25, p[2]]);
    }

    let theme = SceneTheme {
        outline: 2.0,
        ..SceneTheme::default()
    };
    let canvas = json!({"type": "canvas", "mode": "3d", "showGrid": false,
        "drawables": [{"type": "draw-mesh", "position": {"x": 0, "y": 0}}]});
    let themed = scene_from_canvas_node_themed(&canvas, 800.0, 600.0, &theme).unwrap();
    assert_eq!(themed.meshes.len(), 2, "the theme's outline");
    close([themed.meshes[1].transform[0], 0.0, 0.0], [1.04, 0.0, 0.0]);
    assert_eq!(
        scene_from_canvas_node(&canvas, 800.0, 600.0)
            .unwrap()
            .meshes
            .len(),
        1,
        "control: no outline drawn when neither the mesh nor the theme asks"
    );
}

#[test]
fn a_skinned_polyhedron_outline_follows_the_posed_surface() {
    let mut rig = rig_group(false, json!(["root", "tip"]));
    rig["drawables"][0]["items"][2]["outline"] = json!({"width": 0.1});
    let s = scene(rig).unwrap();
    assert_eq!(s.meshes.len(), 2);
    let (body, shell) = (&s.meshes[0].mesh, &s.meshes[1].mesh);
    for (i, (p, q)) in body.positions.iter().zip(&shell.positions).enumerate() {
        let n = body.normals[i];
        let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
        close(
            *q,
            [
                p[0] + n[0] / len * 0.1,
                p[1] + n[1] / len * 0.1,
                p[2] + n[2] / len * 0.1,
            ],
        );
    }
}

fn animated_shader_mesh(material: Value) -> Value {
    json!({"drawables": [{"type": "draw-mesh", "shape": "plane", "position": {"x": 0, "y": 0},
        "material": material,
        "animation": {"durationMs": 1000, "loop": false, "keyframes": [
            {"at": 0, "uniforms": {"a": [0, 0, 0, 0]}},
            {"at": 1, "uniforms": {"a": [2, 4, 6, 8]}}
        ]}}]})
}

#[test]
fn a_uniforms_track_eases_a_shader_materials_vector_on_the_canvas_clock() {
    let mapped = scene_at(
        animated_shader_mesh(json!({"kind": "shader", "wgsl": SHADE, "uniforms": {"a": [9, 9, 9, 9]}})),
        500.0,
    )
    .expect("a scene");
    let shader = mapped.meshes[0].material.shader.as_ref().expect("a shader");
    assert_eq!(shader.a, [1.0, 2.0, 3.0, 4.0]);
}

#[test]
fn control_without_a_uniforms_track_the_authored_vector_stays() {
    let mapped = scene_at(
        shader_mesh(json!({"kind": "shader", "wgsl": SHADE, "uniforms": {"a": [9, 9, 9, 9]}})),
        500.0,
    )
    .expect("a scene");
    let shader = mapped.meshes[0].material.shader.as_ref().expect("a shader");
    assert_eq!(shader.a, [9.0, 9.0, 9.0, 9.0]);
}

#[test]
fn a_uniforms_track_on_a_material_that_is_no_shader_is_refused() {
    let refused = message(scene_at(animated_shader_mesh(json!({"kind": "standard"})), 500.0));
    assert!(refused.starts_with("drawables[0].animation.keyframes[0].uniforms: "), "{refused}");
}

fn lit_scene(cell: Option<f64>, point: Value) -> Scene3D {
    let k = cell.unwrap_or(1.0);
    let mut props = json!({
        "lighting": {"points": [point]},
        "drawables": [
            {"type": "draw-mesh", "position": {"x": 2.0 * k, "y": 3.0 * k}, "pivot": "center"},
            {"type": "draw-mesh", "position": {"x": 7.0 * k, "y": 5.0 * k, "z": 1}, "pivot": "center"}
        ]
    });
    if let Some(cell) = cell {
        props["pixelsPerUnit"] = json!(cell);
    }
    scene(props).unwrap()
}

#[test]
fn a_point_light_at_a_mesh_position_lands_on_that_mesh() {
    let s = lit_scene(None, json!({"position": [7, 5, 1], "intensity": 2}));
    close(s.lights.points[0].position, origin(s.meshes[1].transform));
}

#[test]
fn control_a_point_light_at_another_position_lands_elsewhere() {
    let s = lit_scene(None, json!({"position": [2, 3, 0]}));
    close(s.lights.points[0].position, origin(s.meshes[0].transform));
    let other = origin(s.meshes[1].transform);
    assert!((s.lights.points[0].position[0] - other[0]).abs() > 1.0);
}

#[test]
fn a_point_light_distance_scales_by_the_cell_and_zero_stays_infinite() {
    let s = lit_scene(
        Some(32.0),
        json!({"position": [224, 160, 1], "distance": 64}),
    );
    close(s.lights.points[0].position, origin(s.meshes[1].transform));
    assert!((s.lights.points[0].distance - 2.0).abs() < TOL);
    let s = lit_scene(Some(32.0), json!({"position": [224, 160, 1]}));
    assert_eq!(s.lights.points[0].distance, 0.0);
}

#[test]
fn a_point_light_casts_shadows_only_when_its_line_says_so() {
    let plain = lit_scene(None, json!({"position": [2, 3, 0]}));
    assert_eq!(plain.lights.points[0].shadow, None);
    let casts = lit_scene(None, json!({"position": [2, 3, 0], "distance": 8, "castShadow": true, "shadowSize": 512, "lightSize": 0.25}));
    let shadow = casts.lights.points[0].shadow.expect("it casts");
    assert_eq!(shadow.map_size, 512);
    assert_eq!(shadow.light_size, 0.25);
    assert_eq!(shadow.far, casts.lights.points[0].distance);
}

#[test]
fn a_point_light_that_casts_shadows_without_a_size_or_a_reach_is_refused() {
    for point in [
        json!({"position": [2, 3, 0], "distance": 8, "castShadow": true}),
        json!({"position": [2, 3, 0], "castShadow": true, "shadowSize": 512}),
        json!({"position": [2, 3, 0], "distance": 8, "castShadow": true, "shadowSize": 100.5}),
        json!({"position": [2, 3, 0], "distance": 8, "lightSize": 0.1}),
    ] {
        let props = json!({"lighting": {"points": [point]}, "drawables": []});
        assert!(scene(props).is_err(), "{point}");
    }
}

fn mesh_pixel(s: &Scene3D, i: usize) -> (f32, f32) {
    let mesh = &s.meshes[i];
    let model = glam::Mat4::from_cols_array(&mesh.transform);
    let (mut lo, mut hi) = (glam::Vec3::splat(f32::MAX), glam::Vec3::splat(f32::MIN));
    for p in &mesh.mesh.positions {
        let w = model.transform_point3(glam::Vec3::from(*p));
        lo = lo.min(w);
        hi = hi.max(w);
    }
    let ndc = orbital_canvas_base::scene3d::camera_view_projection(&s.camera, 800.0 / 600.0)
        .project_point3((lo + hi) / 2.0);
    ((ndc.x + 1.0) * 400.0, (1.0 - ndc.y) * 300.0)
}

fn picked_at(s: &Scene3D, (x, y): (f32, f32)) -> Option<String> {
    orbital_canvas_base::scene3d::ScenePicker::new(s)
        .pick(800.0, 600.0, x, y)
        .and_then(|p| p.id)
}

#[test]
fn a_point_over_a_mesh_picks_its_id_and_empty_background_picks_none() {
    let s = scene(json!({
        "camera": {"mode": "perspective"},
        "drawables": [
            {"type": "draw-mesh", "id": "a", "shape": "box", "position": {"x": 0, "y": 0}},
            {"type": "draw-mesh", "id": "b", "shape": "box", "position": {"x": 6, "y": 0}}
        ]
    }))
    .unwrap();
    assert_eq!(picked_at(&s, mesh_pixel(&s, 0)).as_deref(), Some("a"));
    assert_eq!(picked_at(&s, mesh_pixel(&s, 1)).as_deref(), Some("b"));
    assert_eq!(picked_at(&s, (2.0, 2.0)), None);
}

#[test]
fn a_mesh_without_an_id_reports_its_enclosing_group() {
    let s = scene(json!({
        "camera": {"mode": "perspective"},
        "drawables": [{
            "type": "draw-group", "id": "g", "position": {"x": 0, "y": 0},
            "items": [{"type": "draw-mesh", "shape": "box", "position": {"x": 0, "y": 0}}]
        }]
    }))
    .unwrap();
    assert_eq!(picked_at(&s, mesh_pixel(&s, 0)).as_deref(), Some("g"));
}

#[test]
fn a_top_down_pointer_at_the_rect_centre_meets_the_ground_at_the_camera_target() {
    let s = scene(json!({
        "camera": {"mode": "top-down"},
        "drawables": [
            {"type": "draw-mesh", "id": "a", "shape": "box", "position": {"x": 0, "y": 0}},
            {"type": "draw-mesh", "id": "b", "shape": "box", "position": {"x": 6, "y": 2}}
        ]
    }))
    .unwrap();
    let picked = orbital_canvas_base::scene3d::ScenePicker::new(&s)
        .pick(800.0, 600.0, 400.0, 300.0)
        .unwrap();
    let [gx, gy] = picked.ground.expect("the ray meets the ground");
    let cell = s.interaction.cell;
    let (ex, ey) = (
        s.camera.target[0] / cell + s.interaction.min_x,
        s.camera.target[2] / cell + s.interaction.min_z,
    );
    assert!(
        (gx - ex).abs() < 1e-3 && (gy - ey).abs() < 1e-3,
        "{gx},{gy} != {ex},{ey}"
    );
}

#[test]
fn a_live_scene_keeps_its_still_drawables_and_draws_every_frame_as_a_fresh_mapping_does() {
    let canvas = json!({"type": "canvas", "mode": "3d", "showGrid": false, "drawables": [
        {"type": "draw-group", "id": "still", "position": {"x": 0, "y": 0}, "items": [
            {"type": "draw-mesh", "shape": "box", "position": {"x": 0, "y": 0}}]},
        {"type": "draw-group", "id": "moving", "position": {"x": 2, "y": 0},
            "animation": {"durationMs": 1000, "loop": true, "keyframes": [
                {"at": 0, "offsetX": 0}, {"at": 1, "offsetX": 1}]},
            "items": [{"type": "draw-mesh", "shape": "box", "position": {"x": 0, "y": 0}}]}
    ]});
    let theme = SceneTheme::default();
    let mut still = StillMeshes::default();
    for clock in [250.0, 750.0] {
        let live =
            scene_from_canvas_node_live(&canvas, 800.0, 600.0, &theme, Some(clock), &mut still)
                .unwrap();
        let fresh =
            scene_from_canvas_node_at_epoch(&canvas, 800.0, 600.0, &theme, clock, clock).unwrap();
        assert_eq!(live, fresh, "frame at {clock} ms");
    }
    assert_eq!(
        still.len(),
        1,
        "only the still drawable is kept; control: the moving one is walked each frame"
    );
    let rest = scene_from_canvas_node_live(
        &canvas,
        800.0,
        600.0,
        &theme,
        None,
        &mut StillMeshes::default(),
    )
    .unwrap();
    assert_eq!(
        rest,
        scene_from_canvas_node_themed(&canvas, 800.0, 600.0, &theme).unwrap(),
        "edge: no clock is the rest pose"
    );
}

#[test]
fn a_scene_position_reads_x_y_and_an_optional_z_and_refuses_the_rest_by_name() {
    let pos = |v: Value| scene_pos(&v, "d.position");
    assert_eq!(pos(json!({"x": 1, "y": 2})).unwrap(), [1.0, 2.0, 0.0]);
    assert_eq!(
        pos(json!({"x": 1, "y": 2, "z": null})).unwrap(),
        [1.0, 2.0, 0.0],
        "edge: a null z is no z"
    );
    assert_eq!(
        pos(json!({"x": 1, "y": 2, "z": 3})).unwrap(),
        [1.0, 2.0, 3.0]
    );
    let refused = |v: Value| match pos(v) {
        Err(e) => e.to_string(),
        Ok(p) => panic!("read {p:?}"),
    };
    assert!(
        refused(json!({"x": 1, "y": 2, "w": 3})).contains("d.position.w"),
        "control: an undeclared key"
    );
    assert!(
        refused(json!({"x": null, "y": 2})).contains("d.position.x"),
        "a null x is a missing x"
    );
    assert!(
        refused(json!({"x": "1", "y": 2})).contains("d.position.x"),
        "a text x is no number"
    );
    assert!(refused(json!({"x": 1, "y": 2, "z": "up"})).contains("d.position.z"));
    assert!(
        refused(json!([1, 2])).contains("d.position"),
        "a list is no position"
    );
}

#[test]
fn an_outline_of_width_zero_adds_no_shell() {
    let boxed = |outline: Value| {
        scene(json!({"drawables": [{"type": "draw-mesh", "shape": "box", "position": {"x": 0, "y": 0}, "outline": outline}]}))
            .unwrap()
            .meshes
            .len()
    };
    assert_eq!(boxed(json!({"width": 0})), 1);
    assert_eq!(
        boxed(json!({"width": 0.05})),
        2,
        "control: a shell that stands off draws"
    );
    assert_eq!(boxed(json!({})), 2, "edge: no width is the default width");
}

#[test]
fn a_named_clip_moves_the_scene_unless_a_clock_pins_it() {
    let model = |extra: Value| {
        let mut d = json!({"type": "draw-sprite", "position": {"x": 0, "y": 0}, "asset": {"url": "guard.glb", "dimension": "3d"}});
        for (k, v) in extra.as_object().unwrap() {
            d[k] = v.clone();
        }
        json!({"drawables": [{"type": "draw-group", "position": {"x": 0, "y": 0}, "items": [d]}]})
    };
    assert!(drawable_moves(&model(json!({"animation": "walk"}))));
    assert!(!drawable_moves(&model(json!({}))));
    assert!(!drawable_moves(&model(json!({"animation": ""}))));
    assert!(!drawable_moves(&model(
        json!({"animation": "walk", "clockMs": 120})
    )));
}

#[test]
fn the_shadow_box_follows_the_declared_target_and_half_width() {
    let light = |directional: Value| {
        scene(json!({"lighting": {"directional": directional}}))
            .unwrap()
            .lights
            .directional
            .unwrap()
    };
    let plain = light(json!({}));
    assert_eq!((plain.target, plain.shadow.unwrap().extent), ([0.0; 3], 5.0));
    let moved = light(json!({"target": [1, 0, 2], "shadowExtent": 12}));
    assert_eq!(moved.target, [1.0, 0.0, 2.0]);
    assert_eq!(moved.shadow.unwrap().extent, 12.0);
    assert_eq!(moved.position, plain.position);
    assert!(scene(json!({"lighting": {"directional": {"shadowExtent": 0}}})).is_err());
}

#[test]
fn fog_and_a_gradient_background_are_read_only_when_declared() {
    let plain = scene(json!({})).unwrap();
    assert_eq!((plain.fog, plain.sky), (None, None));
    let made = scene(json!({
        "fog": {"color": "#ffffff", "near": 2, "far": 10},
        "background": {"top": "#ff0000", "bottom": "#0000ff"}
    }))
    .unwrap();
    let fog = made.fog.unwrap();
    assert_eq!((fog.color, fog.near, fog.far), ([1.0; 3], 2.0, 10.0));
    let sky = made.sky.unwrap();
    assert_eq!((sky.top, sky.bottom), ([1.0, 0.0, 0.0, 1.0], [0.0, 0.0, 1.0, 1.0]));
    assert!(scene(json!({"fog": {"color": "#ffffff", "near": 5, "far": 5}})).is_err());
    assert!(scene(json!({"background": {"top": "#ffffff"}})).is_err());
    assert!(scene(json!({
        "backgroundColor": "#000000",
        "background": {"top": "#ffffff", "bottom": "#000000"}
    }))
    .is_err());
}

fn burst(orientation: Option<&str>) -> Value {
    let mut node = json!({
        "type": "draw-emitter", "position": {"x": 2, "y": 3, "z": 1}, "rate": 0, "burst": 3,
        "lifetime": 1, "speed": [1, 1], "spread": [0, 0], "seed": 7, "over": {},
        "template": [{"type": "draw-shape", "shape": "ellipse", "radiusX": 0.2, "fill": "#ff0000",
            "position": {"x": 0, "y": 0}}]
    });
    if let Some(o) = orientation {
        node["orientation"] = json!(o);
    }
    node
}

#[test]
fn an_emitter_draws_its_particles_facing_the_camera_or_flat_on_the_floor() {
    let drawn = |orientation| {
        scene_at(json!({"drawables": [burst(orientation)]}), 500.0).unwrap()
    };
    let column = |m: &MeshInstance, i: usize| {
        [m.transform[i * 4], m.transform[i * 4 + 1], m.transform[i * 4 + 2]]
    };
    let floor = drawn(Some("floor"));
    assert_eq!(floor.meshes.len(), 3);
    assert!(floor.animated);
    close(column(&floor.meshes[0], 3), [2.5, 1.02, 3.0]);
    close(column(&floor.meshes[0], 2), [0.0, 1.0, 0.0]);
    assert!(floor.meshes[0].material.is_transparent());

    let facing = drawn(None);
    let camera = facing.camera;
    let back = glam::Vec3::from(camera.eye) - glam::Vec3::from(camera.target);
    close(column(&facing.meshes[0], 2), back.normalize().to_array());
    assert!(drawable_moves(&burst(None)));
    assert!(scene(json!({"drawables": [burst(Some("wall"))]})).is_err());
}

#[test]
fn a_held_drawable_is_walked_once_and_every_scene_naming_it_draws_as_one_carrying_it() {
    use orbital_canvas_base::scene_doc::{HeldPart, HELD_DRAWABLE};
    use std::sync::Arc;
    let house = json!({"type": "draw-group", "id": "house", "position": {"x": 0, "y": 0}, "items": [
        {"type": "draw-mesh", "shape": "box", "position": {"x": 0, "y": 0}, "material": {"kind": "standard", "color": "#C9A468"}}]});
    let tree = json!({"type": "draw-mesh", "id": "tree", "shape": "sphere", "position": {"x": 4, "y": 3}});
    let walker = |x: f64| json!({"type": "draw-mesh", "id": "walker", "shape": "box", "position": {"x": x, "y": 1}});
    let canvas = |drawables: Value| json!({"type": "canvas", "mode": "3d", "showGrid": false, "drawables": drawables});
    let held = HeldScene {
        parts: Arc::new([(1, HeldPart::Drawable(Arc::new(house.clone()))), (2, HeldPart::Drawable(Arc::new(tree.clone())))].into()),
        ..HeldScene::default()
    };
    let named = |id: u64| json!({ HELD_DRAWABLE: id });
    let theme = SceneTheme::default();
    let draw = |canvas: &Value| {
        scene_from_canvas_node_live(canvas, 800.0, 600.0, &theme, None, &mut StillMeshes::holding(held.clone()))
    };
    let kept = || held.meshes.lock().unwrap().reused;
    for (x, reused, what) in [
        (1.0, 0, "the first scene walks them"),
        (2.0, 2, "one that moves leaves them as they were drawn"),
        (9.0, 2, "one that widens the scene moves nothing else"),
        (-3.0, 0, "edge: one that moves the scene's own corner moves everything"),
    ] {
        let by_name = draw(&canvas(json!([named(1), walker(x), named(2)]))).unwrap();
        let carried = scene_from_canvas_node_themed(&canvas(json!([house, walker(x), tree])), 800.0, 600.0, &theme).unwrap();
        assert_eq!(by_name, carried, "{what}");
        assert_eq!(kept(), reused, "{what}");
    }
    draw(&canvas(json!([named(1), walker(9.0)]))).unwrap();
    assert_eq!(held.meshes.lock().unwrap().len(), 1, "one no scene names any more is let go");
    let refused = draw(&canvas(json!([named(3)]))).unwrap_err().to_string();
    assert!(refused.contains("held drawable 3"), "one the canvas does not hold is refused by name: {refused}");
}

#[test]
fn a_mesh_takes_its_copies_or_its_points_from_a_program() {
    let buffer = json!({"id": 7, "device": 1});
    let cube = |extra: Value| {
        let mut mesh = json!({"type": "draw-mesh", "shape": "box", "position": {"x": 0, "y": 0}});
        mesh.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
        scene(json!({"drawables": [mesh]}))
    };
    let made = cube(json!({"copies": {"buffer": buffer, "offset": 64, "count": 5000}})).unwrap();
    let copies = made.meshes[0].copies.as_deref().unwrap();
    let CopyRows::Program(at) = &copies.at else { panic!("{copies:?}") };
    assert_eq!((at.id, at.offset, copies.count), (7, 64, 5000));
    assert!(made.animated, "the program moves the copies while the scene stays as declared");
    assert!(!cube(json!({})).unwrap().animated, "control");
    let sheet = json!({"shape": "polyhedron", "vertices": [[0, 0, 0], [1, 0, 0], [0, 1, 0]], "faces": [[0, 1, 2]],
        "points": {"buffer": buffer, "offset": 0}});
    assert_eq!(cube(sheet).unwrap().meshes[0].points.unwrap().id, 7);
    let cloth = cube(json!({"shape": "plane", "segments": 127, "points": {"buffer": buffer, "offset": 0}})).unwrap();
    let (mesh, up) = (&cloth.meshes[0].mesh, &cloth.meshes[0].transform);
    assert_eq!((mesh.positions.len(), mesh.indices.len()), (128 * 128, 127 * 127 * 6));
    assert!((up[5] - 1.0).abs() < 1e-6, "the program's y stays up: {up:?}");
    for (extra, field) in [
        (json!({"copies": {"buffer": buffer, "offset": 64}}), "copies.count"),
        (json!({"copies": {"buffer": buffer, "offset": 2, "count": 1}}), "copies.offset"),
        (json!({"copies": {"buffer": {}, "offset": 0, "count": 1}}), "copies.buffer"),
        (json!({"points": {"buffer": buffer, "offset": 0}}), "points"),
        (json!({"shape": "plane", "segments": 8}), "segments"),
        (json!({"copies": {"buffer": buffer, "offset": 0, "count": 1}, "outline": {"color": "#fff", "width": 0.1}}), "outline"),
    ] {
        let refused = cube(extra).unwrap_err();
        assert!(format!("{refused:?}").contains(field), "{field}: {refused:?}");
    }
}

#[test]
fn a_mesh_takes_the_places_of_its_copies_from_the_scene_itself() {
    let cube = |copies: Value| {
        scene(json!({"drawables": [{"type": "draw-mesh", "shape": "box", "position": {"x": 0, "y": 0}, "copies": copies}]}))
    };
    let two: Vec<f64> = (0..32).map(|i| f64::from(i) * 0.5).collect();
    let made = cube(json!({ "places": two })).unwrap();
    let copies = made.meshes[0].copies.as_deref().unwrap();
    let CopyRows::Given(bits) = &copies.at else { panic!("{copies:?}") };
    assert_eq!((copies.count, copies.whole), (2, true));
    assert_eq!(f32::from_bits(bits[31]), 15.5);
    assert!(!made.animated, "copies that stay need no new frame");
    for (copies, field) in [
        (json!({"places": [1, 2, 3]}), "copies.places"),
        (json!({"places": "many"}), "copies.places"),
        (json!({"places": [], "count": 3}), "copies"),
    ] {
        let refused = message(cube(copies));
        assert!(refused.contains(field), "{field}: {refused}");
    }
}

fn laid(material: Value) -> Result<Scene3D, CanvasSceneError> {
    scene(json!({"drawables": [{"type": "draw-mesh", "position": {"x": 0, "y": 0}, "material": material}]}))
}

#[test]
fn a_material_lays_its_pictures_by_size_with_a_second_layer_over_it() {
    let s = laid(json!({
        "map": "rock.jpg", "normalMap": "rock-n.jpg", "normalScale": 0.8, "surfaceMap": "rock-s.jpg",
        "occlusion": 0.9, "tile": 2.5, "vary": true,
        "over": {"map": "sand.jpg", "normalMap": "sand-n.jpg", "surfaceMap": "sand-s.jpg",
            "color": "#ff0000", "tile": 1.5, "cover": 0.4, "patch": 3, "lies": true}
    }))
    .unwrap();
    let m = &s.meshes[0].material;
    assert_eq!(
        (&m.normal_map, m.surface_map.as_deref(), m.occlusion, m.lay),
        (
            &Some(NormalMap { map: "rock-n.jpg".into(), scale: 0.8 }),
            Some("rock-s.jpg"),
            0.9,
            Some(Lay { tile: 2.5, vary: true })
        )
    );
    assert_eq!(
        m.over,
        Some(Over {
            map: Some("sand.jpg".into()),
            normal_map: Some("sand-n.jpg".into()),
            surface_map: Some("sand-s.jpg".into()),
            color: [1.0, 0.0, 0.0],
            tile: 1.5,
            cover: 0.4,
            patch: 3.0,
            lies: true,
        })
    );
    let plain = laid(json!({"map": "rock.jpg"})).unwrap();
    let m = &plain.meshes[0].material;
    assert_eq!(
        (&m.normal_map, &m.surface_map, m.occlusion, m.lay, &m.over),
        (&None, &None, 0.0, None, &None),
        "control: nothing unless asked for"
    );
}

#[test]
fn a_picture_field_that_would_do_nothing_is_refused_by_name() {
    let over = json!({"tile": 1, "cover": 0.5, "patch": 2});
    for (material, field) in [
        (json!({"normalScale": 1}), "normalScale"),
        (json!({"occlusion": 1}), "occlusion"),
        (json!({"vary": true}), "vary"),
        (json!({"over": over.clone()}), "over"),
        (json!({"tile": 0}), "tile"),
        (json!({"surfaceMap": "s.jpg", "occlusion": 1.5}), "occlusion"),
        (json!({"tile": 1, "over": {"tile": 1, "cover": 0.5}}), "over.patch"),
        (json!({"tile": 1, "over": {"tile": 1, "patch": 1, "cover": 2}}), "over.cover"),
        (json!({"kind": "basic", "map": "a.jpg", "tile": 1}), "tile"),
    ] {
        let said = message(laid(material.clone()));
        assert!(
            said.starts_with(&format!("drawables[0].material.{field}: ")),
            "{material}: {said}"
        );
    }
}

#[test]
fn the_light_around_a_scene_may_come_from_a_picture() {
    let lit = |environment: Value| {
        scene(json!({"drawables": [], "lighting": {"environment": environment}}))
    };
    assert_eq!(
        lit(json!({"map": "noon.jpg", "strength": 1.4, "turn": 0.5}))
            .unwrap()
            .environment,
        Some(EnvironmentKind::Picture { map: "noon.jpg".into(), strength: 1.4, turn: 0.5 })
    );
    assert_eq!(lit(json!("room")).unwrap().environment, Some(EnvironmentKind::Room));
    assert_eq!(lit(json!("none")).unwrap().environment, None);
    for (bad, field) in [
        (json!({}), "environment.map"),
        (json!({"map": "a.jpg", "strength": 0}), "environment.strength"),
        (json!({"map": "a.jpg", "wide": 1}), "environment.wide"),
        (json!("beach"), "environment"),
    ] {
        let said = message(lit(bad));
        assert!(said.starts_with(&format!("canvas.lighting.{field}: ")), "{said}");
    }
}

#[test]
fn air_focus_and_grade_come_with_the_post_settings() {
    use orbital_canvas_base::scene3d::model::{AirSettings, FocusSettings, GradeSettings};
    let post = |post: Value| scene(json!({"drawables": [], "post": post}));
    let set = post(json!({
        "air": {"color": "#ffffff", "dense": 0.02, "height": 3, "shafts": 1.5},
        "focus": {"at": 6, "range": 2, "blur": 8},
        "grade": {"contrast": 1.1, "shade": "#ffffff"}
    }))
    .unwrap()
    .post
    .unwrap();
    assert_eq!(
        set.air,
        Some(AirSettings { color: [1.0; 3], dense: 0.02, base: 0.0, height: 3.0, shafts: 1.5, reach: 120.0 })
    );
    assert_eq!(set.focus, Some(FocusSettings { at: 6.0, range: 2.0, blur: 8.0 }));
    assert_eq!(
        set.grade,
        Some(GradeSettings { exposure: 1.0, contrast: 1.1, saturation: 1.0, shade: [1.0; 3], light: [1.0; 3] })
    );
    for (bad, field) in [
        (json!({"air": {"color": "#ffffff", "height": 3}}), "air.dense"),
        (json!({"air": {"color": "#ffffff", "dense": 1, "height": 0}}), "air.height"),
        (json!({"focus": {"at": 0, "blur": 1}}), "focus.at"),
        (json!({"grade": {"contrast": 0}}), "grade.contrast"),
    ] {
        let said = message(post(bad));
        assert!(said.starts_with(&format!("canvas.post.{field}: ")), "{said}");
    }
}

#[test]
fn ink_comes_with_the_post_settings_and_says_what_is_wrong() {
    use orbital_canvas_base::scene3d::model::InkSettings;
    let post = |post: Value| scene(json!({"drawables": [], "post": post}));
    let ink = |ink: Value| post(json!({"ink": ink}));
    assert_eq!(
        ink(json!({"color": "#000000", "width": 2, "tones": 3, "hatch": 0.5})).unwrap().post.unwrap().ink,
        Some(InkSettings { color: [0.0; 3], width: 2.0, detail: 0.0, paint: 0.0, tones: 3.0, hatch: 0.5 })
    );
    for (wrong, field) in [
        (json!({"width": 2}), "color"),
        (json!({"color": "#000000"}), "width"),
        (json!({"color": "#000000", "width": 2, "tones": 1}), "tones"),
        (json!({"color": "#000000", "width": 2, "hatch": 1.5}), "hatch"),
        (json!({"color": "#000000", "width": 2, "detail": -1}), "detail"),
    ] {
        let said = message(ink(wrong));
        assert!(said.starts_with(&format!("canvas.post.ink.{field}: ")), "{said}");
    }
    let own = |wgsl: &str| ink(json!({"color": "#000000", "width": 2, "wgsl": wgsl}));
    let calm = "fn draw(at: vec2<f32>) -> vec4<f32> { return mix(seen_at(at), vec4<f32>(lens.ink.rgb, 1.0), line_at(at)); }";
    assert_eq!(own(calm).unwrap().drawing.unwrap().as_str(), calm);
    assert!(ink(json!({"color": "#000000", "width": 2})).unwrap().drawing.is_none(), "control: none is stated");
    for wrong in ["fn other() -> f32 { return 1.0; }", "fn draw(at: vec2<f32>) -> vec4<f32> { return nothing; }"] {
        let said = message(own(wrong));
        assert!(said.starts_with("canvas.post.ink.wgsl: "), "{said}");
    }
    let both = message(post(json!({"ink": {"color": "#000000", "width": 2}, "focus": {"at": 6, "blur": 8}})));
    assert!(both.starts_with("canvas.post.ink: "), "{both}");
}

#[test]
fn surfaces_light_each_other_where_a_box_says_so() {
    let lit = |bounce: Value| scene(json!({"drawables": [], "lighting": {"bounce": bounce}}));
    let set = lit(json!({"from": [1, 2, 3], "to": [-1, 0, -3], "points": [3, 2, 4]})).unwrap().lights.bounce.unwrap();
    assert!((0..3).all(|i| set.high[i] > set.low[i]), "{set:?}");
    assert_eq!(set.points, [3, 2, 4]);
    for (wrong, field) in [
        (json!({"to": [1, 1, 1], "points": [2, 2, 2]}), "from"),
        (json!({"from": [0, 0, 0], "to": [1, 0, 1], "points": [2, 2, 2]}), "to"),
        (json!({"from": [0, 0, 0], "to": [1, 1, 1], "points": [1, 2, 2]}), "points"),
        (json!({"from": [0, 0, 0], "to": [1, 1, 1], "points": [16, 16, 2]}), "points"),
    ] {
        let said = message(lit(wrong));
        assert!(said.starts_with(&format!("canvas.lighting.bounce.{field}: ")), "{said}");
    }
}

#[test]
fn a_steady_picture_states_its_share_of_the_ones_before() {
    let post = |steady: Value| scene(json!({"drawables": [], "post": {"steady": steady}}));
    assert_eq!(post(json!(0.9)).unwrap().post.unwrap().steady, Some(0.9));
    for wrong in [0, 1] {
        assert!(message(post(json!(wrong))).starts_with("canvas.post.steady: "));
    }
}

#[test]
fn corner_shadows_come_with_the_post_settings() {
    use orbital_canvas_base::scene3d::model::OcclusionSettings;
    let post = |occlusion: Value| scene(json!({"drawables": [], "post": {"occlusion": occlusion}}));
    assert_eq!(
        post(json!({"radius": 0.8, "strength": 1.2})).unwrap().post.unwrap().occlusion,
        Some(OcclusionSettings { radius: 0.8, strength: 1.2 })
    );
    assert!(message(post(json!({"radius": 0}))).starts_with("canvas.post.occlusion.radius: "));
}
