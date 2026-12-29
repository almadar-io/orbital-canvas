use super::fixtures::*;
use super::*;
use serde_json::json;

fn close(a: [f32; 3], b: [f32; 3]) {
    for i in 0..3 {
        assert!((a[i] - b[i]).abs() < 1e-4, "{a:?} != {b:?}");
    }
}

#[test]
fn a_glb_loads_its_mesh_material_skin_clip_and_embedded_image() {
    let model =
        Model::from_glb(&rig(rig_material()), "https://cdn.test/3d/units/knight.glb").unwrap();
    assert_eq!(model.clips.len(), 1);
    assert_eq!(
        (model.clips[0].name.as_str(), model.clips[0].duration),
        ("Walk", 1.0)
    );
    assert_eq!(model.clip_index("Walk"), Some(0));
    assert_eq!(
        model.clip_index("walk"),
        Some(0),
        "case-insensitive fallback"
    );
    assert_eq!(
        model.clip_index("run"),
        None,
        "control: an unknown clip plays nothing"
    );
    assert_eq!(model.images.len(), 1);
    assert_eq!(
        model.images[0].key,
        "https://cdn.test/3d/units/knight.glb#gltf-image-0"
    );
    assert_eq!(model.images[0].mime, "image/png");

    let rest = model.pose(None, 0.0).unwrap();
    assert_eq!(rest.len(), 1);
    let m = &rest[0].material;
    assert_eq!(m.color, [1.0, 0.5, 0.25]);
    assert_eq!((m.metalness, m.roughness, m.opacity), (0.2, 0.7, 1.0));
    assert_eq!(
        m.map.as_deref(),
        Some("https://cdn.test/3d/units/knight.glb#gltf-image-0")
    );
    assert!(!m.flat_shading);
    close(rest[0].posed().unwrap().positions[2], [0.0, 1.0, 0.0]);
    assert!(rest[0].cast_shadow && rest[0].receive_shadow);
    let (lo, hi) = model.rest_bounds().unwrap();
    close(lo.to_array(), [0.0, 0.0, 0.0]);
    close(hi.to_array(), [1.0, 1.0, 0.0]);
}

#[test]
fn posing_plays_the_clip_through_the_skin() {
    let model = Model::from_glb(&rig(rig_material()), "m.glb").unwrap();
    let posed = model.pose(Some(0), 0.5).unwrap();
    let p = &posed[0].posed().unwrap().positions;
    close(p[0], [0.0, 0.0, 0.0]);
    close(p[1], [1.0, 0.0, 0.0]);
    // (0,1,0) relative to joint 1 is (-1,1,0); turned 45 degrees it is (-sqrt2, 0, 0); back at x = 1
    close(p[2], [1.0 - std::f32::consts::SQRT_2, 0.0, 0.0]);
    let looped = model.pose(Some(0), 1.5).unwrap();
    close(looped[0].posed().unwrap().positions[2], p[2]);
    let control = model.pose(None, 0.5).unwrap();
    close(control[0].posed().unwrap().positions[2], [0.0, 1.0, 0.0]);
}

#[test]
fn a_face_takes_the_named_shapes_and_keeps_the_others_at_rest() {
    let model = Model::from_glb(&face_rig(), "m.glb").unwrap();
    assert_eq!(model.shape_names(), ["open", "wide"]);
    let face = |named: &[(&str, f32)]| {
        let mut posed = model.pose(None, 0.0).unwrap();
        model.shape(&mut posed, named).unwrap();
        posed[0].posed().unwrap().into_owned()
    };
    let rest = face(&[]);
    close(rest.positions[1], [2.0, 0.0, 0.0]);
    close(rest.positions[2], [0.0, 1.0, 0.0]);
    let open = face(&[("open", 0.5)]);
    close(open.positions[1], [2.0, 0.0, 0.0]);
    close(open.positions[2], [0.0, 1.5, 0.0]);
    let wide = face(&[("wide", 1.0), ("open", 0.0)]);
    close(wide.positions[1], [3.0, 0.0, 0.0]);
    close(wide.normals[1], [1.0, 0.0, 0.0]);
    close(wide.normals[0], [0.0, 0.0, 1.0]);
}

#[test]
fn an_accessor_without_a_buffer_view_is_all_zeros() {
    let (mut json, bin) = face_rig_parts();
    let zeros = json!({"componentType": 5126, "count": 3, "type": "VEC3", "min": [0, 0, 0], "max": [0, 0, 0]});
    let at = json["accessors"].as_array().unwrap().len();
    json["accessors"].as_array_mut().unwrap().push(zeros);
    json["meshes"][0]["primitives"][0]["targets"][0]["NORMAL"] = json!(at);
    let model = Model::from_glb(&glb(&json, &bin), "m.glb").unwrap();
    let mut posed = model.pose(None, 0.0).unwrap();
    model.shape(&mut posed, &[("open", 1.0), ("wide", 0.0)]).unwrap();
    let face = posed[0].posed().unwrap();
    close(face.positions[2], [0.0, 2.0, 0.0]);
    close(face.normals[2], [0.0, 0.0, 1.0]);
}

#[test]
fn a_shaped_face_follows_its_bones() {
    let model = Model::from_glb(&face_rig(), "m.glb").unwrap();
    let play = Play { clip: 0, elapsed: 1.0, once: true, fade: 0.0 };
    let mut posed = model.pose_playing(&play, None).unwrap();
    model.shape(&mut posed, &[("open", 1.0), ("wide", 0.0)]).unwrap();
    // (0,2,0) relative to joint 1 is (-1,2,0); a quarter turn makes it (-2,-1,0); back at x = 1
    close(posed[0].posed().unwrap().positions[2], [-1.0, -1.0, 0.0]);
}

#[test]
fn a_skinned_mesh_is_placed_by_its_bones_alone_wherever_its_node_hangs() {
    let (mut json, bin) = face_rig_parts();
    let plain = Model::from_glb(&glb(&json, &bin), "m.glb").unwrap();
    json["nodes"][0]["translation"] = json!([0.0, 3.0, 0.0]);
    json["nodes"][0]["scale"] = json!([2.0, 2.0, 2.0]);
    let moved = Model::from_glb(&glb(&json, &bin), "m.glb").unwrap();
    let at = |model: &Model| model.pose(Some(0), 0.5).unwrap().remove(0);
    // a program's bones replace the pose, so the instance itself must not add the node's place
    assert_eq!(at(&moved).transform, at(&plain).transform);
    assert_eq!(at(&moved).pose, at(&plain).pose);
    assert_eq!(moved.rest_bounds(), plain.rest_bounds());
}

#[test]
fn a_shape_the_model_does_not_have_is_refused_by_name() {
    let model = Model::from_glb(&face_rig(), "m.glb").unwrap();
    let mut posed = model.pose(None, 0.0).unwrap();
    let refused = model.shape(&mut posed, &[("frown", 1.0)]).unwrap_err().to_string();
    assert!(refused.contains("frown") && refused.contains("open"), "{refused}");
}

#[test]
fn control_shapes_without_names_and_weights_on_a_node_are_refused() {
    let refused = |change: fn(&mut serde_json::Value)| {
        let (mut json, bin) = face_rig_parts();
        change(&mut json);
        Model::from_glb(&glb(&json, &bin), "m.glb").unwrap_err().to_string()
    };
    let unnamed = refused(|json| json["meshes"][0]["extras"] = json!({}));
    assert!(unnamed.contains("meshes[0].extras.targetNames"), "{unnamed}");
    let short = refused(|json| json["meshes"][0]["extras"] = json!({"targetNames": ["open"]}));
    assert!(short.contains("meshes[0].extras.targetNames"), "{short}");
    let node = refused(|json| json["nodes"][0]["weights"] = json!([1.0, 0.0]));
    assert!(node.contains("nodes[0].weights"), "{node}");
}

#[test]
fn a_model_without_shapes_keeps_its_shared_mesh() {
    let model = Model::from_glb(&rig(rig_material()), "m.glb").unwrap();
    let mut posed = model.pose(None, 0.0).unwrap();
    let before = posed[0].mesh.key();
    model.shape(&mut posed, &[]).unwrap();
    assert_eq!(posed[0].mesh.key(), before);
    assert!(model.shape_names().is_empty());
}

#[test]
fn a_clip_played_once_starts_at_its_first_key_and_holds_its_last() {
    let model = Model::from_glb(&rig(rig_material()), "m.glb").unwrap();
    let tip = |elapsed: f64, once: bool| {
        let play = Play { clip: 0, elapsed, once, fade: 0.0 };
        model.pose_playing(&play, None).unwrap()[0].posed().unwrap().positions[2]
    };
    close(tip(0.0, true), [0.0, 1.0, 0.0]);
    close(tip(0.5, true), [1.0 - std::f32::consts::SQRT_2, 0.0, 0.0]);
    close(tip(9.0, true), tip(1.0, true));
    close(tip(1.5, false), tip(0.5, true));
    assert!((tip(1.5, true)[0] - tip(0.5, true)[0]).abs() > 1e-3, "control: once does not loop");
}

#[test]
fn a_clip_takes_over_from_the_one_before_it_over_its_fade() {
    let model = Model::from_glb(&rig(rig_material()), "m.glb").unwrap();
    let from = Play { clip: 0, elapsed: 0.5, once: true, fade: 0.0 };
    let tip = |elapsed: f64, fade: f64, from: Option<&Play>| {
        let play = Play { clip: 0, elapsed, once: true, fade };
        model.pose_playing(&play, from).unwrap()[0].posed().unwrap().positions[2]
    };
    close(tip(0.0, 0.1, Some(&from)), tip(0.5, 0.0, None));
    close(tip(0.1, 0.1, Some(&from)), tip(0.1, 0.0, None));
    close(tip(0.0, 0.0, Some(&from)), tip(0.0, 0.0, None));
}

#[test]
fn a_clip_on_a_browser_clock_keeps_its_fraction_of_a_second() {
    let model = Model::from_glb(&rig(rig_material()), "m.glb").unwrap();
    let half = model.pose(Some(0), 0.5).unwrap();
    // a page clock in epoch seconds: in f32 it has no fraction left and every frame drew one pose
    let wall = model.pose(Some(0), 1_797_613_000.5).unwrap();
    close(
        wall[0].posed().unwrap().positions[2],
        half[0].posed().unwrap().positions[2],
    );
    let control = model.pose(Some(0), 1_797_613_000.0).unwrap();
    assert_ne!(
        control[0].posed().unwrap().positions[2],
        wall[0].posed().unwrap().positions[2]
    );
}

#[test]
fn the_clip_fades_in_from_the_rest_pose() {
    let model = Model::from_glb(&rig(rig_material()), "m.glb").unwrap();
    let start = model.pose(Some(0), 0.0).unwrap();
    close(start[0].posed().unwrap().positions[2], [0.0, 1.0, 0.0]);
    // at 0.05 s the clip is 4.5 degrees in and weighs a third: 1.5 degrees about joint 1
    let early = model.pose(Some(0), 0.05).unwrap();
    let a = 1.5f32.to_radians();
    let (s, c) = a.sin_cos();
    close(
        early[0].posed().unwrap().positions[2],
        [1.0 - c - s, -s + c, 0.0],
    );
}

#[test]
fn urls_resolve_like_three() {
    assert_eq!(asset_root("https://h/3d/units/a.glb"), "https://h/3d/");
    assert_eq!(asset_root("https://h/models/a.glb"), "https://h/models/");
    assert_eq!(asset_root("a.glb"), "");
    assert_eq!(
        resolve_url("Textures/c.png", "https://h/3d/"),
        "https://h/3d/Textures/c.png"
    );
    assert_eq!(resolve_url("/c.png", "https://h/3d/"), "https://h/c.png");
    assert_eq!(resolve_url("//x/c.png", "https://h/3d/"), "//x/c.png");
    assert_eq!(
        resolve_url("data:image/png;base64,AA", "p/"),
        "data:image/png;base64,AA"
    );
    assert_eq!(resolve_url("", "p/"), "");
}

fn channel(
    property: Property,
    interpolation: Interpolation,
    times: &[f32],
    values: &[f32],
) -> Channel {
    Channel {
        node: 0,
        property,
        interpolation,
        times: times.to_vec(),
        values: values.to_vec(),
    }
}

#[test]
fn interpolation_matches_the_mixer() {
    let linear = channel(
        Property::Translation,
        Interpolation::Linear,
        &[0.0, 2.0],
        &[0.0, 0.0, 0.0, 4.0, 2.0, 0.0],
    );
    assert_eq!(linear.sample(0.5), vec![1.0, 0.5, 0.0]);
    assert_eq!(
        linear.sample(-1.0),
        vec![0.0, 0.0, 0.0],
        "before the first key"
    );
    assert_eq!(
        linear.sample(9.0),
        vec![4.0, 2.0, 0.0],
        "after the last key"
    );
    let step = channel(
        Property::Scale,
        Interpolation::Step,
        &[0.0, 1.0],
        &[1.0, 1.0, 1.0, 2.0, 2.0, 2.0],
    );
    assert_eq!(step.sample(0.99), vec![1.0, 1.0, 1.0]);
    assert_eq!(step.sample(1.0), vec![2.0, 2.0, 2.0]);
    // keys [in, value, out]: value 0 -> 1, out-tangent 2 at the first key, in-tangent 0 at the second
    let cubic = channel(
        Property::Translation,
        Interpolation::CubicSpline,
        &[0.0, 1.0],
        &[
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0,
            0.0,
        ],
    );
    let v = cubic.sample(0.5);
    assert!((v[0] - 0.75).abs() < 1e-6, "{v:?}");
    assert_eq!(cubic.sample(1.0), vec![1.0, 0.0, 0.0]);
    let s = std::f32::consts::FRAC_1_SQRT_2;
    let rot = channel(
        Property::Rotation,
        Interpolation::Linear,
        &[0.0, 1.0],
        &[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, s, s],
    );
    let q = rot.sample(0.5);
    let half = std::f32::consts::FRAC_PI_8;
    assert!(
        (q[2] - half.sin()).abs() < 1e-6 && (q[3] - half.cos()).abs() < 1e-6,
        "{q:?}"
    );
}

#[test]
fn clip_time_loops_like_loop_repeat() {
    let clip = Clip {
        name: "a".into(),
        duration: 1.0,
        channels: vec![],
    };
    assert_eq!(clip.time(0.25), 0.25);
    assert_eq!(clip.time(1.25), 0.25);
    assert_eq!(clip.time(1.0), 0.0);
}

#[test]
fn control_undrawn_material_features_error_by_name_and_garbage_is_invalid() {
    let blended = Model::from_glb(&rig(json!({"alphaMode": "BLEND"})), "m.glb").unwrap_err();
    assert_eq!(
        blended,
        GltfError::Unsupported {
            field: "glTF materials[0].alphaMode BLEND (three's transparent pass without depth writes)".into(),
            why: "not yet drawn by orbital-canvas".into()
        }
    );
    let plain = Model::from_glb(&rig(json!({})), "m.glb").unwrap();
    let m = &plain.pose(None, 0.0).unwrap()[0].material;
    assert_eq!(
        (m.color, m.metalness, m.roughness, m.map.clone()),
        ([1.0; 3], 1.0, 1.0, None)
    );
    assert!(matches!(
        Model::from_glb(b"not a glb", "m.glb"),
        Err(GltfError::Invalid(_))
    ));
}

#[test]
fn glass_lets_through_what_its_file_says() {
    let read = |material| {
        let (mut file, bin) = rig_parts(material);
        file["extensionsUsed"] = json!(["KHR_materials_transmission"]);
        Model::from_glb(&glb(&file, &bin), "m.glb").map(|model| {
            let material = model.pose(None, 0.0).unwrap()[0].material.clone();
            (material.kind, material.transmission)
        })
    };
    let glass = json!({"extensions": {"KHR_materials_transmission": {"transmissionFactor": 0.95}}});
    assert!(matches!(read(glass), Ok((MaterialKind::Physical, t)) if t == 0.95));
    assert!(matches!(read(json!({})), Ok((MaterialKind::Standard, t)) if t == 0.0), "control: a plain material");
    let pictured = json!({"extensions": {"KHR_materials_transmission": {"transmissionTexture": {"index": 0}}}});
    assert!(matches!(read(pictured), Err(GltfError::Unsupported { .. })), "a picture of it is not drawn yet");
}

#[test]
fn a_glow_is_as_strong_as_its_file_says() {
    let read = |material, used: &str| {
        let (mut file, bin) = rig_parts(material);
        file["extensionsUsed"] = json!([used]);
        Model::from_glb(&glb(&file, &bin), "m.glb").map(|model| {
            let material = model.pose(None, 0.0).unwrap()[0].material.clone();
            (material.emissive, material.emissive_intensity)
        })
    };
    let known = "KHR_materials_emissive_strength";
    let lamp = json!({"emissiveFactor": [1.0, 0.5, 0.0], "extensions": {known: {"emissiveStrength": 6.0}}});
    assert_eq!(read(lamp.clone(), known).unwrap(), ([1.0, 0.5, 0.0], 6.0));
    let plain = json!({"emissiveFactor": [1.0, 0.5, 0.0]});
    assert_eq!(read(plain, known).unwrap(), ([1.0, 0.5, 0.0], 1.0), "control: no strength is one");
    assert!(matches!(read(lamp, "KHR_materials_sheen"), Err(GltfError::Unsupported { .. })), "control: others stay refused");
}

#[test]
fn a_masked_material_cuts_out_what_its_alpha_covers_less_than_its_cutoff() {
    let cut = |material| {
        let model = Model::from_glb(&rig(material), "m.glb").unwrap();
        let material = model.pose(None, 0.0).unwrap()[0].material.clone();
        (material.alpha_test, material.is_transparent())
    };
    assert_eq!(cut(json!({"alphaMode": "MASK"})), (0.5, false), "glTF's own cutoff");
    assert_eq!(cut(json!({"alphaMode": "MASK", "alphaCutoff": 0.25})), (0.25, false));
    let faint = json!({"alphaMode": "MASK", "pbrMetallicRoughness": {"baseColorFactor": [1.0, 1.0, 1.0, 0.8]}});
    assert_eq!(cut(faint), (0.625, false), "the factor's alpha counts before the test");
    assert_eq!(cut(json!({"alphaCutoff": 0.25})), (0.0, false), "control: an opaque material cuts nothing");
}

#[test]
fn a_materials_surface_pictures_are_read_and_registered_with_the_model() {
    let detailed = Model::from_glb(
        &rig(json!({
            "normalTexture": {"index": 0, "scale": 0.5},
            "pbrMetallicRoughness": {"metallicRoughnessTexture": {"index": 0}, "roughnessFactor": 0.8}
        })),
        "detail.glb",
    )
    .unwrap();
    let key = detailed.images[0].key.clone();
    let m = &detailed.pose(None, 0.0).unwrap()[0].material;
    assert_eq!(
        m.normal_map,
        Some(NormalMap {
            map: key.clone(),
            scale: 0.5
        })
    );
    assert_eq!((m.surface_map.clone(), m.roughness), (Some(key.clone()), 0.8));
    assert_eq!(detailed.map_urls(), vec![key]);
    let plain = Model::from_glb(&rig(json!({})), "m.glb").unwrap();
    let m = &plain.pose(None, 0.0).unwrap()[0].material;
    assert_eq!((m.normal_map.clone(), m.surface_map.clone()), (None, None));
    assert_eq!(m.occlusion, 0.0);
    assert!(matches!(
        Model::from_glb(&rig(json!({"occlusionTexture": {"index": 0}})), "m.glb"),
        Err(GltfError::Unsupported { .. })
    ));
    let shaded = Model::from_glb(
        &rig(json!({
            "pbrMetallicRoughness": {"metallicRoughnessTexture": {"index": 0}},
            "occlusionTexture": {"index": 0, "strength": 0.75}
        })),
        "m.glb",
    )
    .unwrap();
    let m = &shaded.pose(None, 0.0).unwrap()[0].material;
    assert_eq!((m.surface_map.is_some(), m.occlusion), (true, 0.75));
}
