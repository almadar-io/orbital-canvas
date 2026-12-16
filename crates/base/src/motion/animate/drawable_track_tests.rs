use super::drawable_track;
use serde_json::json;

#[test]
fn drawable_tracks_interpolate_numbers_and_hold_colors() {
    let animation = json!({
        "durationMs": 1000, "loop": false,
        "keyframes": [
            {"at": 0, "width": 0, "fill": "#ff0000", "shadow": {"blur": 1}},
            {"at": 1, "width": 2, "fill": "#0000ff", "shadow": {"blur": 5}}
        ]
    });
    assert_eq!(drawable_track(&animation, 500.0, "width"), Some(json!(1.0)));
    assert_eq!(
        drawable_track(&animation, 500.0, "fill"),
        Some(json!("#ff0000"))
    );
    assert_eq!(
        drawable_track(&animation, 500.0, "shadow.blur"),
        Some(json!(3.0))
    );
    assert_eq!(drawable_track(&animation, 1500.0, "width"), Some(json!(2)));
}

fn width_at(animation: &serde_json::Value, ms: f64) -> f64 {
    drawable_track(animation, ms, "width")
        .and_then(|v| v.as_f64())
        .unwrap()
}

#[test]
fn an_animation_easing_shapes_every_interval_and_a_keyframe_easing_its_own() {
    let eased = json!({ "durationMs": 1000, "loop": false, "easing": "ease-out",
        "keyframes": [{"at": 0, "width": 0}, {"at": 1, "width": 100}] });
    assert!(
        width_at(&eased, 500.0) > 60.0,
        "ease-out is past halfway at half time: {}",
        width_at(&eased, 500.0)
    );
    let per_frame = json!({ "durationMs": 1000, "loop": false,
        "keyframes": [{"at": 0, "width": 0, "easing": "ease-in"}, {"at": 0.5, "width": 50}, {"at": 1, "width": 100}] });
    assert!(
        width_at(&per_frame, 250.0) < 20.0,
        "the first interval eases in: {}",
        width_at(&per_frame, 250.0)
    );
    assert!(
        (width_at(&per_frame, 750.0) - 75.0).abs() < 0.01,
        "the second interval stays linear"
    );
}

#[test]
fn control_without_easing_an_animation_stays_linear_and_an_unknown_easing_is_linear_too() {
    let linear = json!({ "durationMs": 1000, "loop": false, "keyframes": [{"at": 0, "width": 0}, {"at": 1, "width": 100}] });
    assert!((width_at(&linear, 500.0) - 50.0).abs() < 0.01);
}

#[test]
fn a_numeric_list_track_interpolates_element_by_element_so_a_dash_can_draw_on() {
    let draw_on = json!({ "durationMs": 1000, "loop": false,
        "keyframes": [{"at": 0, "strokeDash": [0, 200]}, {"at": 1, "strokeDash": [200, 0]}] });
    assert_eq!(
        drawable_track(&draw_on, 500.0, "strokeDash"),
        Some(json!([100.0, 100.0]))
    );
}

#[test]
fn control_lists_of_different_lengths_or_non_numbers_hold_like_any_other_value() {
    let uneven = json!({ "durationMs": 1000, "loop": false,
        "keyframes": [{"at": 0, "strokeDash": [0, 200]}, {"at": 1, "strokeDash": [4, 4, 4]}] });
    assert_eq!(
        drawable_track(&uneven, 500.0, "strokeDash"),
        Some(json!([0, 200]))
    );
}
