use super::*;

/// Tests that load an image (moving the asset generation) and tests that need `wants_frames()` false take turns.
static ASSET_GENERATION_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

pub(super) fn hold_assets() -> std::sync::MutexGuard<'static, ()> {
    ASSET_GENERATION_TEST_LOCK
        .lock()
        .unwrap_or_else(|e| e.into_inner())
}

fn graph() -> serde_json::Value {
    serde_json::json!({
        "type": "graph-canvas",
        "height": 400,
        "nodes": [{"id": "a", "label": "A"}, {"id": "b", "label": "B"}, {"id": "c", "label": "C"}],
        "edges": [{"source": "a", "target": "b"}],
        "onNodeClick": "PICK",
        "onNodeDoubleClick": "OPEN"
    })
}

fn graph_renderer() -> Canvas {
    let mut r = Canvas::new_headless().unwrap();
    r.set_viewport(600, 400);
    r.set_scene(graph()).unwrap();
    r
}

fn center_of(r: &Canvas, id: &str) -> (f32, f32) {
    let d = r
        .drags
        .iter()
        .find(|d| d.id == id)
        .expect("node drag region");
    (d.rect.x + d.rect.w / 2.0, d.rect.y + d.rect.h / 2.0)
}

fn empty_spot(r: &Canvas) -> (f32, f32) {
    (0..60)
        .flat_map(|i| (0..40).map(move |j| (i as f32 * 10.0 + 5.0, j as f32 * 10.0 + 5.0)))
        .find(|&(x, y)| !r.drags.iter().any(|d| contains(&d.rect, x, y)))
        .expect("an empty spot")
}

#[test]
fn dragging_a_graph_node_moves_it_and_queues_no_tap() {
    let mut r = graph_renderer();
    let (x, y) = center_of(&r, "a");
    r.input("touch-down", x, y, 0, None);
    r.input("touch-move", x + 40.0, y + 25.0, 0, None);
    r.input("touch-up", x + 40.0, y + 25.0, 0, None);
    let (nx, ny) = center_of(&r, "a");
    assert!(
        (nx - (x + 40.0)).abs() < 0.5 && (ny - (y + 25.0)).abs() < 0.5,
        "{nx},{ny}"
    );
    assert!(r.take_scene_events().is_empty(), "a drag is not a tap");
    r.set_scene(graph()).unwrap();
    let (kx, ky) = center_of(&r, "a");
    assert!(
        (kx - nx).abs() < 0.5 && (ky - ny).abs() < 0.5,
        "a new scene keeps the dragged position"
    );
}

#[test]
fn control_a_tap_on_a_node_still_picks_it() {
    let mut r = graph_renderer();
    let (x, y) = center_of(&r, "b");
    r.input("touch-down", x, y, 0, None);
    r.input("touch-up", x, y, 0, None);
    let events = r.take_scene_events();
    assert_eq!(
        events.iter().map(|e| e.event.as_str()).collect::<Vec<_>>(),
        vec!["PICK"]
    );
}

#[test]
fn a_background_drag_pans_every_node_by_the_drag() {
    let mut r = graph_renderer();
    let before = center_of(&r, "c");
    let (x, y) = empty_spot(&r);
    r.input("touch-down", x, y, 0, None);
    r.input("touch-move", x + 30.0, y - 10.0, 0, None);
    r.input("touch-up", x + 30.0, y - 10.0, 0, None);
    let after = center_of(&r, "c");
    assert!(
        (after.0 - before.0 - 30.0).abs() < 0.5 && (after.1 - before.1 + 10.0).abs() < 0.5,
        "{before:?} {after:?}"
    );
}

#[test]
fn a_pinch_zooms_about_its_focus_within_the_web_limits() {
    let mut r = graph_renderer();
    let (a, b) = (center_of(&r, "a"), center_of(&r, "b"));
    let gap = (a.0 - b.0).hypot(a.1 - b.1);
    r.zoom(2.0, a.0, a.1);
    let (a2, b2) = (center_of(&r, "a"), center_of(&r, "b"));
    assert!(
        (a2.0 - a.0).abs() < 0.5 && (a2.1 - a.1).abs() < 0.5,
        "the focus stays put"
    );
    let zoomed = (a2.0 - b2.0).hypot(a2.1 - b2.1);
    assert!(zoomed > gap * 1.5, "{gap} -> {zoomed}");
    r.zoom(100.0, a.0, a.1);
    assert_eq!(r.memory.view.map(|v| v.0), Some(3.0), "zoom stops at 3x");
}

#[test]
fn the_zoom_buttons_scale_about_the_canvas_origin_and_reset_restores_the_identity_view() {
    let mut r = graph_renderer();
    let fitted = r.memory.view.unwrap();
    r.view_command("zoom-in").unwrap();
    let zoomed = r.memory.view.unwrap();
    assert!(
        (zoomed.0 - fitted.0 * 1.2).abs() < 1e-9 && zoomed.1 == fitted.1 && zoomed.2 == fitted.2,
        "{fitted:?} -> {zoomed:?}"
    );
    r.view_command("zoom-out").unwrap();
    assert!((r.memory.view.unwrap().0 - fitted.0).abs() < 1e-9);
    for _ in 0..20 {
        r.view_command("zoom-out").unwrap();
    }
    assert_eq!(r.memory.view.unwrap().0, 0.3, "zoom-out stops at 0.3");
    r.view_command("reset").unwrap();
    assert_eq!(
        r.memory.view.unwrap(),
        (1.0, 0.0, 0.0),
        "the web's reset: zoom 1, no offset"
    );
}

#[test]
fn control_an_unknown_view_command_is_refused_and_changes_nothing() {
    let mut r = graph_renderer();
    let before = r.memory.view;
    assert!(r.view_command("spin").is_err());
    assert_eq!(r.memory.view, before);
}

#[test]
fn a_double_tap_on_a_node_fires_its_double_click_event() {
    let mut r = graph_renderer();
    let (x, y) = center_of(&r, "a");
    r.input("double-tap", x, y, 0, None);
    let events = r.take_scene_events();
    assert_eq!(
        events.iter().map(|e| e.event.as_str()).collect::<Vec<_>>(),
        vec!["OPEN"]
    );
    let (ex, ey) = empty_spot(&r);
    r.input("double-tap", ex, ey, 0, None);
    assert!(
        r.take_scene_events().is_empty(),
        "control: empty space fires nothing"
    );
}

fn pan_by(r: &mut Canvas, dx: f32) {
    let (x, y) = empty_spot(r);
    r.input("touch-down", x, y, 0, None);
    r.input("touch-move", x + dx, y, 0, None);
    r.input("touch-up", x + dx, y, 0, None);
}

#[test]
fn a_new_scene_with_the_same_nodes_keeps_the_view_and_a_mostly_new_set_refits_it() {
    let mut r = graph_renderer();
    pan_by(&mut r, 120.0);
    let panned = r.memory.view.unwrap();
    r.set_scene(graph()).unwrap();
    assert_eq!(r.memory.view.unwrap(), panned, "same nodes: the pan stays");
    let mut other = graph();
    other["nodes"] = serde_json::json!([{"id": "a"}, {"id": "x"}, {"id": "y"}, {"id": "z"}]);
    r.set_scene(other).unwrap();
    assert!(
        (r.memory.view.unwrap().1 - panned.1).abs() > 1.0,
        "overlap 1/4: laid out and fitted again"
    );
}

fn drawn_texts(r: &Canvas) -> Vec<String> {
    r.packet
        .as_ref()
        .unwrap()
        .draw_commands
        .iter()
        .filter_map(|c| match c {
            packet::DrawCommand::Text { text, .. } => Some(text.clone()),
            _ => None,
        })
        .collect()
}

#[test]
fn a_long_press_shows_a_truncated_labels_full_text_until_the_next_touch() {
    let mut r = Canvas::new_headless().unwrap();
    r.set_viewport(600, 400);
    let mut g = graph();
    g["nodes"][0]["label"] = serde_json::json!("A very long node label that the graph truncates");
    r.set_scene(g).unwrap();
    let (x, y) = center_of(&r, "a");
    r.input("touch-down", x, y, 0, None);
    r.input("long-press", x, y, 0, None);
    r.input("touch-up", x, y, 0, None);
    assert!(
        r.take_scene_events().is_empty(),
        "lifting after a long press is not a tap"
    );
    let shown = drawn_texts(&r).join(" ");
    assert!(shown.contains("that the graph truncates"), "{shown}");
    r.input("touch-down", x + 200.0, y, 0, None);
    r.input("touch-up", x + 200.0, y, 0, None);
    assert!(
        !drawn_texts(&r)
            .join(" ")
            .contains("that the graph truncates"),
        "dismissed"
    );
}

#[test]
fn control_a_long_press_on_a_label_that_fits_shows_nothing_extra() {
    let mut r = graph_renderer();
    let before = drawn_texts(&r);
    let (x, y) = center_of(&r, "b");
    r.input("long-press", x, y, 0, None);
    assert_eq!(drawn_texts(&r), before);
}

fn region(
    id: &str,
    x: f32,
    y: f32,
    w: f32,
    h: f32,
    rotation: f32,
) -> mappers::scene::PointerRegion {
    let name = |kind: &str| Some(format!("{kind}_{id}"));
    mappers::scene::PointerRegion {
        id: id.to_owned(),
        rect: packet::Rect { x, y, w, h },
        rotation,
        events: mappers::scene::PointerEvents {
            down: name("DOWN"),
            up: name("UP"),
            enter: name("ENTER"),
            leave: name("LEAVE"),
            moved: name("MOVE"),
            hold: name("HOLD"),
            context: name("CONTEXT"),
            double: name("DOUBLE"),
        },
        origin: None,
        hit_text: None,
        picker: None,
        wheel: false,
        zoom_wheel: false,
        fixed: false,
        drag: false,
    }
}

fn events(r: &mut SceneHost) -> Vec<String> {
    r.take_scene_events().into_iter().map(|e| e.event).collect()
}

fn pointer_host(regions: Vec<mappers::scene::PointerRegion>) -> SceneHost {
    let mut r = SceneHost::new();
    r.pointer_regions = regions;
    r
}

fn moves_scene(moves: &str) -> serde_json::Value {
    serde_json::json!({
        "type": "canvas", "mode": "2d", "projection": "free", "camera": {"zoom": 1},
        "pointerMoves": moves, "pointerMoveEvent": "MOVE", "pointerEnterEvent": "ENTER",
        "pointerDownEvent": "DOWN", "pointerUpEvent": "UP",
        "drawables": [{"type": "draw-shape", "id": "b", "shape": "rect", "anchor": "top-left",
            "position": {"x": 0, "y": 0}, "width": 100, "height": 40, "fill": "#000000", "hit": true}]
    })
}

#[test]
fn a_press_on_a_hit_text_reports_the_caret_index_nearest_it() {
    let mut r = SceneHost::new();
    r.set_scene(serde_json::json!({
        "type": "canvas", "mode": "2d", "projection": "free", "camera": {"zoom": 1}, "pointerDownEvent": "DOWN",
        "drawables": [
            {"type": "draw-text", "id": "t", "text": "hello", "position": {"x": 0, "y": 0}, "anchor": "top-left",
             "color": "#ffffff", "font": "20px sans-serif", "align": "left", "baseline": "middle", "hit": true},
            {"type": "draw-shape", "id": "b", "shape": "rect", "anchor": "top-left", "position": {"x": 0, "y": 100},
             "width": 100, "height": 40, "fill": "#000000", "hit": true}]
    })).unwrap();
    let hit = r
        .text_hits
        .iter()
        .find(|h| h.id == "t")
        .expect("the text's caret positions")
        .clone();
    let after_he = hit.lines[0].edges[2];
    r.input(
        "touch-down",
        after_he + 0.5,
        hit.lines[0].top + 1.0,
        0,
        None,
    );
    let down = r.take_scene_events();
    assert_eq!(
        down[0].payload["index"],
        serde_json::json!(2),
        "{:?}",
        down[0].payload
    );
    r.input("touch-up", after_he, hit.lines[0].top + 1.0, 0, None);
    r.take_scene_events();
    r.input("touch-down", 10.0, 120.0, 0, None);
    let shape = r.take_scene_events();
    assert!(
        shape[0].payload.get("index").is_none(),
        "control: a shape press carries no index: {:?}",
        shape[0].payload
    );
}

#[test]
fn a_captured_moves_canvas_sends_moves_only_while_a_press_holds_capture() {
    let mut r = SceneHost::new();
    r.set_scene(moves_scene("captured")).unwrap();
    r.input("hover", 10.0, 10.0, 0, None);
    assert_eq!(
        events(&mut r),
        vec!["ENTER"],
        "hover enters but sends no move"
    );
    r.input("hover", 20.0, 10.0, 0, None);
    assert!(events(&mut r).is_empty(), "a hover move is not sent");
    r.input("touch-down", 20.0, 10.0, 0, None);
    r.input("touch-move", 30.0, 10.0, 0, None);
    assert_eq!(
        events(&mut r),
        vec!["DOWN", "MOVE"],
        "a drag sends its moves"
    );
}

#[test]
fn control_an_all_moves_canvas_sends_hover_moves_too() {
    let mut r = SceneHost::new();
    r.set_scene(moves_scene("all")).unwrap();
    r.input("hover", 10.0, 10.0, 0, None);
    r.input("hover", 20.0, 10.0, 0, None);
    assert_eq!(events(&mut r), vec!["ENTER", "MOVE", "MOVE"]);
}

fn scaled_world_scene() -> serde_json::Value {
    serde_json::json!({
        "type": "canvas", "mode": "2d", "projection": "free", "painter": "orbital", "camera": {"zoom": 1},
        "worldWidth": 1280, "worldHeight": 800, "pointerDownEvent": "DOWN",
        "drawables": [{"type": "draw-shape", "id": "far", "shape": "rect", "anchor": "top-left",
            "position": {"x": 1000, "y": 600}, "width": 100, "height": 100, "fill": "#000000", "hit": true}]
    })
}

#[test]
fn a_press_on_a_world_scaled_canvas_hits_the_region_where_it_is_shown_and_reports_world_units() {
    let mut r = SceneHost::new();
    r.set_viewport(640, 400);
    r.set_scale(1.0).unwrap();
    r.set_scene(scaled_world_scene()).unwrap();
    r.input("touch-down", 525.0, 325.0, 0, None);
    let got = r.take_scene_events();
    assert_eq!(
        got.iter().map(|e| e.event.as_str()).collect::<Vec<_>>(),
        vec!["DOWN"]
    );
    assert_eq!(
        got[0].payload,
        serde_json::json!({ "target": "far", "x": 1050.0, "y": 650.0, "pointerKind": "mouse", "shift": false, "alt": false, "ctrl": false, "meta": false })
    );
}

#[test]
fn control_a_press_at_the_raw_world_numbers_on_a_world_scaled_canvas_hits_nothing() {
    let mut r = SceneHost::new();
    r.set_viewport(640, 400);
    r.set_scale(1.0).unwrap();
    r.set_scene(scaled_world_scene()).unwrap();
    r.input("touch-down", 30.0, 30.0, 0, None);
    assert!(
        events(&mut r).is_empty(),
        "the top-left corner is not the far region"
    );
}

#[test]
fn a_hit_drawable_in_a_free_scene_on_a_retina_surface_answers_css_pixel_input() {
    let mut r = SceneHost::new();
    r.set_viewport(1600, 1200);
    r.set_scale(2.0).unwrap();
    r.set_scene(serde_json::json!({
        "type": "canvas", "mode": "2d", "projection": "free", "camera": {"zoom": 1},
        "pointerEnterEvent": "ENTER", "pointerDownEvent": "DOWN",
        "drawables": [{"type": "draw-shape", "id": "begin", "shape": "rect", "anchor": "top-left",
            "position": {"x": 170, "y": 250}, "width": 128, "height": 46, "fill": "#7a4a1c", "hit": true}]
    }))
    .unwrap();
    r.input("hover", 30.0, 30.0, 0, None);
    assert!(events(&mut r).is_empty(), "control: away from the button");
    r.input("hover", 234.0, 273.0, 0, None);
    assert_eq!(events(&mut r), vec!["ENTER"]);
}

#[test]
fn hovering_into_a_region_enters_it_and_leaving_the_canvas_leaves_it() {
    let mut r = pointer_host(vec![region("a", 10.0, 10.0, 100.0, 50.0, 0.0)]);
    r.input("hover", 500.0, 500.0, 0, None);
    assert!(events(&mut r).is_empty(), "control: outside any region");
    r.input("hover", 20.0, 20.0, 0, None);
    assert_eq!(events(&mut r), vec!["ENTER_a", "MOVE_a"]);
    r.input("hover", 30.0, 30.0, 0, None);
    assert_eq!(
        events(&mut r),
        vec!["MOVE_a"],
        "still inside: no second enter"
    );
    r.input("leave", 0.0, 0.0, 0, None);
    assert_eq!(events(&mut r), vec!["LEAVE_a"]);
    assert!(r.frame_packet().is_none() && r.pointer.is_none());
}

#[test]
fn the_topmost_region_takes_enter_and_a_move_to_another_leaves_the_first() {
    let mut r = pointer_host(vec![
        region("under", 0.0, 0.0, 100.0, 100.0, 0.0),
        region("over", 50.0, 50.0, 100.0, 100.0, 0.0),
    ]);
    r.input("hover", 10.0, 10.0, 0, None);
    assert_eq!(events(&mut r), vec!["ENTER_under", "MOVE_under"]);
    r.input("hover", 60.0, 60.0, 0, None);
    assert_eq!(
        events(&mut r),
        vec!["LEAVE_under", "ENTER_over", "MOVE_over"]
    );
}

#[test]
fn a_region_without_events_produces_none() {
    let mut bare = region("a", 0.0, 0.0, 100.0, 100.0, 0.0);
    bare.events = mappers::scene::PointerEvents {
        down: None,
        up: None,
        enter: None,
        leave: None,
        moved: None,
        hold: None,
        context: None,
        double: None,
    };
    let mut r = pointer_host(vec![bare]);
    r.input("hover", 10.0, 10.0, 0, None);
    r.input("touch-down", 10.0, 10.0, 0, None);
    r.input("touch-up", 10.0, 10.0, 0, None);
    assert!(events(&mut r).is_empty());
}

#[test]
fn a_press_captures_the_region_and_its_up_arrives_from_outside() {
    let mut r = pointer_host(vec![region("a", 0.0, 0.0, 100.0, 100.0, 0.0)]);
    r.input("touch-down", 10.0, 10.0, 0, None);
    assert_eq!(events(&mut r), vec!["ENTER_a", "DOWN_a"]);
    r.input("touch-move", 400.0, 400.0, 0, None);
    assert_eq!(
        events(&mut r),
        vec!["LEAVE_a", "MOVE_a"],
        "captured: moves follow"
    );
    r.input("touch-up", 400.0, 400.0, 0, None);
    let up = r.take_scene_events();
    assert_eq!(up.len(), 1);
    assert_eq!(up[0].event, "UP_a");
    assert_eq!(
        up[0].payload,
        serde_json::json!({ "target": "a", "x": 400.0, "y": 400.0, "pointerKind": "mouse", "shift": false, "alt": false, "ctrl": false, "meta": false })
    );
    r.input("touch-move", 500.0, 500.0, 0, None);
    assert!(events(&mut r).is_empty(), "released and outside: no move");
    r.input("touch-up", 500.0, 500.0, 0, None);
    assert!(
        events(&mut r).is_empty(),
        "control: an up with no capture sends nothing"
    );
}

#[test]
fn a_press_outside_every_region_captures_nothing() {
    let mut r = pointer_host(vec![region("a", 0.0, 0.0, 100.0, 100.0, 0.0)]);
    r.input("touch-down", 300.0, 300.0, 0, None);
    r.input("touch-up", 50.0, 50.0, 0, None);
    assert_eq!(
        events(&mut r),
        vec!["ENTER_a"],
        "only the hover on the way in"
    );
}

#[test]
fn a_rotated_region_is_hit_by_its_rotated_bounds() {
    let quarter = std::f32::consts::FRAC_PI_2;
    let mut r = pointer_host(vec![region("bar", 0.0, 40.0, 100.0, 20.0, quarter)]);
    r.input("hover", 50.0, 5.0, 0, None);
    assert_eq!(
        events(&mut r),
        vec!["ENTER_bar", "MOVE_bar"],
        "turned upright: top reached"
    );
    r.input("hover", 5.0, 50.0, 0, None);
    assert_eq!(
        events(&mut r),
        vec!["LEAVE_bar"],
        "its old horizontal extent is empty now"
    );
    let mut flat = pointer_host(vec![region("bar", 0.0, 40.0, 100.0, 20.0, 0.0)]);
    flat.input("hover", 50.0, 5.0, 0, None);
    assert!(
        events(&mut flat).is_empty(),
        "control: unrotated misses the top"
    );
}

#[test]
fn the_frame_carries_the_pointer_and_the_clock() {
    let mut r = SceneHost::new();
    r.set_scene(serde_json::json!({"type": "svg-ring", "r": 30}))
        .unwrap();
    r.set_clock(100.0);
    r.set_clock(350.0);
    r.input("hover", 12.0, 34.0, 0, None);
    let p = r.frame_packet().unwrap();
    assert_eq!(p.time_ms, 250.0);
    let at = p.pointer.unwrap();
    assert_eq!((at.x, at.y), (12.0, 34.0));
    r.input("leave", 0.0, 0.0, 0, None);
    assert!(r.frame_packet().unwrap().pointer.is_none());
}

fn measured(id: &str, width: f32) -> mappers::scene::Measured {
    mappers::scene::Measured {
        id: id.to_owned(),
        width,
        height: 20.0,
        lines: 1,
    }
}

#[test]
fn a_changed_measurement_is_reported_once_and_an_unchanged_one_is_not_repeated() {
    let mut r = SceneHost::new();
    r.scene = Some(orbital_canvas_base::scene_doc::SceneDoc::whole(
        serde_json::json!({"type": "canvas", "measureEvent": "MEASURED"}),
    ));
    r.measured = vec![measured("t", 80.0)];
    r.report_measured();
    let sent = r.take_scene_events();
    assert_eq!(sent.len(), 1);
    assert_eq!(sent[0].event, "MEASURED");
    assert_eq!(
        sent[0].payload,
        serde_json::json!({ "items": [{ "id": "t", "width": 80.0, "height": 20.0, "lines": 1 }] })
    );
    r.report_measured();
    assert!(events(&mut r).is_empty(), "unchanged: nothing");
    r.measured = vec![measured("t", 95.0)];
    r.report_measured();
    assert_eq!(events(&mut r), vec!["MEASURED"], "changed: reported again");
}

#[test]
fn a_set_scene_is_reported_settled_once_at_the_layout_that_changes_no_measured_size() {
    let mut r = SceneHost::new();
    r.scene = Some(orbital_canvas_base::scene_doc::SceneDoc::whole(
        serde_json::json!({"type": "canvas", "measureEvent": "MEASURED", "settledEvent": "SETTLED"}),
    ));
    r.measured = vec![measured("t", 80.0)];
    r.settle_due = true;
    let changed = r.report_measured();
    r.report_settled(changed);
    assert_eq!(
        events(&mut r),
        vec!["MEASURED"],
        "the sizes changed: the scene that answers them owes the report"
    );
    assert!(r.settle_due);
    let changed = r.report_measured();
    r.report_settled(changed);
    assert_eq!(
        events(&mut r),
        vec!["SETTLED"],
        "the same sizes again: settled"
    );
    let changed = r.report_measured();
    r.report_settled(changed);
    assert!(
        events(&mut r).is_empty(),
        "control: a layout of a scene already reported sends nothing"
    );
}

#[test]
fn measurements_without_a_measure_event_send_nothing() {
    let mut r = SceneHost::new();
    r.scene = Some(orbital_canvas_base::scene_doc::SceneDoc::whole(
        serde_json::json!({"type": "canvas"}),
    ));
    r.measured = vec![measured("t", 80.0)];
    r.report_measured();
    assert!(events(&mut r).is_empty());
}

fn host_with(props: serde_json::Value) -> SceneHost {
    let mut r = SceneHost::new();
    let mut node = serde_json::json!({"type": "canvas", "mode": "2d", "projection": "free", "scale": 1.0, "drawables": []});
    for (k, v) in props.as_object().unwrap() {
        node[k] = v.clone();
    }
    r.set_scene(node).unwrap();
    r
}

fn sem_scene(ids: &[&str]) -> serde_json::Value {
    let drawables: Vec<serde_json::Value> = ids
        .iter()
        .map(|id| {
            serde_json::json!({"type": "draw-shape", "id": id, "shape": "rect",
            "position": {"x": 0, "y": 0}, "width": 10, "height": 10, "fill": "#ff0000",
            "semantic": {"role": "button", "name": id}})
        })
        .collect();
    serde_json::json!({"type": "canvas", "mode": "2d", "projection": "free", "scale": 1.0, "drawables": drawables})
}

#[test]
fn declared_input_events_are_queued_with_their_payload() {
    let mut r = host_with(serde_json::json!({
        "textInputEvent": "TXT", "keyEvent": "KEY", "accessEvent": "ACC"}));
    r.text_input("f", "hi", true);
    r.key_input(
        "f",
        "Backspace",
        KeyMods {
            shift: true,
            ..KeyMods::default()
        },
    );
    r.access_action("b", AccessAction::Increment);
    let sent = r.take_scene_events();
    assert_eq!(sent.len(), 3);
    assert_eq!(sent[0].event, "TXT");
    assert_eq!(
        sent[0].payload,
        serde_json::json!({"target": "f", "text": "hi", "composing": true})
    );
    assert_eq!(sent[1].event, "KEY");
    assert_eq!(
        sent[1].payload,
        serde_json::json!({"target": "f", "key": "Backspace", "shift": true, "alt": false, "ctrl": false, "meta": false})
    );
    assert_eq!(sent[2].event, "ACC");
    assert_eq!(
        sent[2].payload,
        serde_json::json!({"target": "b", "action": "increment"})
    );
}

#[test]
fn undeclared_input_events_send_nothing() {
    let mut r = host_with(serde_json::json!({"keyEvent": "KEY"}));
    r.text_input("f", "hi", false);
    r.access_action("b", AccessAction::Focus);
    assert!(events(&mut r).is_empty());
    r.key_input("f", "a", KeyMods::default());
    assert_eq!(events(&mut r), vec!["KEY"], "only the declared one");
}

#[test]
fn resize_is_sent_once_per_size_in_css_pixels() {
    let mut r = host_with(serde_json::json!({"resizeEvent": "RESIZED"}));
    r.set_scale(2.0).unwrap();
    r.take_scene_events();
    r.set_viewport(800, 600);
    let sent = r.take_scene_events();
    assert_eq!(sent.len(), 1);
    assert_eq!(sent[0].event, "RESIZED");
    assert_eq!(
        sent[0].payload,
        serde_json::json!({"width": 400.0, "height": 300.0})
    );
    r.set_viewport(800, 600);
    assert!(events(&mut r).is_empty(), "same size: nothing");
    r.set_viewport(1000, 600);
    assert_eq!(events(&mut r), vec!["RESIZED"], "new size: sent again");
}

fn text_scene(label: &str) -> String {
    format!(
        r##"{{"type":"canvas","mode":"2d","projection":"free","scale":1.0,"drawables":[{{"type":"draw-shape","id":"box","shape":"rect","position":{{"x":0,"y":0}},"width":10,"height":10,"fill":"#ff0000"}},{{"type":"draw-text","id":"label","text":"{label}","position":{{"x":5,"y":5}}}}]}}"##
    )
}

fn kernel_scene_props(
    tile_x: f64,
    label: orbital_core_base::value::Value,
    shade: &orbital_core_base::value::Value,
) -> orbital_core_base::value::Value {
    let json = serde_json::json!({
        "mode": "2d", "projection": "free", "scale": 1.0,
        "drawables": [
            {"type": "draw-group", "id": "tiles", "position": {"x": 0, "y": 0}, "items": [
                {"type": "draw-shape", "id": "t", "shape": "rect", "anchor": "top-left", "position": {"x": tile_x, "y": 0}, "width": 10, "height": 10, "fill": "#00000000", "material": {"wgsl": "", "params": [], "live": false}}
            ]},
            {"type": "draw-text", "id": "label", "text": "", "position": {"x": 5, "y": 5}}
        ]
    });
    let mut props: orbital_core_base::value::Value =
        orbital_core_base::json_value::from_json_value(&json).unwrap();
    use orbital_core_base::value::Value as K;
    if let K::Object(fields) = &mut props {
        fields.edit(|fields| {
            if let Some(K::Array(drawables)) = fields.get_mut("drawables") {
                drawables.edit(|drawables| {
                    if let K::Object(text) = &mut drawables.boxed_mut()[1] {
                        text.edit(|text| {
                            text.insert("text".into(), label.clone());
                        });
                    }
                    if let K::Object(group) = &mut drawables.boxed_mut()[0] {
                        group.edit(|group| {
                            if let Some(K::Array(items)) = group.get_mut("items") {
                                items.edit(|items| {
                                    if let K::Object(tile) = &mut items.boxed_mut()[0] {
                                        tile.edit(|tile| {
                                            if let Some(K::Object(material)) =
                                                tile.get_mut("material")
                                            {
                                                material.edit(|m| {
                                                    m.insert("wgsl".into(), shade.clone());
                                                });
                                            }
                                        });
                                    }
                                });
                            }
                        });
                    }
                });
            }
        });
    }
    props
}

#[test]
fn a_scene_handed_over_as_kernel_values_converts_only_new_drawables_and_holds_the_material_as_the_kernel_string(
) {
    use orbital_core_base::value::{Shared, Value as K};
    let shade = K::String(Shared::new(
        "fn shade(px: Pixel) -> vec4<f32> { return px.color * 0.5; }".to_string(),
    ));
    let first = kernel_scene_props(0.0, K::String(Shared::new("one".to_string())), &shade);
    let mut kernel = SceneHost::new();
    kernel.set_scene_kernel("canvas", &first, None).unwrap();
    let mut plain = SceneHost::new();
    plain
        .set_scene(mappers::scene::host_node(
            "canvas",
            serde_json::to_value(&first).unwrap(),
            None,
        ))
        .unwrap();
    let packet = |r: &SceneHost| serde_json::to_value(r.frame_packet().unwrap()).unwrap();
    assert_eq!(
        packet(&kernel),
        packet(&plain),
        "the same frame as the scene's JSON"
    );
    assert_eq!(kernel.kernel_scene.converted, 2);
    let tiles = kernel.scene.as_ref().unwrap().drawables.as_ref().unwrap()[0].clone();
    assert!(
        !tiles["items"][0]["material"]["wgsl"].is_string(),
        "the material is the kernel's string by reference: {tiles}"
    );
    let mut second = first.clone();
    if let (K::Object(fields), K::Object(old)) = (&mut second, &first) {
        let mut drawables = match old.get("drawables") {
            Some(K::Array(d)) => d.as_boxed().expect("boxed drawables").to_vec(),
            _ => unreachable!(),
        };
        drawables[1] =
            match kernel_scene_props(0.0, K::String(Shared::new("two".to_string())), &shade) {
                K::Object(p) => match p.get("drawables") {
                    Some(K::Array(d)) => d.as_boxed().expect("boxed drawables")[1].clone(),
                    _ => unreachable!(),
                },
                _ => unreachable!(),
            };
        fields.edit(|f| {
            f.insert("drawables".into(), K::Array(Shared::from(drawables)));
        });
    }
    kernel.set_scene_kernel("canvas", &second, None).unwrap();
    assert_eq!(
        kernel.kernel_scene.converted, 1,
        "the tiles the kernel did not rebuild are shared; the new label is converted"
    );
    plain
        .set_scene(mappers::scene::host_node(
            "canvas",
            serde_json::to_value(&second).unwrap(),
            None,
        ))
        .unwrap();
    assert_eq!(
        packet(&kernel),
        packet(&plain),
        "control: the changed label paints as from JSON"
    );
    let rebuilt = kernel_scene_props(
        3.0,
        K::String(Shared::new("two".to_string())),
        &K::String(Shared::new(
            "fn shade(px: Pixel) -> vec4<f32> { return px.color; }".to_string(),
        )),
    );
    kernel.set_scene_kernel("canvas", &rebuilt, None).unwrap();
    assert_eq!(
        kernel.scene_text.materials.len(),
        1,
        "edge: a material no drawable names any more is let go"
    );
}

/// A page whose one 3D scene shows a house, a tree and a walker at `x`; the first two are the kernel values handed in.
/// `grouped`: the scene inside a `draw-group`, as `std-rasm-surface` paints every one.
fn kernel_scene3d_props(
    still: &[orbital_core_base::value::Value],
    x: f64,
    grouped: bool,
) -> orbital_core_base::value::Value {
    use orbital_core_base::value::{Shared, Value as K};
    let read = |json: serde_json::Value| -> K {
        orbital_core_base::json_value::from_json_value(&json).unwrap()
    };
    let mut all = still.to_vec();
    all.push(read(serde_json::json!({"type": "draw-mesh", "id": "walker", "shape": "box", "position": {"x": x, "y": 1}})));
    let mut scene = read(
        serde_json::json!({"pixelsPerUnit": 1, "camera": {"mode": "perspective", "pos": {"x": 1, "y": 9, "z": 12}, "target": {"x": 1, "y": 0, "z": 1}, "controls": false, "fov": 50}}),
    );
    if let K::Object(f) = &mut scene {
        f.edit(|f| {
            f.insert("drawables".into(), K::Array(Shared::from(all)));
        });
    }
    let mut board = read(
        serde_json::json!({"type": "draw-scene3d", "id": "board", "position": {"x": 0, "y": 0}, "width": 400, "height": 300, "hit": true}),
    );
    if let K::Object(f) = &mut board {
        f.edit(|f| {
            f.insert("scene".into(), scene);
        });
    }
    if grouped {
        let mut group = read(
            serde_json::json!({"type": "draw-group", "id": "page:z:board", "position": {"x": 0, "y": 0, "z": 2}}),
        );
        if let K::Object(f) = &mut group {
            f.edit(|f| {
                f.insert("items".into(), K::Array(Shared::from(vec![board])));
            });
        }
        board = group;
    }
    let mut props = read(serde_json::json!({"mode": "2d", "projection": "free", "scale": 1.0}));
    if let K::Object(f) = &mut props {
        f.edit(|f| {
            f.insert("drawables".into(), K::Array(Shared::from(vec![board])));
        });
    }
    props
}

#[test]
fn one_drawable_moving_in_a_3d_scene_converts_itself_alone_and_the_frame_is_the_plain_scenes() {
    moves_alone(false, "data:model/gltf-binary;base64,!late-tree");
    moves_alone(true, "data:model/gltf-binary;base64,!late-tree-grouped");
}

fn moves_alone(grouped: bool, url: &str) {
    let _assets = hold_assets();
    let still: Vec<orbital_core_base::value::Value> = [
        serde_json::json!({"type": "draw-group", "id": "house", "position": {"x": 0, "y": 0}, "items": [
            {"type": "draw-mesh", "shape": "box", "position": {"x": 0, "y": 0}, "material": {"kind": "standard", "color": "#C9A468"}},
            {"type": "draw-mesh", "shape": "box", "position": {"x": 0, "y": 1}, "material": {"kind": "shader", "wgsl": "fn shade(px: Pixel) -> vec4<f32> { return px.color * 0.5; }"}}]}),
        serde_json::json!({"type": "draw-sprite", "id": "tree", "position": {"x": 3, "y": 2}, "width": 2,
            "asset": {"url": url, "role": "decoration", "category": "nature", "dimension": "3d"}}),
    ]
    .iter()
    .map(|json| orbital_core_base::json_value::from_json_value(json).unwrap())
    .collect();
    let theme = |ground: &str| serde_json::json!({"ground": ground, "tones": {"ink": "#112233"}, "scene": {"ambient": 0.4}});
    // an unreadable data url fails as it is asked for, so every scene below finds the tree failed alike
    SceneHost::new()
        .set_scene(mappers::scene::host_node(
            "canvas",
            serde_json::to_value(kernel_scene3d_props(&still, 1.0, false)).unwrap(),
            None,
        ))
        .unwrap();
    let mut kernel = SceneHost::new();
    let frame = |r: &SceneHost| serde_json::to_value(r.frame_packet().unwrap()).unwrap();
    let mut show = |still: &[orbital_core_base::value::Value],
                    x: f64,
                    theme: Option<&serde_json::Value>,
                    converted: usize,
                    what: &str| {
        let props = kernel_scene3d_props(still, x, grouped);
        kernel.set_scene_kernel("canvas", &props, theme).unwrap();
        let mut plain = SceneHost::new();
        plain
            .set_scene(mappers::scene::host_node(
                "canvas",
                serde_json::to_value(&props).unwrap(),
                theme,
            ))
            .unwrap();
        assert!(
            frame(&kernel) == frame(&plain),
            "{what}: the frame of the scene's JSON"
        );
        assert_eq!(
            kernel.kernel_scene.converted_inside, converted,
            "{what}: converted"
        );
        if what == "the walker moved on" {
            assert_eq!(
                kernel.memory.drawables.reused_in_scenes(),
                2,
                "{what}: the house and the tree are drawn from what is kept"
            );
        }
        kernel.scene_text.materials.len()
    };
    let (day, night) = (theme("#ffffff"), theme("#000011"));
    show(&still, 1.0, None, 3, "the first scene");
    show(&still, 1.5, None, 1, "the walker moved");
    show(&still, 1.6, None, 1, "the walker moved on");
    show(&still, 1.5, Some(&day), 1, "a theme came");
    show(&still, 1.75, Some(&night), 1, "the theme changed");
    orbital_canvas_paint::asset::register_asset(
        url,
        orbital_canvas_paint::scene3d::gltf::fixtures::rig(
            orbital_canvas_paint::scene3d::gltf::fixtures::rig_material(),
        )
        .into(),
        Some("model/gltf-binary"),
    );
    show(
        &still,
        2.0,
        Some(&night),
        1,
        "the tree's model arrived late",
    );
    assert_eq!(
        show(&still[..1], 2.0, Some(&night), 1, "the tree left"),
        2,
        "edge: a drawable no scene names any more is let go"
    );
}

#[test]
fn a_kept_scene_paints_as_its_whole_text_and_converts_only_the_drawables_the_kernel_rebuilt() {
    use orbital_core_base::value::{Shared, Value as K};
    let shade = K::String(Shared::new(
        "fn shade(px: Pixel) -> vec4<f32> { return px.color * 0.5; }".to_string(),
    ));
    let first = kernel_scene_props(0.0, K::String(Shared::new("one".to_string())), &shade);
    let list = match &first {
        K::Object(p) => p.get("drawables").cloned().unwrap(),
        _ => unreachable!(),
    };
    let frame = |props: &K| {
        let mut node =
            mappers::scene::host_node("canvas", serde_json::to_value(props).unwrap(), None);
        node.as_object_mut().unwrap().remove("drawables");
        node.to_string()
    };
    let whole = |props: &K| {
        mappers::scene::host_node("canvas", serde_json::to_value(props).unwrap(), None).to_string()
    };
    let packet = |r: &SceneHost| serde_json::to_value(r.frame_packet().unwrap()).unwrap();
    let mut kept = SceneHost::new();
    kept.set_scene_kept(&frame(&first), &list).unwrap();
    let mut text = SceneHost::new();
    text.set_scene_text(&whole(&first)).unwrap();
    assert_eq!(
        packet(&kept),
        packet(&text),
        "the kept scene paints as its whole text"
    );
    assert_eq!(kept.kernel_scene.converted, 2);
    let mut drawables = match &list {
        K::Array(d) => d.as_boxed().expect("boxed drawables").to_vec(),
        _ => unreachable!(),
    };
    drawables[1] = match kernel_scene_props(0.0, K::String(Shared::new("two".to_string())), &shade)
    {
        K::Object(p) => match p.get("drawables") {
            Some(K::Array(d)) => d.as_boxed().expect("boxed drawables")[1].clone(),
            _ => unreachable!(),
        },
        _ => unreachable!(),
    };
    let second = K::Array(Shared::from(drawables));
    kept.set_scene_kept(&frame(&first), &second).unwrap();
    assert_eq!(
        kept.kernel_scene.converted, 1,
        "only the rebuilt label is converted"
    );
    let mut second_props = first.clone();
    if let K::Object(f) = &mut second_props {
        f.edit(|f| {
            f.insert("drawables".into(), second.clone());
        });
    }
    text.set_scene_text(&whole(&second_props)).unwrap();
    assert_eq!(
        packet(&kept),
        packet(&text),
        "control: the changed label paints as from text"
    );
    let mut own =
        orbital_core_base::json_value::from_json_str::<serde_json::Value>(&frame(&first)).unwrap();
    own["drawables"] = serde_json::json!([{"type": "draw-text", "id": "child", "text": "c", "position": {"x": 1, "y": 1}}]);
    kept.set_scene_kept(&own.to_string(), &second).unwrap();
    let mut joined =
        orbital_core_base::json_value::from_json_str::<serde_json::Value>(&whole(&second_props))
            .unwrap();
    joined["drawables"]
        .as_array_mut()
        .unwrap()
        .push(own["drawables"][0].clone());
    text.set_scene_text(&joined.to_string()).unwrap();
    assert_eq!(
        packet(&kept),
        packet(&text),
        "edge: the frame's own drawables paint after the kernel's"
    );
    assert!(
        kept.set_scene_kept(&frame(&first), &K::Null).is_err(),
        "edge: drawables that are not a list are refused"
    );
}

#[test]
fn a_drawable_the_kernel_rebuilt_equal_is_shared_with_the_last_scene_and_replayed() {
    let _assets = hold_assets();
    use orbital_core_base::value::{Shared, Value as K};
    let shade = K::String(Shared::new(
        "fn shade(px: Pixel) -> vec4<f32> { return px.color * 0.5; }".to_string(),
    ));
    let frame = {
        let mut node = mappers::scene::host_node(
            "canvas",
            serde_json::to_value(kernel_scene_props(0.0, K::Null, &shade)).unwrap(),
            None,
        );
        node.as_object_mut().unwrap().remove("drawables");
        node.to_string()
    };
    let list = |tiles: &K, label: &str| {
        let fresh = kernel_scene_props(0.0, K::String(Shared::new(label.to_string())), &shade);
        let K::Object(p) = fresh else { unreachable!() };
        let Some(K::Array(d)) = p.get("drawables") else {
            unreachable!()
        };
        K::Array(Shared::from(vec![
            tiles.clone(),
            d.as_boxed().expect("boxed drawables")[1].clone(),
        ]))
    };
    let first = kernel_scene_props(0.0, K::String(Shared::new("one".to_string())), &shade);
    let tiles = match &first {
        K::Object(p) => match p.get("drawables") {
            Some(K::Array(d)) => d.as_boxed().expect("boxed drawables")[0].clone(),
            _ => unreachable!(),
        },
        _ => unreachable!(),
    };
    let mut kept = SceneHost::new();
    kept.set_scene_kept(&frame, &list(&tiles, "one")).unwrap();
    let label = |r: &SceneHost| {
        std::sync::Arc::clone(&r.scene.as_ref().unwrap().drawables.as_ref().unwrap()[1])
    };
    let before = label(&kept);
    kept.set_scene_kept(&frame, &list(&tiles, "one")).unwrap();
    assert_eq!(
        kept.kernel_scene.converted, 1,
        "the rebuilt label is a new kernel value, so it is read"
    );
    assert!(
        std::sync::Arc::ptr_eq(&before, &label(&kept)),
        "read equal to the last one, it is that one"
    );
    assert_eq!(
        kept.memory.drawables.reused, 2,
        "so it is replayed, not walked"
    );
    kept.set_scene_kept(&frame, &list(&tiles, "two")).unwrap();
    assert!(
        !std::sync::Arc::ptr_eq(&before, &label(&kept)),
        "control: a label rebuilt with new text is new"
    );
    assert_eq!(kept.memory.drawables.reused, 1, "control: and walked");
    let mut text = SceneHost::new();
    let mut whole: serde_json::Value =
        orbital_core_base::json_value::from_json_str(&frame).unwrap();
    whole["drawables"] = serde_json::to_value(list(&tiles, "two")).unwrap();
    text.set_scene_text(&whole.to_string()).unwrap();
    let packet = |r: &SceneHost| serde_json::to_value(r.frame_packet().unwrap()).unwrap();
    assert_eq!(
        packet(&kept),
        packet(&text),
        "the same frame as the whole scene's text"
    );
}

/// The filter: `cargo test -p orbital-canvas tw_kept_scene_fx_emitters_under_an_origin_paint_as_the_scene_text`.
#[test]
fn tw_kept_scene_fx_emitters_under_an_origin_paint_as_the_scene_text() {
    let _assets = hold_assets();
    use orbital_core_base::value::Value as K;
    let start = 1_797_810_746_322_i64;
    let origins = serde_json::json!({
        "page": {"x": 0, "y": 0, "scale": 1, "origin": ""},
        "stage": {"x": 0, "y": 0, "scale": 1, "origin": "page"},
        "board:space": {"x": 640, "y": 136.1, "scale": 111.1, "origin": "stage",
            "clip": {"x": 0, "y": 0, "width": 1280, "height": 600}}
    });
    let terrain = serde_json::json!({"type": "draw-group", "id": "in:terrain", "position": {"x": 0, "y": 0, "z": 4}, "origin": "board:space",
        "items": [{"type": "draw-shape", "id": "terrain:cell", "shape": "rect", "anchor": "top-left", "position": {"x": 0, "y": 0, "z": 4}, "width": 8, "height": 8, "fill": "#8a6a2c"}]});
    let fx = serde_json::json!({"type": "draw-group", "id": "in:fx", "position": {"x": 0, "y": 0, "z": 7}, "origin": "board:space", "items": [
        {"type": "draw-group", "id": "fx:7", "position": {"x": 0, "y": 0, "z": 7}, "items": [
            {"type": "draw-emitter", "id": "fx:7:1", "position": {"x": 1.1, "y": 1.1, "z": 7}, "burst": 10, "gravity": 0, "lifetime": 0.45,
                "rate": 0, "seed": 8, "speed": [1.2, 2.4], "spread": [0, 6.2832], "startMs": start,
                "over": {"opacity": [1, 1, 0], "scale": [1, 0.4]}, "ease": "out", "align": true, "stretch": 0.4,
                "template": [{"type": "draw-shape", "id": "fx:7:1:dot", "shape": "ellipse", "anchor": "center",
                    "position": {"x": 0, "y": 0, "z": 7}, "radiusX": 0.3, "radiusY": 0.03, "fill": "#ff8a2b", "blendMode": "lighter"}]}
        ]}
    ]});
    let props = |drawables: serde_json::Value| serde_json::json!({"mode": "2d", "projection": "free", "scale": 1.0, "origins": origins, "drawables": drawables});
    let kernel_list = |props: &serde_json::Value| -> K {
        let parsed: K = orbital_core_base::json_value::from_json_value(props).unwrap();
        let K::Object(fields) = parsed else {
            unreachable!()
        };
        fields.get("drawables").cloned().unwrap()
    };
    let frame = |props: &serde_json::Value| {
        let mut node = mappers::scene::host_node("canvas", props.clone(), None);
        node.as_object_mut().unwrap().remove("drawables");
        node.to_string()
    };
    let whole = |props: &serde_json::Value| {
        mappers::scene::host_node("canvas", props.clone(), None).to_string()
    };
    let commands = |r: &SceneHost| {
        serde_json::to_string(&r.frame_packet().expect("a frame").draw_commands)
            .unwrap()
            .len()
    };

    let quiet = props(serde_json::json!([terrain.clone()]));
    let busy = props(serde_json::json!([terrain, fx]));
    let at = start as f64 + 100.0;

    let mut text = SceneHost::new();
    text.set_scene_text(&whole(&busy)).unwrap();
    text.set_epoch_clock(at);
    let mut control = SceneHost::new();
    control.set_scene_text(&whole(&quiet)).unwrap();
    control.set_epoch_clock(at);
    assert!(
        commands(&text) > commands(&control),
        "control: the scene text paints the particles at startMs + 100 ms"
    );

    let mut kept = SceneHost::new();
    kept.set_scene_kept(&frame(&busy), &kernel_list(&busy))
        .unwrap();
    kept.set_epoch_clock(at);
    assert_eq!(
        commands(&kept),
        commands(&text),
        "the kept scene paints the particles as its text does: {} commands kept, {} as text",
        commands(&kept),
        commands(&text)
    );

    let mut live = SceneHost::new();
    live.set_epoch_clock(start as f64 - 5000.0);
    live.set_scene_kept(&frame(&quiet), &kernel_list(&quiet))
        .unwrap();
    assert!(
        !live.wants_frames(),
        "edge: before the attack nothing moves"
    );
    live.set_epoch_clock(start as f64 + 8.0);
    live.set_scene_kept(&frame(&busy), &kernel_list(&busy))
        .unwrap();
    assert!(
        live.wants_frames(),
        "the kept scene's fx keep the frame loop going"
    );
    live.set_epoch_clock(at);
    assert_eq!(commands(&live), commands(&text), "edge: a kept scene that gained fx after a quiet one paints the particles at the clock: {} commands, {} as text", commands(&live), commands(&text));
}

fn held_material_scene(material: &str, x: u32) -> String {
    format!(
        r##"{{"type":"canvas","mode":"2d","projection":"free","scale":1.0,"drawables":[{{"type":"draw-group","id":"tiles","position":{{"x":0,"y":0}},"items":[{{"type":"draw-shape","id":"t{x}","shape":"rect","anchor":"top-left","position":{{"x":{x},"y":0}},"width":10,"height":10,"fill":"#00000000","material":{{"wgsl":{material},"params":[],"live":false}}}},{{"type":"draw-shape","id":"u","shape":"rect","anchor":"top-left","position":{{"x":20,"y":0}},"width":10,"height":10,"fill":"#00000000","material":{{"wgsl":{{"$held":7}},"params":[],"live":false}}}}]}},{{"type":"draw-text","id":"label","text":{{"$held":8,"value":"a label"}},"position":{{"x":5,"y":5}}}}]}}"##
    )
}

#[test]
fn a_shapes_held_material_is_kept_by_reference_and_paints_as_its_text() {
    const SHADE: &str = "fn shade(px: Pixel) -> vec4<f32> { return px.color * 0.25; }";
    let quoted = serde_json::to_string(SHADE).unwrap();
    let mut held = SceneHost::new();
    held.set_scene_text(&held_material_scene(
        &format!(r#"{{"$held":7,"value":{quoted}}}"#),
        0,
    ))
    .unwrap();
    let mut plain = SceneHost::new();
    plain
        .set_scene_text(
            &held_material_scene(&quoted, 0)
                .replace(r#"{"$held":7}"#, &quoted)
                .replace(r#"{"$held":8,"value":"a label"}"#, r#""a label""#),
        )
        .unwrap();
    let packet = |r: &SceneHost| serde_json::to_value(r.frame_packet().unwrap()).unwrap();
    assert_eq!(
        packet(&held),
        packet(&plain),
        "the same frame as from the plain text"
    );
    let kept = held.scene.clone().unwrap();
    let tiles = &kept.drawables.as_ref().unwrap()[0];
    for item in tiles["items"].as_array().unwrap() {
        assert!(
            !item["material"]["wgsl"].is_string(),
            "a draw-shape's held material stays a reference: {item}"
        );
    }
    assert_eq!(
        kept.drawables.as_ref().unwrap()[1]["text"],
        serde_json::json!("a label"),
        "control: other held text is read in place"
    );
    held.set_scene_text(&held_material_scene(r#"{"$held":7}"#, 1))
        .unwrap();
    plain
        .set_scene_text(
            &held_material_scene(&quoted, 1)
                .replace(r#"{"$held":7}"#, &quoted)
                .replace(r#"{"$held":8,"value":"a label"}"#, r#""a label""#),
        )
        .unwrap();
    assert_eq!(
        packet(&held),
        packet(&plain),
        "edge: a later scene naming it by id alone paints it too"
    );
    held.release_held(&[7]);
    assert!(
        held.set_scene_text(&held_material_scene(r#"{"$held":7}"#, 2))
            .is_err(),
        "edge: a released material is refused"
    );
}

#[test]
fn a_scene_read_from_text_walks_its_changed_drawables_without_comparing_and_a_parsed_scene_still_compares(
) {
    let _assets = hold_assets();
    let reordered = text_scene("one").replace(
        r#""type":"draw-shape","id":"box""#,
        r#""id":"box","type":"draw-shape""#,
    );
    let mut from_text = SceneHost::new();
    from_text.set_scene_text(&text_scene("one")).unwrap();
    from_text.set_scene_text(&reordered).unwrap();
    assert_eq!(
        from_text.memory.drawables.reused, 1,
        "the box's text changed: walked, never compared; the label's did not: replayed"
    );
    let mut from_node = SceneHost::new();
    from_node
        .set_scene(
            orbital_core_base::json_value::from_json_str::<serde_json::Value>(&text_scene("one"))
                .unwrap(),
        )
        .unwrap();
    from_node
        .set_scene(
            orbital_core_base::json_value::from_json_str::<serde_json::Value>(&reordered).unwrap(),
        )
        .unwrap();
    assert_eq!(
        from_node.memory.drawables.reused, 2,
        "control: a parsed scene shares nothing, so equal drawables are found by comparing"
    );
    from_text
        .set_scene(
            orbital_core_base::json_value::from_json_str::<serde_json::Value>(&text_scene("one"))
                .unwrap(),
        )
        .unwrap();
    assert_eq!(
        from_text.memory.drawables.reused, 2,
        "edge: a parsed scene after text ones compares again"
    );
}

#[test]
fn a_scene_set_from_text_draws_what_its_parsed_node_draws_and_keeps_the_drawables_that_did_not_change(
) {
    let mut from_text = SceneHost::new();
    let mut from_node = SceneHost::new();
    from_text.set_scene_text(&text_scene("one")).unwrap();
    from_node
        .set_scene(
            orbital_core_base::json_value::from_json_str::<serde_json::Value>(&text_scene("one"))
                .unwrap(),
        )
        .unwrap();
    assert_eq!(
        serde_json::to_value(from_text.frame_packet().unwrap()).unwrap(),
        serde_json::to_value(from_node.frame_packet().unwrap()).unwrap(),
        "the same frame either way"
    );
    let first = from_text.scene.clone().unwrap();
    from_text.set_scene_text(&text_scene("two")).unwrap();
    from_node
        .set_scene(
            orbital_core_base::json_value::from_json_str::<serde_json::Value>(&text_scene("two"))
                .unwrap(),
        )
        .unwrap();
    assert_eq!(
        serde_json::to_value(from_text.frame_packet().unwrap()).unwrap(),
        serde_json::to_value(from_node.frame_packet().unwrap()).unwrap(),
        "and after a change"
    );
    let second = from_text.scene.clone().unwrap();
    let (before, after) = (
        first.drawables.as_ref().unwrap(),
        second.drawables.as_ref().unwrap(),
    );
    assert!(
        std::sync::Arc::ptr_eq(&before[0], &after[0]),
        "the drawable whose text did not change is the one held"
    );
    assert!(
        !std::sync::Arc::ptr_eq(&before[1], &after[1]),
        "control: the changed one is read again"
    );
    assert_eq!(from_text.scene_text.parsed, 1);
    assert!(
        from_text.set_scene_text("{").is_err(),
        "edge: text that is not a node is refused"
    );
    assert_eq!(
        serde_json::to_value(from_text.frame_packet().unwrap()).unwrap(),
        serde_json::to_value(from_node.frame_packet().unwrap()).unwrap(),
        "edge: a refused scene leaves the one before it drawn"
    );
    let graph = r#"{"type":"graph-canvas","drawables":[{"id":"n"}]}"#;
    let mut whole = SceneHost::new();
    let _ = whole.set_scene_text(graph);
    assert!(
        whole.scene.as_ref().is_none_or(|doc| doc.drawables.is_none()),
        "control: a pattern that does not walk drawables keeps its node whole, as from a parsed node"
    );
}

#[test]
fn a_surface_given_its_size_and_scale_together_reports_one_size_in_points() {
    let mut r = host_with(serde_json::json!({"resizeEvent": "RESIZED"}));
    r.take_scene_events();
    r.set_surface(1074, 2436, 3.0).unwrap();
    let sent = r.take_scene_events();
    assert_eq!(
        sent.len(),
        1,
        "one size, never the physical one first: {sent:?}"
    );
    assert_eq!(
        sent[0].payload,
        serde_json::json!({"width": 358.0, "height": 812.0})
    );
    r.set_surface(1074, 2436, 3.0).unwrap();
    assert!(events(&mut r).is_empty(), "the same surface: nothing");
    assert!(
        r.set_surface(10, 10, 0.0).is_err(),
        "edge: a scale of zero is refused"
    );
    let mut apart = host_with(serde_json::json!({"resizeEvent": "RESIZED"}));
    apart.take_scene_events();
    apart.set_viewport(1074, 2436);
    apart.set_scale(3.0).unwrap();
    assert_eq!(
        events(&mut apart),
        vec!["RESIZED", "RESIZED"],
        "control: given apart, the size in physical pixels is reported before the scale arrives"
    );
}

#[test]
fn the_declared_direction_is_reported_once_and_on_change() {
    let mut r = host_with(serde_json::json!({"directionEvent": "DIR", "direction": "rtl"}));
    let sent = r.take_scene_events();
    assert_eq!(sent.len(), 1);
    assert_eq!(sent[0].event, "DIR");
    assert_eq!(sent[0].payload, serde_json::json!({"direction": "rtl"}));
    let mut node = r.scene().unwrap();
    r.set_scene(node.clone()).unwrap();
    assert!(r.take_scene_events().is_empty(), "same direction: nothing");
    node["direction"] = serde_json::json!("ltr");
    r.set_scene(node).unwrap();
    assert_eq!(
        r.take_scene_events()[0].payload,
        serde_json::json!({"direction": "ltr"})
    );
}

#[test]
fn control_a_direction_without_a_direction_event_or_unset_sends_nothing() {
    let mut r = host_with(serde_json::json!({"direction": "rtl"}));
    assert!(r.take_scene_events().is_empty());
    let mut r = host_with(serde_json::json!({"directionEvent": "DIR"}));
    assert!(
        r.take_scene_events().is_empty(),
        "edge: no direction yet (no locale)"
    );
}

#[test]
fn the_motion_preference_is_reported_once_and_on_change() {
    let mut r = host_with(serde_json::json!({"motionEvent": "MOT"}));
    let sent = r.take_scene_events();
    assert_eq!(sent.len(), 1);
    assert_eq!(sent[0].event, "MOT");
    assert_eq!(sent[0].payload, serde_json::json!({"reduced": false}));
    let node = r.scene().unwrap();
    r.set_scene(node).unwrap();
    assert!(r.take_scene_events().is_empty(), "same preference: nothing");
    r.set_motion(false);
    let sent = r.take_scene_events();
    assert_eq!(sent.len(), 1);
    assert_eq!(sent[0].payload, serde_json::json!({"reduced": true}));
    r.set_motion(false);
    assert!(
        r.take_scene_events().is_empty(),
        "edge: unchanged preference"
    );
}

#[test]
fn control_without_a_motion_event_a_preference_change_sends_nothing() {
    let mut r = host_with(serde_json::json!({}));
    r.set_motion(false);
    assert!(r.take_scene_events().is_empty());
}

#[test]
fn resize_without_a_resize_event_sends_nothing() {
    let mut r = host_with(serde_json::json!({}));
    r.set_viewport(800, 600);
    assert!(events(&mut r).is_empty());
}

#[test]
fn the_semantic_tree_follows_relayouts() {
    let mut r = SceneHost::new();
    r.set_scene(sem_scene(&["a", "b"])).unwrap();
    let ids: Vec<String> = r.semantic_tree().into_iter().map(|n| n.id).collect();
    assert_eq!(ids, vec!["a", "b"]);
    r.set_scene(sem_scene(&["b", "c"])).unwrap();
    let ids: Vec<String> = r.semantic_tree().into_iter().map(|n| n.id).collect();
    assert_eq!(ids, vec!["b", "c"]);
    r.set_scene(sem_scene(&[])).unwrap();
    assert!(r.semantic_tree().is_empty());
}

fn sprung(width: f64, stiffness: f64) -> serde_json::Value {
    serde_json::json!({
        "type": "canvas", "mode": "2d", "projection": "free", "scale": 1.0,
        "drawables": [{"type": "draw-shape", "id": "bar", "shape": "rect",
            "position": {"x": 0, "y": 0}, "width": width, "height": 10, "fill": "#ff0000",
            "spring": {"stiffness": stiffness, "damping": 26}}]
    })
}

fn shown_width(r: &SceneHost) -> f64 {
    r.springs.apply(&r.scene().unwrap())["drawables"][0]["width"]
        .as_f64()
        .unwrap()
}

#[test]
fn a_spring_moves_to_the_new_width_and_settles() {
    let _assets = hold_assets();
    let mut r = SceneHost::new();
    r.set_scene(sprung(100.0, 170.0)).unwrap();
    assert!(
        r.springs.settled() && shown_width(&r) == 100.0,
        "first scene: no motion"
    );
    r.set_scene(sprung(200.0, 170.0)).unwrap();
    assert!(!r.springs.settled() && r.wants_frames());
    assert_eq!(shown_width(&r), 100.0, "starts from what was displayed");
    r.set_clock(0.0);
    let mut ms = 0.0;
    while r.wants_frames() && ms < 10_000.0 {
        ms += 16.0;
        r.set_clock(ms);
    }
    assert!(r.springs.settled());
    assert_eq!(shown_width(&r), 200.0);
    // wants_frames also reads the process-wide asset counters other tests move
    assert!(!r.is_animated() && !r.live_material);
}

#[test]
fn a_spring_at_rest_takes_a_target_off_by_rounding_without_moving() {
    let mut r = SceneHost::new();
    r.set_scene(sprung(100.0, 170.0)).unwrap();
    r.set_scene(sprung(100.0 + 1e-12, 170.0)).unwrap();
    assert!(
        r.springs.at_rest(),
        "a target off by rounding leaves the spring at rest"
    );
    assert_eq!(shown_width(&r), 100.0 + 1e-12, "it shows the new target");
    r.set_scene(sprung(101.0, 170.0)).unwrap();
    assert!(
        !r.springs.at_rest(),
        "control: a target a pixel away sets it moving"
    );
}

#[test]
fn a_drawable_without_a_spring_jumps() {
    let mut r = SceneHost::new();
    let mut a = sprung(100.0, 170.0);
    a["drawables"][0].as_object_mut().unwrap().remove("spring");
    let mut b = sprung(200.0, 170.0);
    b["drawables"][0].as_object_mut().unwrap().remove("spring");
    r.set_scene(a).unwrap();
    r.set_scene(b).unwrap();
    assert!(r.springs.is_empty() && r.springs.settled() && !r.is_animated());
}

#[test]
fn reduced_motion_snaps_a_spring_to_its_target() {
    let mut r = SceneHost::new();
    r.set_scene(sprung(100.0, 170.0)).unwrap();
    r.set_motion(false);
    r.set_scene(sprung(200.0, 170.0)).unwrap();
    assert!(r.springs.settled() && shown_width(&r) == 200.0);
    let mut moving = SceneHost::new();
    moving.set_scene(sprung(100.0, 170.0)).unwrap();
    moving.set_scene(sprung(200.0, 170.0)).unwrap();
    assert!(
        shown_width(&moving) == 100.0,
        "control: with motion it lags"
    );
    moving.set_motion(false);
    assert_eq!(
        shown_width(&moving),
        200.0,
        "turning motion off snaps what was in flight"
    );
}

#[test]
fn a_colour_springs_through_rgba() {
    let mut bank = spring::SpringBank::new();
    let a = sprung(10.0, 170.0);
    let mut b = sprung(10.0, 170.0);
    b["drawables"][0]["fill"] = serde_json::json!("#0000ff");
    bank.retarget(&a);
    bank.retarget(&b);
    bank.step(0.05);
    let fill = bank.apply(&b)["drawables"][0]["fill"]
        .as_str()
        .unwrap()
        .to_owned();
    assert!(
        fill.starts_with("rgba(") && fill != "rgba(255,0,0,1.000)",
        "{fill}"
    );
    bank.step(30.0);
    assert_eq!(
        bank.apply(&b)["drawables"][0]["fill"],
        "rgba(0,0,255,1.000)"
    );
}

#[test]
fn a_live_material_asks_for_frames_and_a_static_one_does_not() {
    let _assets = hold_assets();
    let scene = |live: bool| {
        serde_json::json!({
            "type": "canvas", "mode": "2d", "projection": "free", "scale": 1.0,
            "drawables": [{"type": "draw-shape", "id": "m", "shape": "rect",
                "position": {"x": 0, "y": 0}, "width": 10, "height": 10,
                "material": {"wgsl": "fn shade(px: Pixel) -> vec4<f32> { return px.color; }", "params": [], "live": live}}]
        })
    };
    let mut r = SceneHost::new();
    r.set_scene(scene(true)).unwrap();
    assert!(r.wants_frames());
    let mut still = SceneHost::new();
    still.set_scene(scene(false)).unwrap();
    assert!(
        !still.live_material && still.springs.settled(),
        "control: not live"
    );
}

fn live_at_rate(fps: Option<f64>) -> serde_json::Value {
    let mut material = serde_json::json!({"wgsl": "fn shade(px: Pixel) -> vec4<f32> { return px.color; }", "params": [], "live": true});
    if let Some(fps) = fps {
        material["fps"] = serde_json::json!(fps);
    }
    serde_json::json!({
        "type": "canvas", "mode": "2d", "projection": "free", "scale": 1.0,
        "drawables": [{"type": "draw-shape", "id": "m", "shape": "rect",
            "position": {"x": 0, "y": 0}, "width": 10, "height": 10, "material": material}]
    })
}

fn frames_asked(r: &mut SceneHost, ticks: impl IntoIterator<Item = f64>) -> usize {
    ticks
        .into_iter()
        .filter(|&ms| {
            r.set_clock(ms);
            r.wants_frames()
        })
        .count()
}

#[test]
fn a_live_material_at_a_declared_rate_asks_for_frames_only_at_that_rate() {
    let _assets = hold_assets();
    let sixty = (1..=60).map(|n| 1000.0 + f64::from(n) * 1000.0 / 60.0);
    let mut paced = SceneHost::new();
    paced.set_scene(live_at_rate(Some(15.0))).unwrap();
    paced.set_clock(1000.0);
    assert_eq!(
        frames_asked(&mut paced, sixty.clone()),
        15,
        "fifteen frames in a second of sixty ticks"
    );
    let mut every = SceneHost::new();
    every.set_scene(live_at_rate(None)).unwrap();
    every.set_clock(1000.0);
    assert_eq!(
        frames_asked(&mut every, sixty),
        60,
        "control: without a rate every tick asks"
    );
}

#[test]
fn a_paced_material_names_its_next_frame_and_a_resting_scene_needs_none() {
    let _assets = hold_assets();
    let mut paced = SceneHost::new();
    paced.set_scene(live_at_rate(Some(15.0))).unwrap();
    paced.set_clock(1010.0);
    paced.set_clock(1020.0);
    assert!(
        !paced.wants_frames(),
        "edge: between periods nothing is painted"
    );
    let wait = paced.next_frame_ms().expect("and the clock must go on");
    assert!(
        (wait - (16.0 * 1000.0 / 15.0 - 1020.0)).abs() < 1e-6,
        "{wait}"
    );
    paced.set_clock(1020.0 + wait + 0.001);
    assert!(paced.wants_frames(), "on time it paints");

    let mut every = SceneHost::new();
    every.set_scene(live_at_rate(None)).unwrap();
    every.set_clock(1000.0);
    assert_eq!(
        every.next_frame_ms(),
        Some(0.0),
        "control: without a rate, the next frame"
    );

    let mut still = SceneHost::new();
    still.set_scene(serde_json::json!({"type": "canvas", "mode": "2d", "projection": "free", "scale": 1.0,
        "drawables": [{"type": "draw-shape", "id": "s", "shape": "rect", "position": {"x": 0, "y": 0}, "width": 10, "height": 10}]})).unwrap();
    still.set_clock(1000.0);
    assert_eq!(still.next_frame_ms(), None, "control: nothing to wait for");
    for later in [1016.0, 2000.0, 3_600_000.0] {
        still.set_clock(later);
        assert!(
            !still.wants_frames(),
            "a host that stopped ticking missed nothing at {later}"
        );
    }
}

#[test]
fn a_clock_that_jumps_past_the_end_still_draws_the_settled_frame_once() {
    let _assets = hold_assets();
    use crate::mappers::emitter::fixtures::emitter;
    let mut burst = SceneHost::new();
    burst.set_epoch_clock(5400.0);
    burst
        .set_scene(
            serde_json::json!({"type": "canvas", "mode": "2d", "projection": "free", "scale": 1.0,
            "drawables": [emitter(serde_json::json!({"rate": 0, "burst": 4, "startMs": 5000}))]}),
        )
        .unwrap();
    burst.set_clock(1000.0);
    assert!(burst.frame_due(), "the burst lives");
    burst.set_clock(60_000.0);
    burst.set_epoch_clock(64_400.0);
    assert!(
        burst.frame_due(),
        "it ended between the ticks: its settled frame"
    );
    assert!(!burst.frame_due(), "once");

    let mut still = SceneHost::new();
    still.set_scene(serde_json::json!({"type": "canvas", "mode": "2d", "projection": "free", "scale": 1.0,
        "drawables": [{"type": "draw-shape", "id": "s", "shape": "rect", "position": {"x": 0, "y": 0}, "width": 10, "height": 10}]})).unwrap();
    still.set_clock(1000.0);
    assert!(!still.frame_due(), "control: a scene that never moved");
}

#[test]
fn a_rendered_host_asks_for_one_more_tick() {
    let _assets = hold_assets();
    let mut still = SceneHost::new();
    still.refresh_assets();
    assert_eq!(
        still.again_ms(),
        None,
        "control: nothing drawn, nothing owed"
    );
    still.rendered();
    assert_eq!(still.again_ms(), Some(0.0));
    assert_eq!(still.again_ms(), None);
}

#[test]
fn a_flat_scene_that_replaces_a_moving_3d_view_goes_to_sleep() {
    let _assets = hold_assets();
    let mut host = SceneHost::new();
    host.set_scene(board_3d()).unwrap();
    host.set_clock(1000.0);
    host.zoom(0.5, 10.0, 10.0);
    assert_eq!(host.next_frame_ms(), Some(0.0), "control: the camera moves");
    host.set_scene(serde_json::json!({"type": "canvas", "mode": "2d", "projection": "free", "scale": 1.0,
        "drawables": [{"type": "draw-shape", "id": "s", "shape": "rect", "position": {"x": 0, "y": 0}, "width": 10, "height": 10}]})).unwrap();
    host.refresh_assets();
    host.set_clock(1016.0);
    assert_eq!(host.next_frame_ms(), None);
}

#[test]
fn an_asset_that_lands_is_answered_once() {
    let _assets = hold_assets();
    let mut r = SceneHost::new();
    r.set_scene(live_at_rate(None)).unwrap();
    r.refresh_assets();
    assert!(!r.refresh_assets(), "control: nothing landed");
    asset::register_asset("test://landed", std::sync::Arc::from(vec![0u8]), None);
    assert!(r.refresh_assets());
    assert!(!r.refresh_assets());
}

#[test]
fn a_material_rate_that_is_not_a_positive_number_is_refused() {
    for bad in [0.0, -5.0] {
        let err = SceneHost::new()
            .set_scene(live_at_rate(Some(bad)))
            .unwrap_err();
        assert!(format!("{err:?}").contains("material.fps"), "{err:?}");
    }
}

#[test]
fn a_refused_scene_leaves_the_springs_as_they_were() {
    let scene = |w: f64, origin: &str| {
        serde_json::json!({
            "type": "canvas", "mode": "2d", "projection": "free", "scale": 1.0,
            "drawables": [
                {"type": "draw-shape", "id": "card", "shape": "rect", "position": {"x": 0, "y": 0}, "width": w, "height": 10,
                    "fill": "#000000", "spring": {"stiffness": 170, "damping": 26}},
                {"type": "draw-shape", "id": "dot", "shape": "rect", "origin": origin, "position": {"x": 0, "y": 0}, "width": 2, "height": 2, "fill": "#000000"}
            ]
        })
    };
    let mut r = SceneHost::new();
    r.set_scene(scene(10.0, "")).unwrap();
    r.set_scene(scene(10.0, "")).unwrap();
    assert!(r.springs.settled());
    assert!(
        r.set_scene(scene(50.0, "missing")).is_err(),
        "a drawable naming an origin the frame lacks is refused"
    );
    assert!(
        r.springs.settled(),
        "the refused scene's spring target is put back"
    );
    let mut moved = SceneHost::new();
    moved.set_scene(scene(10.0, "")).unwrap();
    moved.set_scene(scene(10.0, "")).unwrap();
    moved.set_scene(scene(50.0, "")).unwrap();
    assert!(
        !moved.springs.settled(),
        "control: the same move in a scene that maps sets the spring moving"
    );
}

#[test]
fn a_live_material_inside_a_group_marks_the_scene_live() {
    let _assets = hold_assets();
    let scene = |live: bool| {
        serde_json::json!({
            "type": "canvas", "mode": "2d", "projection": "free", "scale": 1.0,
            "drawables": [{"type": "draw-group", "id": "g", "position": {"x": 0, "y": 0}, "items": [
                {"type": "draw-shape", "id": "m", "shape": "rect", "position": {"x": 0, "y": 0}, "width": 10, "height": 10,
                    "material": {"wgsl": "fn shade(px: Pixel) -> vec4<f32> { return px.color; }", "params": [], "live": live}}]}]
        })
    };
    let mut r = SceneHost::new();
    r.set_scene(scene(true)).unwrap();
    assert!(r.live_material && r.wants_frames());
    r.set_scene(scene(false)).unwrap();
    assert!(
        !r.live_material,
        "control: the same group with a still material"
    );
}

#[test]
fn headless_renderer_can_be_created() {
    // This test only runs where an adapter exists, so we ignore failures.
    let _ = Canvas::new_headless();
}

#[test]
fn packet_roundtrips_through_json() {
    let packet = GameRenderPacket {
        pattern: "canvas-2d".into(),
        width: 800.0,
        height: 600.0,
        draw_commands: vec![packet::DrawCommand::Clear {
            color: [0.0, 0.0, 0.0, 1.0],
        }]
        .into(),
        ..Default::default()
    };
    let json = serde_json::to_string(&packet).unwrap();
    let parsed: GameRenderPacket = orbital_core_base::json_value::from_json_str(&json).unwrap();
    assert_eq!(parsed.pattern, "canvas-2d");
    assert_eq!(parsed.width, 800.0);
}

/// A retina phone surface (e.g. 1206x2172) exceeds the WebGL2-downlevel 2048 texture cap;
/// the device must request the adapter's real resolution limits or `Surface::configure` aborts.
#[test]
fn device_requests_the_adapter_texture_resolution() {
    let mut renderer = match Canvas::new_headless() {
        Ok(r) => r,
        Err(_) => return,
    };
    let packet = GameRenderPacket {
        width: 8.0,
        height: 8.0,
        ..Default::default()
    };
    if renderer.render_packet_to_rgba(&packet).is_err() {
        return; // no adapter — skip
    }
    let resources = renderer.device_resources.as_ref().expect("device created");
    let Some(adapter) = resources.adapter.as_ref() else {
        return;
    };
    let adapter_limits = adapter.limits();
    let device_limits = resources.device.limits();
    assert_eq!(
        device_limits.max_texture_dimension_2d,
        adapter_limits.max_texture_dimension_2d
    );
    assert!(
        device_limits.max_texture_dimension_2d >= 4096
            || adapter_limits.max_texture_dimension_2d < 4096
    );
    // The shared device is compute-capable; the WebGL2 downlevel contract would zero these.
    assert!(device_limits.max_compute_workgroups_per_dimension > 0);
    assert!(device_limits.max_storage_buffers_per_shader_stage > 0);
    // Control: the rest stays at the downlevel defaults.
    assert_eq!(
        device_limits.max_bind_groups,
        wgpu::Limits::downlevel_defaults().max_bind_groups
    );
}

/// Golden test: a Clear + Quad packet must produce a non-blank RGBA buffer.
///
/// Skipped when no GPU adapter is available (CI without a GPU).
#[test]
fn headless_rgba_golden_packet_is_non_blank() {
    let mut renderer = match Canvas::new_headless() {
        Ok(r) => r,
        Err(_) => return, // no adapter — skip
    };

    let packet = GameRenderPacket {
        pattern: "canvas-2d".into(),
        width: 64.0,
        height: 64.0,
        draw_commands: vec![
            packet::DrawCommand::Clear {
                color: [0.1, 0.2, 0.3, 1.0],
            },
            packet::DrawCommand::Quad {
                rect: packet::Rect {
                    x: 8.0,
                    y: 8.0,
                    w: 48.0,
                    h: 48.0,
                },
                color: [1.0, 0.0, 0.0, 1.0],
            },
        ]
        .into(),
        ..Default::default()
    };

    let rgba = match renderer.render_packet_to_rgba(&packet) {
        Ok(buf) => buf,
        Err(_) => return, // no GPU — skip gracefully
    };

    assert_eq!(rgba.len(), 64 * 64 * 4, "buffer length mismatch");

    // At least one non-zero pixel must be present (the red quad or the tinted background).
    let all_zero = rgba.iter().all(|&b| b == 0);
    assert!(
        !all_zero,
        "headless RGBA buffer is entirely blank — renderer produced no output"
    );

    // The quad covers pixels [8..56, 8..56]; sample the center to check it's red-dominant.
    let cx = 32usize;
    let cy = 32usize;
    let base = (cy * 64 + cx) * 4;
    let r = rgba[base];
    let g = rgba[base + 1];
    assert!(
        r > g,
        "center pixel should be red-dominant (got r={r} g={g})"
    );
}

/// Adversarial (non-vacuous): an empty packet (no draw commands) must yield a blank/cleared
/// buffer — proving the non-blank assertion in the golden test is not vacuous.
///
/// Skipped when no GPU adapter is available.
#[test]
fn headless_rgba_blank_packet_stays_blank() {
    let mut renderer = match Canvas::new_headless() {
        Ok(r) => r,
        Err(_) => return, // no adapter — SKIP
    };

    // Zero draw commands: the render pass clears to TRANSPARENT (0,0,0,0).
    let packet = GameRenderPacket {
        pattern: "canvas-2d".into(),
        width: 32.0,
        height: 32.0,
        draw_commands: vec![].into(),
        ..Default::default()
    };

    let rgba = match renderer.render_packet_to_rgba(&packet) {
        Ok(buf) => buf,
        Err(_) => return, // no GPU — SKIP
    };

    assert_eq!(
        rgba.len(),
        32 * 32 * 4,
        "buffer length mismatch for blank packet"
    );

    // Every byte must be 0: the clear color is TRANSPARENT and no quads were drawn.
    let all_zero = rgba.iter().all(|&b| b == 0);
    assert!(
        all_zero,
        "blank packet produced a non-zero pixel — renderer may carry state across calls"
    );
}

fn floor_plan(editable: bool) -> serde_json::Value {
    serde_json::json!({
        "type": "positioned-canvas", "width": 600, "height": 400, "editable": editable,
        "selectEvent": "SELECT_TABLE", "moveEvent": "MOVE_TABLE",
        "items": [{"id": "t1", "label": "T1", "x": 40, "y": 40, "capacity": 4, "status": "empty", "shape": "round"}]
    })
}

#[test]
fn dragging_an_item_past_the_slop_queues_clamped_moves_and_suppresses_the_tap() {
    let mut r = Canvas::new_headless().expect("headless");
    r.set_scene(floor_plan(true)).expect("scene");
    r.input("touch-down", 60.0, 60.0, 0, None);
    r.input("touch-move", 64.0, 60.0, 0, None);
    assert!(
        r.take_scene_events().is_empty(),
        "inside the tap slop nothing moves"
    );
    r.input("touch-move", 160.0, 100.0, 0, None);
    r.input("touch-up", 160.0, 100.0, 0, None);
    let events = r.take_scene_events();
    assert_eq!(
        events.len(),
        1,
        "one move, and no select tap after a drag: {events:?}"
    );
    assert_eq!(events[0].event, "MOVE_TABLE");
    assert_eq!(
        events[0].delivered(),
        serde_json::json!({"id": "t1", "x": 140.0, "y": 80.0}),
        "the item keeps its grab offset"
    );
    r.input("touch-down", 60.0, 60.0, 0, None);
    r.input("touch-move", 2000.0, 2000.0, 0, None);
    let clamped = r.take_scene_events();
    assert_eq!(
        clamped[0].delivered(),
        serde_json::json!({"id": "t1", "x": 504.0, "y": 304.0}),
        "clamped to the plan: 600-96, 400-96"
    );
}

#[test]
fn a_plain_tap_selects_and_a_read_only_plan_does_not_drag() {
    let mut r = Canvas::new_headless().expect("headless");
    r.set_scene(floor_plan(true)).expect("scene");
    r.input("touch-down", 60.0, 60.0, 0, None);
    r.input("touch-up", 61.0, 60.0, 0, None);
    let tap = r.take_scene_events();
    assert_eq!(tap[0].event, "SELECT_TABLE");
    r.set_scene(floor_plan(false)).expect("scene");
    r.input("touch-down", 60.0, 60.0, 0, None);
    r.input("touch-move", 160.0, 100.0, 0, None);
    assert!(
        r.take_scene_events().is_empty(),
        "control: not editable, no drag"
    );
}

#[test]
fn settling_assets_remaps_a_scene_whose_sprite_sheet_was_still_loading() {
    let _assets = hold_assets();
    let dir = std::env::temp_dir().join("orbital-canvas-settle-test");
    std::fs::create_dir_all(&dir).expect("tempdir");
    image::RgbaImage::from_pixel(32, 32, image::Rgba([10, 200, 90, 255]))
        .save(dir.join("sheet.png"))
        .expect("png");
    std::fs::write(
        dir.join("atlas.json"),
        r#"{"imagePath":"sheet.png","subTextures":{"gem.png":{"x":0,"y":0,"width":16,"height":16}}}"#,
    )
    .expect("atlas");
    let node = |atlas: &str| {
        serde_json::json!({
            "type": "atlas-image", "size": 32,
            "asset": {"url": format!("file://{}", dir.join("sheet.png").display()), "atlas": atlas, "sprite": "gem.png"}
        })
    };
    let sprites = |r: &Canvas| {
        r.packet.as_ref().map_or(0, |p| {
            p.draw_commands
                .iter()
                .filter(|c| matches!(c, packet::DrawCommand::Sprite { .. }))
                .count()
        })
    };
    let mut r = Canvas::new_headless().expect("headless");
    r.set_scene(node(&format!(
        "file://{}",
        dir.join("atlas.json").display()
    )))
    .expect("scene");
    r.settle_assets(std::time::Duration::from_secs(5));
    assert_eq!(
        sprites(&r),
        1,
        "once the atlas has loaded the sprite is drawn"
    );
    let mut missing = Canvas::new_headless().expect("headless");
    missing
        .set_scene(node(&format!(
            "file://{}",
            dir.join("absent.json").display()
        )))
        .expect("scene");
    missing.settle_assets(std::time::Duration::from_secs(5));
    assert_eq!(
        sprites(&missing),
        0,
        "control: an atlas that never loads draws nothing, and settling still returns"
    );
}

fn board_3d() -> serde_json::Value {
    serde_json::json!({"type": "canvas", "mode": "3d", "tileClickEvent": "TILE",
        "drawables": [{"type": "draw-mesh", "position": {"x": 2, "y": 2}}]})
}

#[test]
fn a_click_on_a_3d_board_queues_its_tile_event() {
    let mut host = SceneHost::new();
    host.set_viewport(800, 600);
    host.set_scene(board_3d()).unwrap();
    assert!(host.view3d.is_some());
    host.input("touch-down", 400.0, 300.0, 0, None);
    host.input("touch-up", 400.0, 300.0, 0, None);
    let events = host.take_scene_events();
    assert_eq!(events.len(), 1, "{events:?}");
    assert_eq!(events[0].event, "TILE");
    assert!(
        events[0].delivered().get("x").is_some() && events[0].delivered().get("unitId").is_none()
    );

    let mut silent = board_3d();
    silent.as_object_mut().unwrap().remove("tileClickEvent");
    host.set_scene(silent).unwrap();
    host.input("touch-down", 400.0, 300.0, 0, None);
    host.input("touch-up", 400.0, 300.0, 0, None);
    assert!(
        host.take_scene_events().is_empty(),
        "no declared event, nothing queued"
    );
}

#[test]
fn dragging_a_3d_scene_orbits_its_camera() {
    let camera = |host: &SceneHost| {
        host.frame_packet()
            .unwrap()
            .draw_commands
            .iter()
            .find_map(|c| match c {
                packet::DrawCommand::Scene3D { scene } => Some(scene.camera),
                _ => None,
            })
    };
    let mut host = SceneHost::new();
    host.set_viewport(800, 600);
    host.set_scene(board_3d()).unwrap();
    let before = camera(&host).unwrap();
    host.input("touch-down", 400.0, 300.0, 0, None);
    host.input("touch-move", 520.0, 300.0, 0, None);
    host.input("touch-up", 520.0, 300.0, 0, None);
    host.set_clock(16.0);
    host.set_clock(1000.0);
    assert_ne!(camera(&host).unwrap().eye, before.eye);
    assert!(host.take_scene_events().is_empty(), "a drag is not a click");
    let orbited = camera(&host).unwrap().eye;
    assert!(host.zoom(1.1, 400.0, 300.0), "a 3D scene takes the wheel");
    host.set_clock(2000.0);
    assert_ne!(
        camera(&host).unwrap().eye,
        orbited,
        "the wheel dollies the camera"
    );

    host.set_scene(serde_json::json!({"type": "canvas", "drawables": []}))
        .unwrap();
    assert!(host.view3d.is_none(), "a 2D scene has no 3D view");
    assert!(
        !host.zoom(1.1, 10.0, 10.0),
        "a still 2D scene leaves the wheel to the page"
    );
}

#[test]
fn input_events_are_queued_and_drained() {
    let mut renderer = Canvas::new_headless().expect("headless must construct");

    assert!(renderer.input("pointerdown", 10.0, 20.0, 0, None));
    assert!(renderer.input("keydown", 0.0, 0.0, 0, Some("Space")));
    assert_eq!(renderer.input_queue.len(), 2, "two events should be queued");

    let events = renderer.take_input_events();
    assert_eq!(events.len(), 2);
    assert_eq!(events[0].event_type, "pointerdown");
    assert_eq!(events[0].x, 10.0);
    assert_eq!(events[0].y, 20.0);
    assert_eq!(events[1].event_type, "keydown");
    assert_eq!(events[1].key.as_deref(), Some("Space"));
    assert!(
        renderer.input_queue.is_empty(),
        "take_input_events must drain the queue"
    );
}

#[test]
fn render_drains_input_queue() {
    let mut renderer = Canvas::new_headless().expect("headless must construct");
    renderer.input("pointermove", 5.0, 5.0, 0, None);
    assert_eq!(renderer.input_queue.len(), 1);
    // render() drains even in headless mode (no surface → no GPU call).
    renderer.render().expect("headless render must not error");
    assert!(
        renderer.input_queue.is_empty(),
        "render must drain input queue"
    );
}

/// Golden test for the host-device path: the same Clear+Quad packet through
/// `SharedDeviceRenderer` on an externally-created device must produce the
/// same red-dominant center pixel as the owned-device path.
#[test]
fn shared_device_renderer_golden_packet_is_non_blank() {
    let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
        backends: wgpu::Backends::all(),
        flags: wgpu::InstanceFlags::default(),
        memory_budget_thresholds: wgpu::MemoryBudgetThresholds::default(),
        backend_options: wgpu::BackendOptions::default(),
    });
    let adapter = match pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        compatible_surface: None,
        force_fallback_adapter: false,
    })) {
        Ok(a) => a,
        Err(_) => return, // no adapter — skip
    };
    let (device, queue) =
        match pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            required_features: wgpu::Features::empty(),
            required_limits: wgpu::Limits::downlevel_webgl2_defaults(),
            label: Some("shared-device test"),
            memory_hints: wgpu::MemoryHints::Performance,
            trace: wgpu::Trace::Off,
        })) {
            Ok(dq) => dq,
            Err(_) => return, // no device — skip
        };

    let mut renderer = crate::SharedDeviceRenderer::new(
        std::sync::Arc::new(device),
        std::sync::Arc::new(queue),
        wgpu::TextureFormat::Rgba8Unorm,
    );

    let packet = GameRenderPacket {
        pattern: "canvas-2d".into(),
        width: 64.0,
        height: 64.0,
        draw_commands: vec![
            packet::DrawCommand::Clear {
                color: [0.1, 0.2, 0.3, 1.0],
            },
            packet::DrawCommand::Quad {
                rect: packet::Rect {
                    x: 8.0,
                    y: 8.0,
                    w: 48.0,
                    h: 48.0,
                },
                color: [1.0, 0.0, 0.0, 1.0],
            },
        ]
        .into(),
        ..Default::default()
    };

    let target = renderer.device().create_texture(&wgpu::TextureDescriptor {
        label: Some("shared-device test target"),
        size: wgpu::Extent3d {
            width: 64,
            height: 64,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });

    assert!(
        renderer.render_packet_to_texture(&packet, &target),
        "quad content expected"
    );

    let encoder = renderer
        .device()
        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("readback"),
        });
    let rgba = match crate::texture::copy_texture_to_rgba(
        renderer.device(),
        renderer.queue(),
        encoder,
        &target,
        64,
        64,
    ) {
        Ok(buf) => buf,
        Err(_) => return,
    };

    assert_eq!(rgba.len(), 64 * 64 * 4);
    let base = (32 * 64 + 32) * 4;
    assert!(
        rgba[base] > rgba[base + 1],
        "center pixel should be red-dominant (got r={} g={})",
        rgba[base],
        rgba[base + 1]
    );
}

/// Full sprite chain: a 2×2 PNG fetched through the asset cache must
/// upload + draw through the textured pipeline onto the target.
#[test]
fn shared_device_renderer_draws_fetched_sprite() {
    let _assets = hold_assets();
    let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
        backends: wgpu::Backends::all(),
        flags: wgpu::InstanceFlags::default(),
        memory_budget_thresholds: wgpu::MemoryBudgetThresholds::default(),
        backend_options: wgpu::BackendOptions::default(),
    });
    let adapter = match pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        compatible_surface: None,
        force_fallback_adapter: false,
    })) {
        Ok(a) => a,
        Err(_) => return, // no adapter — skip
    };
    let (device, queue) =
        match pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            required_features: wgpu::Features::empty(),
            required_limits: wgpu::Limits::downlevel_webgl2_defaults(),
            label: Some("sprite test"),
            memory_hints: wgpu::MemoryHints::Performance,
            trace: wgpu::Trace::Off,
        })) {
            Ok(dq) => dq,
            Err(_) => return, // no device — skip
        };

    // Fixture: a uniform-red 2×2 PNG (uniform color → filtering can't leak).
    let dir =
        std::env::temp_dir().join(format!("orbital-canvas-sprite-test-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("tempdir");
    let path = dir.join("red.png");
    image::RgbaImage::from_pixel(2, 2, image::Rgba([255, 0, 0, 255]))
        .save(&path)
        .expect("write fixture");
    let url = format!("file://{}", path.display());

    // Wait for the async fetch to land (file reads are instant, but the
    // cache resolves on a spawned thread).
    let mut ready = false;
    for _ in 0..200 {
        if crate::asset::asset_bytes(&url).is_some() {
            ready = true;
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    assert!(ready, "fixture must arrive within 2s");

    let mut renderer = crate::SharedDeviceRenderer::new(
        std::sync::Arc::new(device),
        std::sync::Arc::new(queue),
        wgpu::TextureFormat::Rgba8Unorm,
    );

    let packet = GameRenderPacket {
        pattern: "canvas-2d".into(),
        width: 8.0,
        height: 8.0,
        draw_commands: vec![packet::DrawCommand::Sprite {
            texture: url.clone(),
            src: packet::Rect {
                x: 0.0,
                y: 0.0,
                w: 2.0,
                h: 2.0,
            },
            dst: packet::Rect {
                x: 0.0,
                y: 0.0,
                w: 8.0,
                h: 8.0,
            },
            rotation: 0.0,
            opacity: 1.0,
            flip_x: false,
            flip_y: false,
            tint: None,
        }]
        .into(),
        ..Default::default()
    };

    let target = renderer.device().create_texture(&wgpu::TextureDescriptor {
        label: Some("sprite test target"),
        size: wgpu::Extent3d {
            width: 8,
            height: 8,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });

    assert!(
        renderer.render_packet_to_texture(&packet, &target),
        "sprite should draw"
    );

    let encoder = renderer
        .device()
        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("readback"),
        });
    let rgba = match crate::texture::copy_texture_to_rgba(
        renderer.device(),
        renderer.queue(),
        encoder,
        &target,
        8,
        8,
    ) {
        Ok(buf) => buf,
        Err(_) => return,
    };

    let base = (4 * 8 + 4) * 4;
    assert!(
        rgba[base] > 200 && rgba[base + 1] < 60 && rgba[base + 2] < 60,
        "center pixel must be the sprite's red (got r={} g={} b={})",
        rgba[base],
        rgba[base + 1],
        rgba[base + 2]
    );
}

fn pulse_scene() -> serde_json::Value {
    serde_json::json!({"type": "svg-pulse", "rings": 3})
}

fn ring_alpha(p: &GameRenderPacket) -> f32 {
    let (fade, ring) = match &p.draw_commands[1] {
        packet::DrawCommand::Faded {
            opacity, commands, ..
        } => (*opacity, &commands[0]),
        other => (1.0, other),
    };
    match ring {
        packet::DrawCommand::Path {
            stroke: Some(s), ..
        } => s.color[3] * fade,
        other => panic!("expected the first ring, got {other:?}"),
    }
}

#[test]
fn an_animated_scene_asks_for_frames_and_reduced_motion_stops_them() {
    let _assets = hold_assets();
    let mut r = Canvas::new_headless().unwrap();
    r.set_scene(pulse_scene()).unwrap();
    assert!(r.is_animated() && r.wants_frames());
    r.set_motion(false);
    assert!(!r.is_animated(), "the host forbids motion");
    r.set_motion(true);
    assert!(r.is_animated(), "control: allowed again");
}

#[test]
fn a_model_that_arrives_and_cannot_be_drawn_says_so() {
    use orbital_canvas_paint::scene3d::gltf::fixtures;
    let _assets = hold_assets();
    let shown = |url: &str, model: Vec<u8>| {
        let tree: orbital_core_base::value::Value =
            orbital_core_base::json_value::from_json_value(&serde_json::json!({
            "type": "draw-sprite", "id": "tree", "position": {"x": 3, "y": 2}, "width": 2,
            "asset": {"url": url, "role": "decoration", "category": "nature", "dimension": "3d"}}))
            .unwrap();
        let mut host = SceneHost::new();
        let props = kernel_scene3d_props(&[tree], 1.0, false);
        host.set_scene(mappers::scene::host_node(
            "canvas",
            serde_json::to_value(&props).unwrap(),
            None,
        ))
        .unwrap();
        assert_eq!(
            host.layout_fault(),
            None,
            "control: a model still on its way is no fault"
        );
        asset::register_asset(url, model.into(), Some("model/gltf-binary"));
        host.refresh_assets();
        host.layout_fault().map(str::to_string)
    };
    let refused = fixtures::glb(
        &serde_json::json!({"asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": []}], "extensionsUsed": ["KHR_materials_ior"]}),
        &[],
    );
    let fault =
        shown("data:model/gltf-binary;base64,!late-refused", refused).expect("the refusal is told");
    assert!(fault.contains("KHR_materials_ior"), "{fault}");
    assert_eq!(
        shown(
            "data:model/gltf-binary;base64,!late-plain",
            fixtures::rig(fixtures::rig_material())
        ),
        None,
        "control: one it can draw"
    );
}

#[test]
fn a_static_scene_runs_no_frame_loop() {
    let _assets = hold_assets();
    let mut r = Canvas::new_headless().unwrap();
    r.set_scene(serde_json::json!({"type": "svg-ring", "r": 30}))
        .unwrap();
    assert!(!r.is_animated());
    if asset::pending() == 0 && asset::generation() == r.asset_generation {
        assert!(
            !r.wants_frames(),
            "nothing animates and nothing is arriving"
        );
    }
    let mut off = Canvas::new_headless().unwrap();
    off.set_scene(serde_json::json!({"type": "svg-pulse", "animated": false}))
        .unwrap();
    assert!(
        !off.is_animated(),
        "control: svg-pulse with animated false declares no motion"
    );
    let mut themed = Canvas::new_headless().unwrap();
    let mut node = pulse_scene();
    node["canvasTheme"] = serde_json::json!({"motion": {"enabled": false}});
    themed.set_scene(node).unwrap();
    assert!(
        !themed.is_animated(),
        "the theme's motion switch is honoured"
    );
}

fn reveal_host(at: f64, motion: bool) -> Canvas {
    let mut renderer = Canvas::new_headless().unwrap();
    renderer.set_motion(motion);
    renderer
        .set_scene(serde_json::json!({
            "type": "canvas", "mode": "2d", "projection": "free", "scale": 1,
            "drawables": [{"type": "draw-text", "text": "abcdef", "color": "#000000",
                "font": "12px sans-serif", "anchor": "top-left", "position": {"x": 5, "y": 5},
                "reveal": {"startMs": 1000, "perGlyphMs": 100, "durationMs": 100}}]
        }))
        .unwrap();
    renderer.set_epoch_clock(at);
    renderer
}

fn painted_glyphs(renderer: &Canvas) -> Vec<String> {
    renderer
        .frame_packet()
        .unwrap()
        .draw_commands
        .iter()
        .filter_map(|c| match c {
            packet::DrawCommand::Text { text, .. } => Some(text.clone()),
            _ => None,
        })
        .collect()
}

#[test]
fn wants_frames_while_particles_live_and_not_after() {
    let _assets = hold_assets();
    let host = |node: serde_json::Value, at: f64| {
        let mut host = SceneHost::new();
        host.set_epoch_clock(at);
        host.set_scene(
            serde_json::json!({"type": "canvas", "mode": "2d", "projection": "free", "scale": 1.0,
            "drawables": [node]}),
        )
        .unwrap();
        host
    };
    use crate::mappers::emitter::fixtures::emitter;
    let burst = emitter(serde_json::json!({"rate": 0, "burst": 4, "startMs": 5000}));
    assert!(host(burst.clone(), 5400.0).wants_frames());
    assert!(!host(burst, 6100.0).wants_frames(), "the burst has died");
    assert!(
        host(emitter(serde_json::json!({})), 60_000.0).wants_frames(),
        "a rate emitter keeps emitting"
    );
    let still = serde_json::json!({"type": "draw-shape", "shape": "rect", "position": {"x": 0, "y": 0}, "width": 4, "height": 4, "fill": "#fff"});
    assert!(
        !host(still, 6100.0).wants_frames(),
        "control: a static scene needs none"
    );
}

#[test]
fn a_text_reveal_wants_frames_while_it_runs_and_not_after() {
    let _assets = hold_assets();
    assert!(painted_glyphs(&reveal_host(500.0, true)).is_empty());
    assert!(
        reveal_host(500.0, true).wants_frames(),
        "it has not started"
    );
    let mid = reveal_host(1250.0, true);
    assert_eq!(painted_glyphs(&mid), ["a", "b", "c"]);
    assert!(mid.wants_frames());
    let done = reveal_host(1600.0, true);
    assert_eq!(painted_glyphs(&done), ["abcdef"]);
    assert!(!done.wants_frames(), "the reveal has ended");
}

#[test]
fn reduced_motion_draws_a_text_reveal_complete_and_asks_for_no_frames() {
    let _assets = hold_assets();
    let off = reveal_host(1050.0, false);
    assert_eq!(painted_glyphs(&off), ["abcdef"]);
    assert!(!off.wants_frames());
    assert_eq!(
        painted_glyphs(&reveal_host(1050.0, true)),
        ["a"],
        "control: motion on reveals"
    );
}

fn started_host(at: f64, motion: bool, looping: bool) -> Canvas {
    let mut renderer = Canvas::new_headless().unwrap();
    renderer.set_motion(motion);
    renderer
        .set_scene(serde_json::json!({
            "type": "canvas", "mode": "2d", "projection": "free", "scale": 1,
            "drawables": [{"type": "draw-text", "text": "hi", "color": "#000000",
                "font": "12px sans-serif", "position": {"x": 5, "y": 5},
                "animation": {"startMs": 5000, "durationMs": 1000, "loop": looping,
                    "keyframes": [{"at": 0, "opacity": 1}, {"at": 1, "opacity": 0.25}]}}]
        }))
        .unwrap();
    renderer.set_epoch_clock(at);
    renderer
}

fn text_alpha(renderer: &Canvas) -> f32 {
    renderer
        .frame_packet()
        .unwrap()
        .draw_commands
        .iter()
        .find_map(|c| match c {
            packet::DrawCommand::Text { color, .. } => Some(color[3]),
            _ => None,
        })
        .unwrap()
}

#[test]
fn a_start_ms_animation_wants_frames_until_it_ends_and_reduced_motion_shows_its_end() {
    let _assets = hold_assets();
    assert!(
        started_host(4000.0, true, false).wants_frames(),
        "it has not started"
    );
    let mid = started_host(5500.0, true, false);
    assert!(mid.wants_frames() && (text_alpha(&mid) - 0.625).abs() < 1e-3);
    let done = started_host(7000.0, true, false);
    assert!(!done.wants_frames(), "it has ended");
    assert!((text_alpha(&done) - 0.25).abs() < 1e-3);
    assert!(
        started_host(7000.0, true, true).wants_frames(),
        "control: a loop never ends"
    );
    let off = started_host(4000.0, false, false);
    assert!(!off.wants_frames());
    assert!(
        (text_alpha(&off) - 0.25).abs() < 1e-3,
        "reduced motion shows the end state"
    );
}

#[test]
fn a_scene_is_read_for_what_keeps_it_moving_once_when_set_not_at_every_frame() {
    let _assets = hold_assets();
    let mut renderer = started_host(4000.0, true, false);
    let reads = renderer.liveness_reads();
    for (at, moving) in [
        (4000.0, true),
        (5500.0, true),
        (5999.0, true),
        (6000.0, false),
        (9000.0, false),
    ] {
        renderer.set_epoch_clock(at);
        assert_eq!(renderer.wants_frames(), moving, "at {at}");
        renderer.frame_packet().unwrap();
    }
    assert_eq!(
        renderer.liveness_reads(),
        reads,
        "no frame walks the scene again"
    );
    renderer
        .set_scene(serde_json::json!({"type": "canvas", "mode": "2d", "projection": "free", "scale": 1, "drawables": []}))
        .unwrap();
    assert_eq!(
        renderer.liveness_reads(),
        reads + 1,
        "control: a new scene is read once"
    );
    assert!(!renderer.wants_frames());
}

#[test]
fn the_frame_follows_the_host_clock_from_its_first_value() {
    let mut r = Canvas::new_headless().unwrap();
    r.set_scene(pulse_scene()).unwrap();
    r.set_clock(90_000.0);
    let first = r.frame_packet().unwrap();
    r.set_clock(91_000.0);
    let later = r.frame_packet().unwrap();
    assert_ne!(
        ring_alpha(&first),
        ring_alpha(&later),
        "a second on, the first ring has faded"
    );
    assert!(
        (ring_alpha(&first) - 0.4).abs() < 1e-3,
        "t=0 is the 0% keyframe: the web's opacity 0.4"
    );
    r.set_clock(91_000.0);
    assert_eq!(
        ring_alpha(&r.frame_packet().unwrap()),
        ring_alpha(&later),
        "the same time is the same frame"
    );
}

fn first_ring_base(r: &Canvas) -> f32 {
    ring_alpha(r.packet.as_ref().unwrap())
}

#[test]
fn a_new_scene_does_not_restart_the_clock_and_motion_off_draws_the_rest_frame() {
    let mut r = Canvas::new_headless().unwrap();
    r.set_scene(pulse_scene()).unwrap();
    r.set_clock(5_000.0);
    r.set_clock(5_500.0);
    let before = r.frame_packet().unwrap();
    r.set_scene(pulse_scene()).unwrap();
    let after = r.frame_packet().unwrap();
    assert_eq!(
        ring_alpha(&before),
        ring_alpha(&after),
        "phase survives a scene update"
    );
    r.set_motion(false);
    let rest = r.frame_packet().unwrap();
    assert_eq!(
        ring_alpha(&rest),
        first_ring_base(&r),
        "reduced motion: the rest frame"
    );
    assert_ne!(ring_alpha(&rest), ring_alpha(&after));
}

#[test]
fn without_a_host_clock_the_scene_draws_its_first_frame() {
    let mut r = Canvas::new_headless().unwrap();
    r.set_scene(pulse_scene()).unwrap();
    let unclocked = r.frame_packet().unwrap();
    r.set_clock(123.0);
    assert_eq!(
        ring_alpha(&unclocked),
        ring_alpha(&r.frame_packet().unwrap()),
        "t=0 either way"
    );
}

fn wheel_scene(declared: bool) -> serde_json::Value {
    let mut scene = moves_scene("all");
    scene["drawables"][0]["wheel"] = serde_json::json!(true);
    scene["drawables"].as_array_mut().unwrap().push(serde_json::json!({"type": "draw-shape", "id": "c",
        "shape": "rect", "anchor": "top-left", "position": {"x": 0, "y": 50}, "width": 100, "height": 40,
        "fill": "#000000", "hit": true}));
    if declared {
        scene["wheelEvent"] = serde_json::json!("WHEEL");
    }
    scene
}

#[test]
fn the_wheel_over_a_region_that_takes_it_sends_its_target_and_deltas() {
    let mut r = SceneHost::new();
    r.set_scene(wheel_scene(true)).unwrap();
    assert!(
        r.wheel(10.0, 10.0, 3.0, -40.0, false),
        "a region declaring wheel keeps it from the page"
    );
    let sent = r.take_scene_events();
    assert_eq!(sent.len(), 1);
    assert_eq!(sent[0].event, "WHEEL");
    assert_eq!(
        sent[0].payload,
        serde_json::json!({"target": "b", "x": 10.0, "y": 10.0, "dx": 3.0, "dy": -40.0, "zoom": false})
    );
}

#[test]
fn control_the_wheel_over_a_hit_region_without_wheel_is_the_pages() {
    let mut r = SceneHost::new();
    r.set_scene(wheel_scene(true)).unwrap();
    assert!(
        !r.wheel(10.0, 60.0, 0.0, 40.0, false),
        "a plain hit region leaves the wheel to the page"
    );
    assert!(r.take_scene_events().is_empty());
}

#[test]
fn control_the_wheel_off_every_region_is_the_pages() {
    let mut r = SceneHost::new();
    r.set_scene(wheel_scene(true)).unwrap();
    assert!(
        !r.wheel(150.0, 120.0, 0.0, 16.0, false),
        "empty canvas leaves the wheel to the page"
    );
    assert!(r.take_scene_events().is_empty());
}

#[test]
fn control_a_canvas_without_wheel_event_sends_nothing_and_leaves_the_wheel_alone() {
    let mut r = SceneHost::new();
    r.set_scene(wheel_scene(false)).unwrap();
    assert!(
        !r.wheel(10.0, 10.0, 0.0, 40.0, false),
        "an undeclared wheel is not the canvas's"
    );
    assert!(events(&mut r).is_empty());
}

fn zoom_wheel_scene() -> serde_json::Value {
    let mut scene = wheel_scene(true);
    scene["drawables"][1]["zoomWheel"] = serde_json::json!(true);
    scene
}

#[test]
fn a_zoom_wheel_over_a_region_that_takes_the_zoom_wheel_is_the_canvass() {
    let mut r = SceneHost::new();
    r.set_scene(zoom_wheel_scene()).unwrap();
    assert!(
        r.wheel(10.0, 60.0, 0.0, -4.0, true),
        "a pinch or Ctrl-wheel over a zoomWheel region is kept from the page"
    );
    let sent = r.take_scene_events();
    assert_eq!(sent.len(), 1);
    assert_eq!(
        sent[0].payload,
        serde_json::json!({"target": "c", "x": 10.0, "y": 60.0, "dx": 0.0, "dy": -4.0, "zoom": true})
    );
}

#[test]
fn control_a_plain_wheel_over_a_zoom_wheel_region_is_the_pages() {
    let mut r = SceneHost::new();
    r.set_scene(zoom_wheel_scene()).unwrap();
    assert!(
        !r.wheel(10.0, 60.0, 0.0, 40.0, false),
        "without the zoom modifier the page scrolls"
    );
    assert!(r.take_scene_events().is_empty());
}

#[test]
fn a_zoom_wheel_over_a_region_that_takes_every_wheel_says_it_is_a_zoom() {
    let mut r = SceneHost::new();
    r.set_scene(zoom_wheel_scene()).unwrap();
    assert!(r.wheel(10.0, 10.0, 0.0, -4.0, true));
    assert_eq!(
        r.take_scene_events()[0].payload["zoom"],
        serde_json::json!(true)
    );
}

#[test]
fn control_a_zoom_wheel_over_a_plain_hit_region_is_the_pages() {
    let mut r = SceneHost::new();
    r.set_scene(wheel_scene(true)).unwrap();
    assert!(!r.wheel(10.0, 60.0, 0.0, -4.0, true));
    assert!(r.take_scene_events().is_empty());
}

fn scroll_scene(declared: bool) -> serde_json::Value {
    let mut scene = serde_json::json!({
        "type": "canvas", "mode": "2d", "projection": "free", "camera": {"zoom": 1}, "width": 200, "height": 100,
        "pointerDownEvent": "DOWN",
        "drawables": [
            {"type": "draw-shape", "id": "bar", "shape": "rect", "anchor": "top-left", "position": {"x": 0, "y": 0},
             "width": 200, "height": 20, "fill": "#000000", "hit": true, "fixed": true,
             "semantic": {"role": "banner", "name": "bar"}},
            {"type": "draw-shape", "id": "low", "shape": "rect", "anchor": "top-left", "position": {"x": 0, "y": 150},
             "width": 200, "height": 40, "fill": "#ff0000", "hit": true,
             "semantic": {"role": "button", "name": "low"}},
            {"type": "draw-shape", "id": "knob", "shape": "rect", "anchor": "top-left", "position": {"x": 150, "y": 40},
             "width": 40, "height": 40, "fill": "#00ff00", "hit": true, "drag": true}
        ]
    });
    if declared {
        scene["scroll"] = serde_json::json!({"height": 300, "event": "SCROLLED", "reportMs": 100});
    }
    scene
}

fn clocked_page(
    material: serde_json::Value,
    y: f64,
    extra: serde_json::Value,
    scroll: bool,
) -> SceneHost {
    let mut plate = serde_json::json!({"type": "draw-shape", "id": "art", "shape": "rect", "anchor": "top-left",
        "position": {"x": 0, "y": y}, "width": 200, "height": 40, "fill": "#000000", "material": material});
    for (key, value) in extra.as_object().cloned().unwrap_or_default() {
        plate[key] = value;
    }
    let mut scene = serde_json::json!({
        "type": "canvas", "mode": "2d", "projection": "free", "camera": {"zoom": 1}, "width": 200, "height": 100,
        "drawables": [plate]
    });
    if scroll {
        scene["scroll"] = serde_json::json!({"height": 600});
    }
    let mut host = SceneHost::new();
    host.set_epoch_clock(5000.0);
    host.set_scene(scene).unwrap();
    host
}

const SHADE: &str = "fn shade(px: Pixel) -> vec4<f32> { return px.color; }";

#[test]
fn a_live_material_scrolled_out_of_view_asks_for_no_frames_and_asks_again_in_view() {
    let _assets = hold_assets();
    let live = serde_json::json!({"wgsl": SHADE, "live": true});
    let mut below = clocked_page(live.clone(), 300.0, serde_json::json!({}), true);
    assert!(!below.wants_frames(), "the art is below the 100-high view");
    assert!(below.wheel(10.0, 50.0, 0.0, 220.0, false));
    assert!(
        below.wants_frames(),
        "scrolled to 220 the art at 300 to 340 is in view"
    );
    assert!(below.wheel(10.0, 50.0, 0.0, 200.0, false));
    assert!(
        !below.wants_frames(),
        "scrolled to 420 it has left through the top"
    );
    assert!(
        clocked_page(live, 20.0, serde_json::json!({}), true).wants_frames(),
        "control: in view at rest it keeps its frames"
    );
}

#[test]
fn edge_a_live_material_touching_the_view_edge_by_any_amount_is_in_view() {
    let _assets = hold_assets();
    let live = serde_json::json!({"wgsl": SHADE, "live": true});
    let mut host = clocked_page(live, 300.0, serde_json::json!({}), true);
    assert!(host.wheel(10.0, 50.0, 0.0, 201.0, false));
    assert!(
        host.wants_frames(),
        "one unit of it shows at the bottom edge"
    );
    assert!(host.wheel(10.0, 50.0, 0.0, 139.0, false));
    assert!(
        !host.wants_frames(),
        "at 340 its bottom edge sits on the view top: nothing shows"
    );
}

#[test]
fn an_anchored_material_out_of_view_asks_for_no_frames() {
    let _assets = hold_assets();
    let anchored = serde_json::json!({"wgsl": SHADE, "live": false, "anchor": 1000.0});
    assert!(!clocked_page(anchored.clone(), 300.0, serde_json::json!({}), true).wants_frames());
    assert!(
        clocked_page(anchored, 20.0, serde_json::json!({}), true).wants_frames(),
        "control: in view its clock runs"
    );
}

fn first_since(packet: &GameRenderPacket) -> f32 {
    packet
        .draw_commands
        .iter()
        .find_map(|command| match command {
            DrawCommand::Sdf {
                material: Some(material),
                ..
            } => Some(material.since),
            _ => None,
        })
        .expect("a material shape")
}

#[test]
fn an_anchored_material_reads_its_elapsed_time_at_every_frame() {
    let anchored = serde_json::json!({"wgsl": SHADE, "live": false, "anchor": 1000.0});
    let mut host = clocked_page(anchored, 20.0, serde_json::json!({}), true);
    assert_eq!(first_since(&host.frame_packet().unwrap()), 4.0);
    host.set_epoch_clock(6500.0);
    assert_eq!(
        first_since(&host.frame_packet().unwrap()),
        5.5,
        "the clock moved and the scene was not set again"
    );
    let plain = serde_json::json!({"wgsl": SHADE, "live": true});
    let mut still = clocked_page(plain, 20.0, serde_json::json!({}), true);
    still.set_epoch_clock(6500.0);
    assert_eq!(
        first_since(&still.frame_packet().unwrap()),
        0.0,
        "control: no anchor, no elapsed time"
    );
}

#[test]
fn a_fixed_live_material_keeps_its_frames_however_far_the_page_scrolls() {
    let _assets = hold_assets();
    let live = serde_json::json!({"wgsl": SHADE, "live": true});
    let mut host = clocked_page(live, 20.0, serde_json::json!({"fixed": true}), true);
    assert!(host.wheel(10.0, 50.0, 0.0, 400.0, false));
    assert!(host.wants_frames());
}

#[test]
fn control_without_page_scroll_a_live_material_keeps_its_frames_wherever_it_is() {
    let _assets = hold_assets();
    let live = serde_json::json!({"wgsl": SHADE, "live": true});
    assert!(clocked_page(live, 300.0, serde_json::json!({}), false).wants_frames());
}

#[test]
fn control_a_live_material_the_host_cannot_place_keeps_its_frames() {
    let _assets = hold_assets();
    let live = serde_json::json!({"wgsl": SHADE, "live": true});
    let frames = serde_json::json!([{"at": 0, "offsetY": -400}, {"at": 1, "offsetY": 0}]);
    assert!(
        clocked_page(
            live.clone(),
            300.0,
            serde_json::json!({"anchor": "center"}),
            true
        )
        .wants_frames(),
        "another anchor"
    );
    assert!(
        clocked_page(live.clone(), 300.0, serde_json::json!({"animation": {"clock": "scroll", "from": 0, "to": 100, "keyframes": frames}}), true).wants_frames(),
        "an animation may move it"
    );
    let mut nested = SceneHost::new();
    nested.set_epoch_clock(5000.0);
    nested
        .set_scene(serde_json::json!({
            "type": "canvas", "mode": "2d", "projection": "free", "camera": {"zoom": 1}, "width": 200, "height": 100,
            "scroll": {"height": 600},
            "drawables": [{"type": "draw-group", "id": "g", "position": {"x": 0, "y": 300}, "children": [
                {"type": "draw-shape", "id": "art", "shape": "rect", "anchor": "top-left", "position": {"x": 0, "y": 0},
                 "width": 200, "height": 40, "fill": "#000000", "material": live}]}]
        }))
        .unwrap();
    assert!(nested.wants_frames(), "inside a group");
}

fn command_text(p: &GameRenderPacket, i: usize) -> String {
    format!("{:?}", p.draw_commands[i])
}

#[test]
fn a_scrolling_canvas_takes_the_wheel_and_moves_all_but_its_fixed_drawables() {
    let mut r = SceneHost::new();
    r.set_scene(scroll_scene(true)).unwrap();
    let rest = r.frame_packet().unwrap();
    assert!(
        r.wheel(10.0, 50.0, 0.0, 120.0, false),
        "the page's wheel is the canvas's"
    );
    assert_eq!(r.page_scroll(), 120.0);
    let moved = r.frame_packet().unwrap();
    assert_eq!(moved.scroll, 120.0, "materials read it");
    assert_eq!(
        command_text(&moved, 0),
        command_text(&rest, 0),
        "the background stays"
    );
    assert_eq!(
        command_text(&moved, 1),
        command_text(&rest, 1),
        "the fixed bar stays"
    );
    assert_ne!(
        command_text(&moved, 2),
        command_text(&rest, 2),
        "the content moves"
    );
}

#[test]
fn control_a_canvas_without_scroll_leaves_the_wheel_to_the_page() {
    let mut r = SceneHost::new();
    r.set_scene(scroll_scene(false)).unwrap();
    let rest = r.frame_packet().unwrap();
    assert!(!r.wheel(10.0, 50.0, 0.0, 120.0, false));
    assert_eq!(r.page_scroll(), 0.0);
    assert_eq!(
        command_text(&r.frame_packet().unwrap(), 2),
        command_text(&rest, 2)
    );
    assert!(r.take_scene_events().is_empty());
}

#[test]
fn the_page_scroll_holds_inside_its_content() {
    let mut r = SceneHost::new();
    r.set_scene(scroll_scene(true)).unwrap();
    r.wheel(10.0, 50.0, 0.0, 5000.0, false);
    assert_eq!(r.page_scroll(), 200.0, "300 tall in a 100 tall canvas");
    r.wheel(10.0, 50.0, 0.0, -9000.0, false);
    assert_eq!(r.page_scroll(), 0.0);
}

fn host_of(scene: serde_json::Value) -> SceneHost {
    let mut r = SceneHost::new();
    r.set_scene(scene).unwrap();
    r
}

fn rows_scene(rows: usize, scroll: bool) -> serde_json::Value {
    let mut drawables = vec![
        serde_json::json!({"type": "draw-shape", "id": "bar", "shape": "rect", "anchor": "top-left",
        "position": {"x": 0, "y": 0}, "width": 200, "height": 10, "fill": "#000000", "fixed": true}),
    ];
    for i in 0..rows {
        drawables.push(serde_json::json!({"type": "draw-shape", "id": format!("row{i}"), "shape": "rect",
            "anchor": "top-left", "position": {"x": 0, "y": i * 100}, "width": 200, "height": 40, "fill": "#ff0000"}));
    }
    let mut scene = serde_json::json!({
        "type": "canvas", "mode": "2d", "projection": "free", "camera": {"zoom": 1}, "width": 200, "height": 100,
        "drawables": drawables
    });
    if scroll {
        scene["scroll"] = serde_json::json!({"height": rows * 100});
    }
    scene
}

#[test]
fn a_long_page_scrolled_far_draws_only_what_is_near_the_view() {
    let mut r = SceneHost::new();
    r.set_scene(rows_scene(100, true)).unwrap();
    let all = host_of(rows_scene(100, false))
        .frame_packet()
        .unwrap()
        .draw_commands
        .len();
    r.wheel(10.0, 50.0, 0.0, 5000.0, false);
    let drawn = r.frame_packet().unwrap().draw_commands.len();
    assert!(all >= 101, "every row maps: {all}");
    assert!(
        drawn <= 8,
        "the rows a view above, in and below the view, the bar and the ground: {drawn} of {all}"
    );
}

#[test]
fn a_row_near_the_view_is_drawn_where_the_scroll_puts_it() {
    let mut r = SceneHost::new();
    r.set_scene(rows_scene(100, true)).unwrap();
    r.wheel(10.0, 50.0, 0.0, 5000.0, false);
    let moved = r.frame_packet().unwrap();
    let mut at_top = rows_scene(1, false);
    at_top["drawables"][1]["id"] = serde_json::json!("row50");
    let reference = host_of(at_top).frame_packet().unwrap();
    let row = format!("{:?}", reference.draw_commands.last().unwrap());
    assert!(
        moved.draw_commands.iter().any(|c| format!("{c:?}") == row),
        "row 50 (y 5000) is drawn at the top of the view"
    );
}

#[test]
fn control_a_fixed_drawable_is_drawn_however_far_the_page_scrolls() {
    let mut r = SceneHost::new();
    r.set_scene(rows_scene(100, true)).unwrap();
    let rest = r.frame_packet().unwrap();
    r.wheel(10.0, 50.0, 0.0, 9000.0, false);
    let moved = r.frame_packet().unwrap();
    let bar = rest
        .draw_commands
        .iter()
        .map(|c| format!("{c:?}"))
        .find(|c| c.contains("w: 200.0, h: 10.0"))
        .expect("the bar is drawn at rest");
    assert!(
        moved.draw_commands.iter().any(|c| format!("{c:?}") == bar),
        "the fixed bar stays where it is drawn"
    );
}

#[test]
fn control_a_page_without_scroll_draws_every_row() {
    let r = host_of(rows_scene(100, false));
    assert!(r.frame_packet().unwrap().draw_commands.len() >= 101);
}

#[test]
fn control_the_contrast_probe_keeps_every_text_however_far_the_page_scrolls() {
    let mut scene = rows_scene(100, true);
    for (i, y) in [10, 5000, 9000].into_iter().enumerate() {
        scene["drawables"].as_array_mut().unwrap().push(serde_json::json!({"type": "draw-text", "id": format!("t{i}"),
            "text": "hello", "color": "#000000", "position": {"x": 0, "y": y}, "anchor": "top-left"}));
    }
    let mut r = SceneHost::new();
    r.set_scene(scene).unwrap();
    r.wheel(10.0, 50.0, 0.0, 5000.0, false);
    let probe = r.contrast_probe().unwrap();
    assert_eq!(
        probe.measure(&[], 1, 1).len(),
        3,
        "the audit reads the whole page, not the drawn band"
    );
}

fn flung(moves: &[(f64, f32)], up_ms: f64) -> SceneHost {
    let mut r = SceneHost::new();
    r.set_scene(rows_scene(100, true)).unwrap();
    r.set_clock(1000.0);
    r.input("touch-down", 10.0, 90.0, 0, None);
    for &(ms, y) in moves {
        r.set_clock(ms);
        r.input("touch-move", 10.0, y, 0, None);
    }
    r.set_clock(up_ms);
    let last = moves.last().map_or(90.0, |m| m.1);
    r.input("touch-up", 10.0, last, 0, None);
    r
}

#[test]
fn a_fling_carries_the_fingers_speed_over_its_last_moments_not_one_jittery_sample() {
    let r = flung(
        &[
            (1016.0, 70.0),
            (1032.0, 50.0),
            (1048.0, 30.0),
            (1049.0, 20.0),
        ],
        1050.0,
    );
    let v = r.page_scroll.velocity;
    assert!(
        (1000.0..2000.0).contains(&v),
        "70 units in 49 ms is about 1430 a second; one 10-unit sample in 1 ms is 10000: {v}"
    );
}

#[test]
fn a_finger_that_stops_before_it_lifts_does_not_fling() {
    let mut r = flung(&[(1016.0, 70.0), (1032.0, 50.0), (1048.0, 30.0)], 1200.0);
    assert_eq!(r.page_scroll.velocity, 0.0);
    let held = r.page_scroll();
    r.set_clock(1216.0);
    assert_eq!(
        r.page_scroll(),
        held,
        "the page stays where the finger left it"
    );
}

#[test]
fn control_a_steady_fling_glides_at_the_fingers_speed() {
    let r = flung(
        &[
            (1016.0, 74.0),
            (1032.0, 58.0),
            (1048.0, 42.0),
            (1064.0, 26.0),
        ],
        1064.0,
    );
    let v = r.page_scroll.velocity;
    assert!(
        (900.0..1100.0).contains(&v),
        "16 units every 16 ms is 1000 a second: {v}"
    );
}

#[test]
fn a_glide_slows_like_a_phone_page_keeping_about_a_seventh_of_its_speed_after_a_second() {
    let mut r = flung(
        &[
            (1016.0, 74.0),
            (1032.0, 58.0),
            (1048.0, 42.0),
            (1064.0, 26.0),
        ],
        1064.0,
    );
    let start = r.page_scroll.velocity;
    let mut t = 1064.0;
    while t < 2064.0 {
        t += 16.0;
        r.set_clock(t);
    }
    let ratio = r.page_scroll.velocity / start;
    assert!(
        (0.10..0.18).contains(&ratio),
        "0.998 per ms keeps 0.135 after a second: {ratio}"
    );
}

#[test]
fn a_press_after_scrolling_hits_what_is_drawn_there_in_scene_coordinates() {
    let mut r = SceneHost::new();
    r.set_scene(scroll_scene(true)).unwrap();
    r.wheel(10.0, 50.0, 0.0, 120.0, false);
    r.take_scene_events();
    r.input("touch-down", 10.0, 40.0, 0, None);
    let sent = r.take_scene_events();
    assert_eq!(sent[0].payload["target"], "low");
    assert_eq!(
        sent[0].payload["y"], 160.0,
        "the scene's own height for the program"
    );
    r.input("touch-up", 10.0, 40.0, 0, None);
    r.take_scene_events();
    r.input("touch-down", 10.0, 10.0, 0, None);
    let sent = r.take_scene_events();
    assert_eq!(
        sent[0].payload["target"], "bar",
        "control: the fixed bar is where it is drawn"
    );
    assert_eq!(sent[0].payload["y"], 10.0);
}

#[test]
fn the_semantic_tree_follows_the_scroll_except_fixed_nodes() {
    let mut r = SceneHost::new();
    r.set_scene(scroll_scene(true)).unwrap();
    r.wheel(10.0, 50.0, 0.0, 120.0, false);
    let tree = r.semantic_tree();
    let rect = |id: &str| tree.iter().find(|n| n.id == id).unwrap().rect;
    assert_eq!(rect("low").y, 30.0);
    assert_eq!(rect("bar").y, 0.0, "control");
}

#[test]
fn the_offset_reaches_the_program_at_most_once_per_report_interval_and_trails_the_last_move() {
    let _assets = hold_assets();
    let mut r = SceneHost::new();
    r.set_scene(scroll_scene(true)).unwrap();
    r.set_clock(1000.0);
    r.wheel(10.0, 50.0, 0.0, 10.0, false);
    let sent = r.take_scene_events();
    assert_eq!(sent.len(), 1);
    assert_eq!(sent[0].event, "SCROLLED");
    assert_eq!(
        sent[0].payload,
        serde_json::json!({"offset": 10.0, "max": 200.0})
    );
    r.wheel(10.0, 50.0, 0.0, 10.0, false);
    assert!(r.take_scene_events().is_empty(), "inside the interval");
    assert!(r.wants_frames(), "a pending report keeps the clock running");
    r.set_clock(1050.0);
    assert!(r.take_scene_events().is_empty());
    r.set_clock(1100.0);
    let sent = r.take_scene_events();
    assert_eq!(sent.len(), 1, "the trailing report");
    assert_eq!(sent[0].payload["offset"], 20.0);
    r.set_clock(1200.0);
    assert!(r.take_scene_events().is_empty(), "control: nothing moved");
    assert!(!r.wants_frames());
}

#[test]
fn a_touch_that_travels_scrolls_the_page_glides_on_and_rests() {
    let _assets = hold_assets();
    let mut r = SceneHost::new();
    r.set_scene(scroll_scene(true)).unwrap();
    r.set_clock(1000.0);
    r.input("touch-down", 10.0, 90.0, 0, None);
    r.set_clock(1016.0);
    r.input("touch-move", 10.0, 70.0, 0, None);
    assert_eq!(
        r.page_scroll(),
        20.0,
        "past the slop the page follows the finger"
    );
    r.set_clock(1032.0);
    r.input("touch-move", 10.0, 60.0, 0, None);
    assert_eq!(r.page_scroll(), 30.0);
    r.input("touch-up", 10.0, 60.0, 0, None);
    r.take_scene_events();
    r.set_clock(1048.0);
    let gliding = r.page_scroll();
    assert!(
        gliding > 30.0,
        "it carries on after the finger lifts: {gliding}"
    );
    assert!(r.wants_frames());
    let mut t = 1048.0;
    while r.wants_frames() && t < 5000.0 {
        t += 16.0;
        r.set_clock(t);
    }
    assert!(!r.wants_frames(), "it comes to rest");
    let rested = r.page_scroll();
    let sent = r.take_scene_events();
    assert_eq!(
        sent.last().unwrap().payload["offset"],
        rested,
        "the resting offset reaches the program"
    );
}

#[test]
fn control_a_touch_on_a_drag_region_keeps_its_travel() {
    let mut r = SceneHost::new();
    r.set_scene(scroll_scene(true)).unwrap();
    r.set_clock(1000.0);
    r.input("touch-down", 160.0, 50.0, 0, None);
    r.set_clock(1016.0);
    r.input("touch-move", 160.0, 20.0, 0, None);
    assert_eq!(r.page_scroll(), 0.0, "drag: true keeps the gesture");
}

#[test]
fn control_a_touch_within_the_slop_is_a_tap() {
    let mut r = SceneHost::new();
    r.set_scene(scroll_scene(true)).unwrap();
    r.input("touch-down", 10.0, 90.0, 0, None);
    r.input("touch-move", 10.0, 85.0, 0, None);
    assert_eq!(r.page_scroll(), 0.0);
}

#[test]
fn a_scroll_clocked_drawable_plays_at_the_page_scroll_without_a_clock() {
    let _assets = hold_assets();
    let mut scene = scroll_scene(true);
    scene["drawables"][1]["animation"] = serde_json::json!({
        "clock": "scroll", "from": 0, "to": 100,
        "keyframes": [{"at": 0, "opacity": 0}, {"at": 1, "opacity": 1}]
    });
    let mut r = SceneHost::new();
    r.set_scene(scene).unwrap();
    let top = r.frame_packet().unwrap();
    assert!(!r.wants_frames(), "a still page needs no frames");
    r.wheel(10.0, 50.0, 0.0, 50.0, false);
    let half = r.frame_packet().unwrap();
    assert_ne!(command_text(&top, 2), command_text(&half, 2));
    assert_eq!(top.animations.len(), 1);
    assert!(
        matches!(top.animations[0].clock, packet::AnimationClock::Scroll { from, to } if from == 0.0 && to == 100.0)
    );
}

fn morph_scene(animation: serde_json::Value) -> serde_json::Value {
    let mut scene = scroll_scene(true);
    scene["drawables"].as_array_mut().unwrap().push(serde_json::json!({
        "type": "draw-shape", "id": "hero", "shape": "path", "position": {"x": 0, "y": 30},
        "d": "M0 0 L10 0 L10 10 L0 10 Z", "fill": "#0000ff", "fixed": true, "animation": animation
    }));
    scene
}

fn first_point(p: &GameRenderPacket) -> (f32, f32) {
    match p.draw_commands.last() {
        Some(DrawCommand::Path { segments, .. }) => match segments[0] {
            packet::PathSegment::MoveTo { x, y } => (x, y),
            other => panic!("{other:?}"),
        },
        other => panic!("{other:?}"),
    }
}

#[test]
fn a_path_morphs_between_outlines_as_the_page_scrolls() {
    let _assets = hold_assets();
    let mut r = SceneHost::new();
    r.set_scene(morph_scene(serde_json::json!({
        "clock": "scroll", "from": 0, "to": 100,
        "keyframes": [{"at": 0, "d": "M0 0 L10 0 L10 10 L0 10 Z"}, {"at": 1, "d": "M40 0 L50 0 L50 10 L40 10 Z"}]
    })))
    .unwrap();
    let (x0, y0) = first_point(&r.frame_packet().unwrap());
    r.wheel(10.0, 50.0, 0.0, 50.0, false);
    let (xh, yh) = first_point(&r.frame_packet().unwrap());
    assert!(
        (xh - x0 - 20.0).abs() < 0.01,
        "halfway between the outlines: {x0} -> {xh}"
    );
    assert_eq!(yh, y0, "fixed: the hero does not scroll away");
    r.wheel(10.0, 50.0, 0.0, -50.0, false);
    assert_eq!(
        first_point(&r.frame_packet().unwrap()).0,
        x0,
        "scrolling back undoes it"
    );
    r.set_clock(1000.0);
    r.set_clock(1200.0);
    assert!(!r.wants_frames());
}

#[test]
fn a_morph_on_the_paint_clock_needs_frames_and_a_duration() {
    let _assets = hold_assets();
    let mut r = SceneHost::new();
    r.set_scene(morph_scene(serde_json::json!({
        "durationMs": 1000,
        "keyframes": [{"at": 0, "d": "M0 0 L10 0 L10 10 L0 10 Z"}, {"at": 1, "d": "M40 0 L50 0 L50 10 L40 10 Z"}]
    })))
    .unwrap();
    assert!(r.wants_frames());
    r.set_clock(0.0);
    let start = first_point(&r.frame_packet().unwrap()).0;
    r.set_clock(500.0);
    assert!((first_point(&r.frame_packet().unwrap()).0 - start - 20.0).abs() < 0.01);
    assert!(
        SceneHost::new()
            .set_scene(morph_scene(
                serde_json::json!({"keyframes": [{"at": 0, "d": "M0 0 L1 1"}]})
            ))
            .is_err(),
        "control: no duration"
    );
    assert!(SceneHost::new()
        .set_scene(morph_scene(serde_json::json!({"durationMs": 10, "startMs": 5, "keyframes": [{"at": 0, "d": "M0 0 L1 1"}]})))
        .is_ok(), "a morph may start at an event instant (startMs), playing on the epoch clock");
    assert!(SceneHost::new()
        .set_scene(morph_scene(serde_json::json!({"durationMs": 10, "startMs": -5, "keyframes": [{"at": 0, "d": "M0 0 L1 1"}]})))
        .is_err(), "control: a negative startMs is refused");
}

#[test]
fn a_morph_refuses_outlines_with_different_subpath_counts_and_non_path_shapes() {
    let mismatched = morph_scene(serde_json::json!({
        "clock": "scroll", "from": 0, "to": 100,
        "keyframes": [{"at": 0, "d": "M0 0 L10 0 L10 10 Z"}, {"at": 1, "d": "M0 0 L10 0 L10 10 Z M20 0 L30 0 L30 10 Z"}]
    }));
    assert!(SceneHost::new().set_scene(mismatched).is_err());
    let mut rect = morph_scene(serde_json::json!({
        "clock": "scroll", "from": 0, "to": 100, "keyframes": [{"at": 0, "d": "M0 0 L1 1"}]
    }));
    rect["drawables"][3]["shape"] = serde_json::json!("rect");
    assert!(SceneHost::new().set_scene(rect).is_err());
}

fn touch(r: &mut SceneHost, kind: &str, x: f32, y: f32, id: i64) -> Vec<mappers::scene::Emit> {
    r.input_pointer(kind, x, y, 0, None, id);
    r.take_scene_events()
}

fn pairs(touches: &[(i64, f32, f32)]) -> serde_json::Value {
    serde_json::Value::Array(
        touches
            .iter()
            .map(|(id, x, y)| serde_json::json!({"pointerId": id, "x": x, "y": y}))
            .collect(),
    )
}

#[test]
fn a_touch_reports_pointer_kind_touch_and_a_mouse_reports_mouse() {
    let mut r = pointer_host(vec![region("a", 0.0, 0.0, 100.0, 100.0, 0.0)]);
    let finger_pointer = PointerSource {
        id: 1,
        kind: PointerKind::Touch,
    };
    r.input_pointer_of("touch-down", 10.0, 10.0, 0, None, finger_pointer);
    let finger = r.take_scene_events();
    assert!(!finger.is_empty());
    assert!(finger.iter().all(|e| e.payload["pointerKind"] == "touch"));
    r.input_pointer_of("touch-up", 10.0, 10.0, 0, None, finger_pointer);
    r.take_scene_events();
    let mouse = touch(&mut r, "touch-down", 20.0, 20.0, 1);
    assert!(mouse.iter().all(|e| e.payload["pointerKind"] == "mouse"));
}

#[test]
fn a_second_finger_reaches_the_capturing_region_with_every_touch() {
    let mut r = pointer_host(vec![region("a", 0.0, 0.0, 100.0, 100.0, 0.0)]);
    let first = touch(&mut r, "touch-down", 10.0, 10.0, 1);
    assert_eq!(
        first.iter().map(|e| e.event.as_str()).collect::<Vec<_>>(),
        vec!["ENTER_a", "DOWN_a"]
    );
    assert!(
        first[1].payload.get("touches").is_none(),
        "a single pointer carries no touches"
    );
    let second = touch(&mut r, "touch-down", 60.0, 50.0, 2);
    assert_eq!(second.len(), 1);
    assert_eq!(second[0].event, "DOWN_a");
    assert_eq!(second[0].payload["target"], "a");
    assert_eq!(
        (
            second[0].payload["x"].clone(),
            second[0].payload["y"].clone()
        ),
        (serde_json::json!(60.0), serde_json::json!(50.0))
    );
    assert_eq!(
        second[0].payload["touches"],
        pairs(&[(1, 10.0, 10.0), (2, 60.0, 50.0)])
    );
    let moved = touch(&mut r, "touch-move", 70.0, 50.0, 2);
    assert_eq!(moved[0].event, "MOVE_a");
    assert_eq!(
        moved[0].payload["touches"],
        pairs(&[(1, 10.0, 10.0), (2, 70.0, 50.0)])
    );
    let primary = touch(&mut r, "touch-move", 5.0, 10.0, 1);
    assert_eq!(
        primary[0].payload["touches"],
        pairs(&[(1, 5.0, 10.0), (2, 70.0, 50.0)])
    );
    let lifted = touch(&mut r, "touch-up", 70.0, 50.0, 2);
    assert_eq!(lifted.len(), 1);
    assert_eq!(
        lifted[0].event, "MOVE_a",
        "a further release is a move that shows the remaining touches"
    );
    assert_eq!(lifted[0].payload["touches"], pairs(&[(1, 5.0, 10.0)]));
    let alone = touch(&mut r, "touch-move", 6.0, 10.0, 1);
    assert!(
        alone[0].payload.get("touches").is_none(),
        "control: one pointer again, no touches: {:?}",
        alone[0].payload
    );
    let up = touch(&mut r, "touch-up", 6.0, 10.0, 1);
    assert_eq!(up[0].event, "UP_a");
    assert!(up[0].payload.get("touches").is_none());
}

#[test]
fn the_primary_lifting_first_reports_the_pointer_still_down_and_then_goes_quiet() {
    let mut r = pointer_host(vec![region("a", 0.0, 0.0, 100.0, 100.0, 0.0)]);
    touch(&mut r, "touch-down", 10.0, 10.0, 1);
    touch(&mut r, "touch-down", 60.0, 50.0, 2);
    let up = touch(&mut r, "touch-up", 10.0, 10.0, 1);
    assert_eq!(up[0].event, "UP_a");
    assert_eq!(up[0].payload["touches"], pairs(&[(2, 60.0, 50.0)]));
    assert!(
        touch(&mut r, "touch-move", 65.0, 50.0, 2).is_empty(),
        "a leftover pointer sends nothing"
    );
    assert!(touch(&mut r, "touch-up", 65.0, 50.0, 2).is_empty());
    let fresh = touch(&mut r, "touch-down", 20.0, 20.0, 3);
    assert!(
        fresh.iter().any(|e| e.event == "DOWN_a"),
        "a new press is primary again"
    );
    assert!(
        fresh[fresh.len() - 1].payload.get("touches").is_none(),
        "{:?}",
        fresh
    );
}

fn two_controls(fingers: Option<&str>) -> SceneHost {
    let control = |id: &str, x: i32| {
        serde_json::json!({"type": "draw-shape", "id": id, "shape": "rect", "anchor": "top-left",
            "position": {"x": x, "y": 0}, "width": 100, "height": 100, "fill": "#000000", "hit": true})
    };
    let mut scene = serde_json::json!({
        "type": "canvas", "mode": "2d", "projection": "free", "camera": {"zoom": 1}, "pointerMoves": "captured",
        "pointerMoveEvent": "MOVE", "pointerLeaveEvent": "LEAVE", "pointerDownEvent": "DOWN", "pointerUpEvent": "UP",
        "drawables": [control("walk", 0), control("strike", 200)]
    });
    if let Some(fingers) = fingers {
        scene["fingers"] = serde_json::json!(fingers);
    }
    let mut r = SceneHost::new();
    r.set_scene(scene).unwrap();
    r
}

fn told(emits: &[mappers::scene::Emit]) -> Vec<String> {
    emits
        .iter()
        .map(|e| {
            format!(
                "{} {}",
                e.event,
                e.payload["target"].as_str().unwrap_or("?")
            )
        })
        .collect()
}

#[test]
fn with_fingers_each_a_second_finger_presses_the_region_under_it() {
    let mut r = two_controls(Some("each"));
    assert_eq!(
        told(&touch(&mut r, "touch-down", 50.0, 50.0, 1)),
        ["DOWN walk"]
    );
    let second = touch(&mut r, "touch-down", 250.0, 50.0, 2);
    assert_eq!(told(&second), ["DOWN strike"]);
    assert!(
        second[0].payload.get("touches").is_none(),
        "each finger is a gesture of its own"
    );
    assert_eq!(
        told(&touch(&mut r, "touch-move", 270.0, 50.0, 2)),
        ["MOVE strike"]
    );
    let first = touch(&mut r, "touch-move", 60.0, 50.0, 1);
    assert_eq!(told(&first), ["MOVE walk"]);
    assert!(first[0].payload.get("touches").is_none());
    assert_eq!(
        told(&touch(&mut r, "touch-move", 350.0, 50.0, 2)),
        ["LEAVE strike", "MOVE strike"]
    );
    assert_eq!(
        told(&touch(&mut r, "touch-up", 60.0, 50.0, 1)),
        ["UP walk"],
        "the first may lift first"
    );
    assert_eq!(
        told(&touch(&mut r, "touch-move", 250.0, 50.0, 2)),
        ["MOVE strike"]
    );
    assert_eq!(
        told(&touch(&mut r, "touch-up", 250.0, 50.0, 2)),
        ["UP strike"]
    );
    assert_eq!(
        told(&touch(&mut r, "touch-down", 250.0, 50.0, 3)),
        ["LEAVE walk", "DOWN strike"],
        "an ordinary first press again"
    );
}

#[test]
fn with_fingers_each_two_fingers_on_one_region_are_still_one_gesture() {
    let mut r = two_controls(Some("each"));
    touch(&mut r, "touch-down", 20.0, 50.0, 1);
    let second = touch(&mut r, "touch-down", 80.0, 50.0, 2);
    assert_eq!(told(&second), ["DOWN walk"]);
    assert_eq!(
        second[0].payload["touches"],
        pairs(&[(1, 20.0, 50.0), (2, 80.0, 50.0)])
    );
}

#[test]
fn control_without_fingers_a_second_finger_belongs_to_the_first_ones_region() {
    let mut r = two_controls(None);
    touch(&mut r, "touch-down", 50.0, 50.0, 1);
    assert_eq!(
        told(&touch(&mut r, "touch-down", 250.0, 50.0, 2)),
        ["DOWN walk"]
    );
}

#[test]
fn a_second_finger_with_no_capture_sends_nothing_and_starts_no_tap() {
    let mut r = pointer_host(vec![region("a", 0.0, 0.0, 100.0, 100.0, 0.0)]);
    assert!(
        touch(&mut r, "touch-down", 300.0, 300.0, 1).is_empty(),
        "the first press hit no region"
    );
    assert!(
        touch(&mut r, "touch-down", 10.0, 10.0, 2).is_empty(),
        "a further finger starts no press"
    );
    assert!(touch(&mut r, "touch-up", 10.0, 10.0, 2).is_empty());
    assert!(
        r.touch_down == Some((300.0, 300.0)),
        "the primary's tap anchor is unchanged"
    );
}

#[test]
fn a_finished_timed_scene_is_mapped_once_and_a_live_one_every_frame() {
    let done = started_host(7000.0, true, false);
    for _ in 0..3 {
        assert!((text_alpha(&done) - 0.25).abs() < 1e-3, "the end state");
    }
    assert_eq!(
        done.timed_maps(),
        0,
        "a fade the packet plays is never re-mapped"
    );
    let mid = started_host(5500.0, true, false);
    assert!(
        (text_alpha(&mid) - 0.625).abs() < 1e-3,
        "the packet plays it at the epoch clock"
    );
    let _ = text_alpha(&mid);
    assert_eq!(mid.timed_maps(), 0, "even while it plays");
    let mut typing = Canvas::new_headless().unwrap();
    typing
        .set_scene(serde_json::json!({
            "type": "canvas", "mode": "2d", "projection": "free", "scale": 1,
            "drawables": [{"type": "draw-text", "text": "hello", "color": "#000000",
                "font": "12px sans-serif", "position": {"x": 5, "y": 5},
                "reveal": {"startMs": 5000, "perGlyphMs": 100, "durationMs": 100}}]
        }))
        .unwrap();
    typing.set_epoch_clock(5200.0);
    let _ = typing.frame_packet();
    let _ = typing.frame_packet();
    assert_eq!(
        typing.timed_maps(),
        2,
        "control: a live typed reveal maps every frame"
    );
    typing.set_epoch_clock(60_000.0);
    let _ = typing.frame_packet();
    let _ = typing.frame_packet();
    assert_eq!(typing.timed_maps(), 3, "and once more when it has settled");
}

#[test]
fn a_timed_frame_maps_the_props_the_scene_mapping_prepared_without_preparing_again() {
    let scene = serde_json::json!({
        "type": "canvas", "mode": "2d", "projection": "free", "scale": 1,
        "drawables": [{"type": "draw-text", "text": "hello", "color": "#000000",
            "font": "12px sans-serif", "position": {"x": 5, "y": 5},
            "reveal": {"startMs": 5000, "perGlyphMs": 100, "durationMs": 100}}]
    });
    let mut typing = Canvas::new_headless().unwrap();
    typing.set_scene(scene.clone()).unwrap();
    let handed = typing.prepared.lock().unwrap().clone();
    assert_eq!(
        handed,
        mappers::game_canvas_2d::prepare_doc(
            &orbital_canvas_base::scene_doc::SceneDoc::split(scene.clone()),
            &mut Default::default()
        )
        .ok(),
        "the mapping hands over exactly what a frame would prepare"
    );
    typing.set_epoch_clock(5200.0);
    let _ = typing.frame_packet();
    let _ = typing.frame_packet();
    assert_eq!(
        typing.timed_maps(),
        2,
        "control: the live reveal still maps every frame"
    );
    assert_eq!(
        typing
            .timed_prepares
            .load(std::sync::atomic::Ordering::Relaxed),
        0,
        "no frame prepares the scene again"
    );
}

#[test]
fn a_settled_timed_frame_follows_a_new_scene() {
    let _assets = hold_assets();
    let mut host = started_host(7000.0, true, false);
    assert!((text_alpha(&host) - 0.25).abs() < 1e-3);
    host.set_scene(serde_json::json!({
        "type": "canvas", "mode": "2d", "projection": "free", "scale": 1,
        "drawables": [{"type": "draw-text", "text": "hi", "color": "#000000",
            "font": "12px sans-serif", "position": {"x": 5, "y": 5},
            "animation": {"startMs": 5000, "durationMs": 1000, "loop": false,
                "keyframes": [{"at": 0, "opacity": 1}, {"at": 1, "opacity": 0.5}]}}]
    }))
    .unwrap();
    assert!(
        (text_alpha(&host) - 0.5).abs() < 1e-3,
        "the settled frame of the new scene, not the old one"
    );
}

mod contrast_audit {
    use super::*;
    use crate::packet::{DrawCommand, Gradient, GradientStop, Halo, PathSegment, Rect, Vec2};

    const WHITE: [f32; 4] = [1.0, 1.0, 1.0, 1.0];
    const BLACK: [f32; 4] = [0.0, 0.0, 0.0, 1.0];
    const GREY_999: [f32; 4] = [0.6, 0.6, 0.6, 1.0];
    const GREY_767676: [f32; 4] = [118.0 / 255.0, 118.0 / 255.0, 118.0 / 255.0, 1.0];

    fn ground(color: [f32; 4]) -> DrawCommand {
        DrawCommand::Quad {
            rect: Rect {
                x: 0.0,
                y: 0.0,
                w: 240.0,
                h: 100.0,
            },
            color,
        }
    }

    fn text(color: [f32; 4], size: f32, weight: u16, halo: Option<Halo>) -> DrawCommand {
        DrawCommand::Text {
            text: "Hello".into(),
            pos: Vec2 { x: 10.0, y: 50.0 },
            size,
            color,
            align: Default::default(),
            weight,
            halo,
            family: Default::default(),
            runs: Vec::new(),
            rotation: 0.0,
        }
    }

    fn host(commands: Vec<DrawCommand>) -> SceneHost {
        let mut host = SceneHost::new();
        host.submit(GameRenderPacket {
            pattern: "canvas-2d".into(),
            width: 240.0,
            height: 100.0,
            draw_commands: commands.into(),
            ..Default::default()
        });
        host
    }

    fn all(commands: Vec<DrawCommand>) -> Option<Vec<ContrastFinding>> {
        match host(commands).contrast_audit_all() {
            Ok(found) => Some(found),
            Err(e) => {
                eprintln!("no GPU adapter on this host: {e}");
                None
            }
        }
    }

    #[test]
    fn a_text_that_paints_nothing_is_not_audited_and_a_faint_one_is() {
        let Some(found) = all(vec![
            ground(WHITE),
            text([0.0, 0.0, 0.0, 0.0], 16.0, 400, None),
            text([0.0, 0.0, 0.0, 0.3], 16.0, 400, None),
        ]) else {
            return;
        };
        assert_eq!(
            found.len(),
            1,
            "only the visible text is a reader's text: {found:?}"
        );
        assert!(
            found[0].ratio.unwrap() < 4.5,
            "control: a faint text is measured and fails"
        );
    }

    #[test]
    fn contrast_audit_skips_text_covered_by_an_opaque_fixed_paint() {
        let strip = DrawCommand::Quad {
            rect: Rect {
                x: 0.0,
                y: 0.0,
                w: 240.0,
                h: 100.0,
            },
            color: WHITE,
        };
        let Some(covered) = all(vec![
            ground(WHITE),
            text(GREY_999, 16.0, 400, None),
            strip.clone(),
        ]) else {
            return;
        };
        assert_eq!(covered.len(), 1);
        assert_eq!(covered[0].ratio, None, "{covered:?}");
        let uncovered = all(vec![ground(WHITE), strip, text(GREY_999, 16.0, 400, None)]).unwrap();
        assert!(
            uncovered[0].ratio.unwrap() < 4.5,
            "control: a text above the paint is measured"
        );
        let failing = host(vec![
            ground(WHITE),
            text(GREY_999, 16.0, 400, None),
            ground(WHITE),
        ])
        .contrast_audit()
        .unwrap();
        assert!(failing.is_empty(), "{failing:?}");
    }

    #[test]
    fn dark_text_on_a_light_ground_measures_21_and_passes() {
        let Some(found) = all(vec![ground(WHITE), text(BLACK, 16.0, 400, None)]) else {
            return;
        };
        assert_eq!(found.len(), 1);
        assert_eq!(found[0].text, "Hello");
        assert!((found[0].ratio.unwrap() - 21.0).abs() < 0.01, "{found:?}");
        assert_eq!(found[0].required, 4.5);
        let failing = host(vec![ground(WHITE), text(BLACK, 16.0, 400, None)])
            .contrast_audit()
            .unwrap();
        assert!(failing.is_empty(), "{failing:?}");
    }

    #[test]
    fn grey_999_on_white_fails_4_5_with_ratio_2_85() {
        let Some(found) = all(vec![ground(WHITE), text(GREY_999, 16.0, 400, None)]) else {
            return;
        };
        let ratio = found[0].ratio.unwrap();
        assert!((ratio - 2.848).abs() < 0.01, "{ratio}");
        let failing = host(vec![ground(WHITE), text(GREY_999, 16.0, 400, None)])
            .contrast_audit()
            .unwrap();
        assert_eq!(failing.len(), 1);
        assert_eq!(failing[0].size, 16.0);
    }

    #[test]
    fn large_text_needs_3_and_grey_999_still_fails_while_767676_passes() {
        let Some(found) = all(vec![ground(WHITE), text(GREY_999, 32.0, 400, None)]) else {
            return;
        };
        assert_eq!(found[0].required, 3.0);
        assert!(found[0].ratio.unwrap() < 3.0);
        let passing = host(vec![ground(WHITE), text(GREY_767676, 32.0, 400, None)]);
        let mut passing = passing;
        assert!(passing.contrast_audit().unwrap().is_empty());
        let small = host(vec![ground(WHITE), text(GREY_767676, 16.0, 400, None)])
            .contrast_audit_all()
            .unwrap();
        assert_eq!(small[0].required, 4.5, "control: 16px keeps 4.5");
        assert!(small[0].ratio.unwrap() >= 4.5, "#767676 is 4.54");
    }

    #[test]
    fn bold_text_from_18_66px_needs_3_and_regular_weight_keeps_4_5() {
        let Some(bold) = all(vec![ground(WHITE), text(GREY_999, 19.0, 700, None)]) else {
            return;
        };
        assert_eq!(bold[0].required, 3.0);
        let regular = all(vec![ground(WHITE), text(GREY_999, 19.0, 400, None)]).unwrap();
        assert_eq!(regular[0].required, 4.5);
        let small_bold = all(vec![ground(WHITE), text(GREY_999, 18.0, 700, None)]).unwrap();
        assert_eq!(small_bold[0].required, 4.5, "18px bold is below 18.66");
    }

    fn gradient_ground(from: f32, to: f32) -> DrawCommand {
        let stop = |offset: f32, v: f32| GradientStop {
            offset,
            color: [v, v, v, 1.0],
        };
        DrawCommand::GradientPath {
            segments: vec![
                PathSegment::MoveTo { x: 0.0, y: 0.0 },
                PathSegment::LineTo { x: 240.0, y: 0.0 },
                PathSegment::LineTo { x: 240.0, y: 100.0 },
                PathSegment::LineTo { x: 0.0, y: 100.0 },
                PathSegment::Close,
            ],
            fill: None,
            stroke: None,
            fill_gradient: Some(Gradient::Linear {
                from: Vec2 { x: 0.0, y: 0.0 },
                to: Vec2 { x: 240.0, y: 0.0 },
                stops: vec![stop(0.0, from), stop(1.0, to)],
            }),
            stroke_gradient: None,
        }
    }

    #[test]
    fn text_over_a_gradient_reports_the_worst_end() {
        let Some(found) = all(vec![
            gradient_ground(1.0, 0.0),
            text(BLACK, 16.0, 400, None),
        ]) else {
            return;
        };
        let rect = found[0].rect;
        let right = (rect.x + rect.w) / 240.0;
        let darkest = 1.0 - right;
        let expected = crate::contrast::wcag_ratio(BLACK, [darkest, darkest, darkest, 1.0]);
        let ratio = found[0].ratio.unwrap();
        assert!(
            ratio < 21.0 && (ratio - expected).abs() / expected < 0.1,
            "{ratio} vs {expected}"
        );
        let flat = all(vec![ground(WHITE), text(BLACK, 16.0, 400, None)]).unwrap();
        assert!(
            ratio < flat[0].ratio.unwrap(),
            "control: the flat ground is better"
        );
    }

    #[test]
    fn a_halo_is_the_backdrop_of_its_text() {
        let halo = Halo {
            color: BLACK,
            width: 3.0,
        };
        let Some(found) = all(vec![ground(WHITE), text(GREY_999, 16.0, 400, Some(halo))]) else {
            return;
        };
        let expected = crate::contrast::wcag_ratio(GREY_999, BLACK);
        assert!((found[0].ratio.unwrap() - expected).abs() < 0.01);
        assert!(expected > 4.5);
        let bare = all(vec![ground(WHITE), text(GREY_999, 16.0, 400, None)]).unwrap();
        assert!(
            bare[0].ratio.unwrap() < 4.5,
            "control: no halo measures the ground"
        );
    }

    #[test]
    fn text_outside_every_fill_measures_against_the_clear_colour() {
        let clear = [0.2, 0.2, 0.2, 1.0];
        let side = DrawCommand::Quad {
            rect: Rect {
                x: 150.0,
                y: 0.0,
                w: 90.0,
                h: 100.0,
            },
            color: WHITE,
        };
        let Some(found) = all(vec![
            DrawCommand::Clear { color: clear },
            side,
            text(BLACK, 16.0, 400, None),
        ]) else {
            return;
        };
        let expected = crate::contrast::wcag_ratio(BLACK, clear);
        assert!(
            (found[0].ratio.unwrap() - expected).abs() < 0.02,
            "{found:?}"
        );
        assert!(expected < 4.5);
    }

    #[test]
    fn a_text_inside_a_clip_group_is_audited_and_never_painted_into_its_own_backdrop() {
        let clip = ground_clip();
        let inside = DrawCommand::ClipGroup {
            clip,
            commands: vec![text(BLACK, 16.0, 400, None)],
        };
        let Some(found) = all(vec![ground(WHITE), inside]) else {
            return;
        };
        assert_eq!(found.len(), 1);
        assert!((found[0].ratio.unwrap() - 21.0).abs() < 0.01, "{found:?}");
    }

    fn ground_clip() -> Vec<PathSegment> {
        vec![
            PathSegment::MoveTo { x: 0.0, y: 0.0 },
            PathSegment::LineTo { x: 240.0, y: 0.0 },
            PathSegment::LineTo { x: 240.0, y: 100.0 },
            PathSegment::LineTo { x: 0.0, y: 100.0 },
            PathSegment::Close,
        ]
    }

    #[test]
    fn a_text_with_nothing_painted_behind_it_has_no_ratio_and_is_not_a_failure() {
        let mut bare = host(vec![text(BLACK, 16.0, 400, None)]);
        let Ok(failing) = bare.contrast_audit() else {
            return;
        };
        assert!(failing.is_empty());
        let found = bare.contrast_audit_all().unwrap();
        assert_eq!(found[0].ratio, None);
    }

    #[test]
    fn a_host_with_no_scene_audits_nothing() {
        let mut empty = SceneHost::new();
        let Ok(found) = empty.contrast_audit_all() else {
            return;
        };
        assert!(found.is_empty());
    }
}

mod embedded_scene3d {
    use super::*;

    fn node(animated: bool) -> serde_json::Value {
        let mut mesh = serde_json::json!({"type": "draw-mesh", "shape": "box",
            "position": {"x": 0, "y": 0},
            "material": {"kind": "standard", "color": "#ff0000"}});
        if animated {
            mesh["animation"] = serde_json::json!({"durationMs": 1000, "keyframes": [
                {"at": 0, "rotateY": 0}, {"at": 1, "rotateY": 6.0}]});
        }
        serde_json::json!({"type": "canvas", "projection": "free", "scale": 1.0,
            "backgroundColor": "#00000000",
            "drawables": [{"type": "draw-scene3d", "id": "orb",
                "position": {"x": 16, "y": 16}, "width": 32, "height": 32,
                "scene": {"camera": {"mode": "front", "zoom": 2.4, "fov": 40,
                    "target": {"x": 0, "y": 0, "z": 0.5}}, "drawables": [mesh]}}]})
    }

    fn host(animated: bool) -> SceneHost {
        let mut host = SceneHost::new();
        host.set_viewport(64, 64);
        host.set_scene(node(animated)).unwrap();
        host.set_clock(0.0);
        host
    }

    fn meshes(packet: &GameRenderPacket) -> serde_json::Value {
        let scene = packet
            .draw_commands
            .iter()
            .find_map(|c| match c {
                DrawCommand::Target { commands, .. } => match commands.as_slice() {
                    [DrawCommand::Scene3D { scene }] => Some(scene),
                    _ => None,
                },
                _ => None,
            })
            .expect("the embedded scene");
        serde_json::to_value(&scene.meshes).unwrap()
    }

    #[test]
    fn motion_plays_the_embedded_scene_and_reduced_motion_shows_its_rest_pose() {
        let mut moving = host(true);
        moving.set_epoch_clock(1000.0);
        let first = meshes(&moving.frame_packet().unwrap());
        moving.set_epoch_clock(1250.0);
        let later = meshes(&moving.frame_packet().unwrap());
        assert_ne!(first, later, "with motion the pose follows the clock");

        let mut still = host(true);
        still.set_motion(false);
        still.set_epoch_clock(1000.0);
        let one = meshes(&still.frame_packet().unwrap());
        still.set_epoch_clock(1250.0);
        let two = meshes(&still.frame_packet().unwrap());
        assert_eq!(one, two, "reduced motion: the same pose at every instant");
        assert_eq!(
            one,
            meshes(&host(false).frame_packet().unwrap()),
            "reduced motion: the pose is the unanimated scene's"
        );
    }

    #[test]
    fn a_moving_embedded_scene_asks_for_frames_and_a_still_one_or_reduced_motion_does_not() {
        let mut moving = host(true);
        moving.set_epoch_clock(1000.0);
        moving.refresh_assets();
        assert!(moving.wants_frames(), "a spinning object needs frames");
        moving.set_motion(false);
        moving.refresh_assets();
        assert!(!moving.wants_frames(), "reduced motion stops the loop");
        let mut still = host(false);
        still.set_epoch_clock(1000.0);
        still.refresh_assets();
        assert!(!still.wants_frames(), "control: a still scene needs none");
    }

    #[test]
    fn a_scene_a_program_moves_asks_for_frames_also_after_the_page_is_told_again() {
        let fed = |count: u32| {
            let mut tree = node(false);
            let mesh = &mut tree["drawables"][0]["scene"]["drawables"][0];
            mesh["pivot"] = serde_json::json!("center");
            mesh["copies"] =
                serde_json::json!({"buffer": {"id": 7, "device": 1}, "offset": 0, "count": count});
            tree
        };
        let mut plain = host(false);
        plain.set_epoch_clock(1000.0);
        for count in [2, 2, 3] {
            plain.set_scene(fed(count)).unwrap();
            plain.refresh_assets();
            assert!(
                plain.wants_frames(),
                "{count} copies move while the page rests"
            );
        }
        let mut kernel = host(false);
        kernel.set_epoch_clock(1000.0);
        for count in [2, 2, 3] {
            let mut props = fed(count);
            props.as_object_mut().unwrap().remove("type");
            let props = orbital_core_base::json_value::from_json_value(&props).unwrap();
            kernel.set_scene_kernel("canvas", &props, None).unwrap();
            kernel.refresh_assets();
            assert!(
                kernel.wants_frames(),
                "{count} copies move, told as kernel values"
            );
        }
    }

    #[test]
    fn the_host_paints_the_embedded_scene_inside_its_rect_and_scroll_moves_it() {
        let Ok(mut canvas) = Canvas::new_headless() else {
            return;
        };
        canvas.set_viewport(64, 64);
        canvas.set_scene(node(false)).unwrap();
        let packet = canvas.frame_packet().unwrap();
        let Ok(pixels) = canvas.render_packet_to_rgba(&packet) else {
            return;
        };
        let inside = |p: &[u8]| {
            p.chunks_exact(4)
                .enumerate()
                .filter(|(_, px)| px[3] > 0)
                .map(|(i, _)| ((i % 64) as u32, (i / 64) as u32))
                .collect::<Vec<_>>()
        };
        let drawn = inside(&pixels);
        assert!(drawn.len() > 100, "the box paints: {}", drawn.len());
        assert!(
            drawn
                .iter()
                .all(|&(x, y)| (16..48).contains(&x) && (16..48).contains(&y)),
            "nothing outside the rect"
        );
        let moved = packet.scrolled(16.0);
        let Ok(scrolled) = canvas.render_packet_to_rgba(&moved) else {
            return;
        };
        let top = |points: &[(u32, u32)]| points.iter().map(|p| p.1).min().unwrap();
        assert_eq!(
            top(&inside(&scrolled)) + 16,
            top(&drawn),
            "the page moved it up"
        );
    }

    fn page(animated: bool, extra: Option<serde_json::Value>) -> serde_json::Value {
        let mut page = node(animated);
        let drawables = page["drawables"].as_array_mut().unwrap();
        drawables.push(serde_json::json!({"type": "draw-text", "text": "headline",
            "color": "#000000", "font": "12px sans-serif", "position": {"x": 2, "y": 2}}));
        drawables.extend(extra);
        page
    }

    fn page_host(page: serde_json::Value) -> SceneHost {
        let mut host = SceneHost::new();
        host.set_viewport(64, 64);
        host.set_scene(page).unwrap();
        host.set_clock(0.0);
        host
    }

    fn headline(packet: &GameRenderPacket) -> serde_json::Value {
        let command = packet
            .draw_commands
            .iter()
            .find(|c| matches!(c, DrawCommand::Text { text, .. } if text == "headline"))
            .expect("the headline");
        serde_json::to_value(command).unwrap()
    }

    #[test]
    fn a_spinning_object_is_remapped_alone_and_never_the_page() {
        let mut host = page_host(page(true, None));
        host.set_epoch_clock(1000.0);
        let first = host.frame_packet().unwrap();
        host.set_epoch_clock(1250.0);
        let later = host.frame_packet().unwrap();
        assert_ne!(meshes(&first), meshes(&later), "the pose follows the clock");
        assert_eq!(host.timed_maps(), 0, "the page is not mapped again");
        assert_eq!(
            headline(&first),
            headline(&later),
            "the rest of the packet is the cached one"
        );
        host.refresh_assets();
        assert!(host.wants_frames(), "the spinner keeps the loop going");
    }

    #[test]
    fn reduced_motion_shows_the_rest_pose_on_a_page_with_a_spinner() {
        let mut host = page_host(page(true, None));
        host.set_motion(false);
        host.set_epoch_clock(1000.0);
        let one = meshes(&host.frame_packet().unwrap());
        host.set_epoch_clock(1250.0);
        assert_eq!(one, meshes(&host.frame_packet().unwrap()));
        assert_eq!(
            one,
            meshes(&page_host(page(false, None)).frame_packet().unwrap())
        );
        host.refresh_assets();
        assert!(!host.wants_frames());
        assert_eq!(host.timed_maps(), 0);
    }

    #[test]
    fn a_page_with_a_pulse_beside_the_spinner_still_maps_per_frame() {
        let pulse = serde_json::json!({"type": "draw-shape", "shape": "rect",
            "position": {"x": 40, "y": 40}, "width": 8, "height": 8, "fill": "#ff0000",
            "animation": {"durationMs": 1000, "keyframes": [
                {"at": 0, "opacity": 0.2}, {"at": 1, "opacity": 1.0}]}});
        let mut with_pulse = page_host(page(true, Some(pulse.clone())));
        with_pulse.set_epoch_clock(1000.0);
        let _ = with_pulse.frame_packet();
        let _ = with_pulse.frame_packet();
        assert_eq!(with_pulse.timed_maps(), 2, "a 2D epoch animation maps");
        let mut only_pulse = page_host(serde_json::json!({"type": "canvas", "projection": "free",
            "scale": 1.0, "drawables": [pulse]}));
        only_pulse.set_epoch_clock(1000.0);
        let _ = only_pulse.frame_packet();
        let _ = only_pulse.frame_packet();
        assert_eq!(only_pulse.timed_maps(), 2, "control: no scene3d, as before");
    }

    #[test]
    fn a_tinted_icon_paints_in_the_tint_through_the_host() {
        let _assets = hold_assets();
        let Ok(mut canvas) = Canvas::new_headless() else {
            return;
        };
        let svg = "data:image/svg+xml;utf8,%3Csvg%20xmlns%3D%22http%3A%2F%2Fwww.w3.org%2F2000%2Fsvg%22%20width%3D%2216%22%20height%3D%2216%22%3E%3Crect%20width%3D%2216%22%20height%3D%2216%22%20fill%3D%22%23000000%22%2F%3E%3C%2Fsvg%3E";
        let scene = |tint: Option<&str>| {
            let mut sprite = serde_json::json!({"type": "draw-sprite", "position": {"x": 8, "y": 8},
                "width": 16, "height": 16, "asset": {"url": svg}});
            if let Some(tint) = tint {
                sprite["tint"] = tint.into();
            }
            serde_json::json!({"type": "canvas", "projection": "free", "scale": 1.0,
                "backgroundColor": "#00000000", "drawables": [sprite]})
        };
        canvas.set_viewport(32, 32);
        let centre = |canvas: &mut Canvas, tint: Option<&str>| {
            canvas.set_scene(scene(tint)).unwrap();
            canvas.settle_assets(std::time::Duration::from_secs(2));
            let packet = canvas.frame_packet()?;
            let pixels = canvas.render_packet_to_rgba(&packet).ok()?;
            let i = (16 * 32 + 16) * 4;
            Some([pixels[i], pixels[i + 1], pixels[i + 2], pixels[i + 3]])
        };
        let Some(red) = centre(&mut canvas, Some("#ff0000")) else {
            return;
        };
        assert!(
            red[0] > 240 && red[1] < 8 && red[2] < 8 && red[3] > 240,
            "{red:?}"
        );
        let Some(plain) = centre(&mut canvas, None) else {
            return;
        };
        assert!(
            plain[0] < 8 && plain[3] > 240,
            "control: untinted stays black {plain:?}"
        );
    }
}

fn glow_host(at: f64) -> Canvas {
    let mut renderer = Canvas::new_headless().unwrap();
    renderer.set_motion(true);
    renderer
        .set_scene(serde_json::json!({
            "type": "canvas", "mode": "2d", "projection": "free", "scale": 1,
            "drawables": [{"type": "draw-shape", "shape": "ellipse", "position": {"x": 40, "y": 40},
                "anchor": "center", "radiusX": 10, "fill": "#ffffff",
                "shadow": {"color": "#00ff00", "blur": 8},
                "animation": {"startMs": 5000, "durationMs": 1000,
                    "keyframes": [{"at": 0, "opacity": 0}, {"at": 1, "opacity": 1}]}}]
        }))
        .unwrap();
    renderer.set_epoch_clock(at);
    renderer
}

fn faded_glow(renderer: &Canvas) -> (f32, serde_json::Value) {
    renderer
        .frame_packet()
        .unwrap()
        .draw_commands
        .iter()
        .find_map(|c| match c {
            packet::DrawCommand::Faded {
                opacity, commands, ..
            } => Some((*opacity, serde_json::to_value(commands).unwrap())),
            _ => None,
        })
        .expect("the glow plays as a Faded layer")
}

#[test]
fn a_fading_glow_carries_its_opacity_outside_one_unchanging_layer() {
    let _assets = hold_assets();
    let (a, content_a) = faded_glow(&glow_host(5250.0));
    let (b, content_b) = faded_glow(&glow_host(5750.0));
    assert!(
        (a - 0.25).abs() < 1e-3 && (b - 0.75).abs() < 1e-3,
        "{a} {b}"
    );
    assert_eq!(
        content_a, content_b,
        "the cached content is the same every frame"
    );
    let mut still = glow_host(5250.0);
    still
        .set_scene(serde_json::json!({
            "type": "canvas", "mode": "2d", "projection": "free", "scale": 1,
            "drawables": [{"type": "draw-shape", "shape": "ellipse", "position": {"x": 40, "y": 40},
                "anchor": "center", "radiusX": 10, "fill": "#ffffff",
                "shadow": {"color": "#00ff00", "blur": 8}}]
        }))
        .unwrap();
    assert!(
        !still
            .frame_packet()
            .unwrap()
            .draw_commands
            .iter()
            .any(|c| matches!(c, packet::DrawCommand::Faded { .. })),
        "control: an unanimated glow has no wrapper"
    );
}

mod sprung_text {
    use super::*;

    const EPOCH: f64 = 1_700_000_005_000.0;

    fn scene(x: f64, width: f64, spring: bool, timed: bool) -> serde_json::Value {
        let mut text = serde_json::json!({
            "type": "draw-text", "id": "cl1", "color": "#000000", "font": "14px sans-serif",
            "text": "one two three four five six seven eight nine ten eleven twelve",
            "position": {"x": x, "y": 200}, "width": width
        });
        if spring {
            text["spring"] = serde_json::json!({"stiffness": 220, "damping": 26});
        }
        if timed {
            text["animation"] = serde_json::json!({"startMs": EPOCH - 4000.0, "durationMs": 870, "loop": false,
                "keyframes": [{"at": 0, "offsetY": 18, "opacity": 0}, {"at": 1, "offsetY": 0, "opacity": 1}]});
        }
        let mut drawables = vec![text];
        if timed {
            drawables.push(serde_json::json!({"type": "draw-text", "id": "typed", "text": "hello", "color": "#000000",
                "font": "12px sans-serif", "position": {"x": 5, "y": 5},
                "reveal": {"startMs": EPOCH - 4000.0, "perGlyphMs": 100, "durationMs": 100}}));
        }
        serde_json::json!({
            "type": "canvas", "mode": "2d", "projection": "free", "scale": 1,
            "drawables": drawables
        })
    }

    fn lines(host: &SceneHost) -> Vec<(f32, f32, String)> {
        host.frame_packet()
            .unwrap()
            .draw_commands
            .iter()
            .filter_map(|c| match c {
                DrawCommand::Text { pos, text, .. } => Some((pos.x, pos.y, text.clone())),
                _ => None,
            })
            .collect()
    }

    fn host(timed: bool) -> SceneHost {
        let mut host = SceneHost::new();
        host.set_viewport(1280, 720);
        if timed {
            host.set_epoch_clock(EPOCH);
        }
        host
    }

    fn pump(host: &mut SceneHost, from: f64, ms: f64) -> f64 {
        let mut t = from;
        while t < from + ms {
            t += 1000.0 / 60.0;
            host.set_clock(t);
        }
        t
    }

    fn moves_to_the_new_rect(timed: bool) {
        let mut moved = host(timed);
        moved.set_scene(scene(175.0, 80.0, true, timed)).unwrap();
        moved.set_clock(5000.0);
        let _ = lines(&moved);
        moved.set_scene(scene(619.2, 598.3, true, timed)).unwrap();
        assert!(moved.wants_frames(), "the spring is moving");
        let mid = pump(&mut moved, 5000.0, 100.0);
        assert!(moved.wants_frames(), "still moving after 100 ms");
        let x = lines(&moved)[0].0;
        assert!(x > 176.0 && x < 618.0, "in flight, not jumped: {x}");
        pump(&mut moved, mid, 3000.0);
        assert!(moved.springs.settled());
        let mut fresh = host(timed);
        fresh.set_scene(scene(619.2, 598.3, true, timed)).unwrap();
        fresh.set_clock(5000.0);
        pump(&mut fresh, 5000.0, 3000.0);
        let (got, want) = (lines(&moved), lines(&fresh));
        assert!(!want.is_empty());
        assert_eq!(got, want);
        assert!((want[0].0 - 619.2).abs() < 0.5, "{want:?}");
    }

    #[test]
    fn a_spring_text_ends_at_the_new_rect() {
        moves_to_the_new_rect(false);
    }

    #[test]
    fn a_spring_text_in_a_timed_scene_ends_at_the_new_rect() {
        moves_to_the_new_rect(true);
    }

    #[test]
    fn a_plain_text_jumps_to_the_new_rect() {
        let mut h = host(false);
        h.set_scene(scene(175.0, 80.0, false, false)).unwrap();
        h.set_scene(scene(619.2, 598.3, false, false)).unwrap();
        let mut fresh = host(false);
        fresh.set_scene(scene(619.2, 598.3, false, false)).unwrap();
        assert_eq!(lines(&h), lines(&fresh));
    }

    #[test]
    fn an_unchanged_spring_text_stays_put_and_wants_no_frames() {
        let mut h = host(false);
        h.set_scene(scene(175.0, 80.0, true, false)).unwrap();
        let before = lines(&h);
        h.set_scene(scene(175.0, 80.0, true, false)).unwrap();
        assert!(h.springs.settled());
        assert_eq!(lines(&h), before);
    }
}

fn scroll_to_page(to: Option<serde_json::Value>) -> serde_json::Value {
    let mut scene = serde_json::json!({
        "type": "canvas", "mode": "2d", "projection": "free", "camera": {"zoom": 1}, "width": 200, "height": 100,
        "drawables": [{"type": "draw-shape", "id": "art", "shape": "rect", "anchor": "top-left",
            "position": {"x": 0, "y": 0}, "width": 200, "height": 40, "fill": "#000000"}],
        "scroll": {"height": 600, "event": "SCROLLED"}
    });
    if let Some(to) = to {
        scene["scroll"]["to"] = to;
    }
    scene
}

fn semantic_page() -> serde_json::Value {
    let mut scene = scroll_to_page(None);
    scene["drawables"][0]["semantic"] = serde_json::json!({"role": "button", "name": "art"});
    scene
}

#[test]
fn the_semantic_revision_moves_exactly_when_the_tree_it_names_would_answer_differently() {
    let mut host = SceneHost::new();
    host.set_scene(semantic_page()).unwrap();
    let first = host.semantic_revision();
    let tree = host.semantic_tree();
    assert_eq!(tree.len(), 1);
    assert_eq!(
        host.semantic_revision(),
        first,
        "asking again without a change keeps the number"
    );
    host.scroll_by(50.0);
    let scrolled = host.semantic_revision();
    assert_ne!(
        scrolled, first,
        "a scroll moves the nodes, so the number moves"
    );
    assert_ne!(
        host.semantic_tree()[0].rect.y,
        tree[0].rect.y,
        "control: the tree did answer differently"
    );
    host.scroll_by(0.0);
    assert_eq!(
        host.semantic_revision(),
        scrolled,
        "control: a scroll by nothing changes nothing"
    );
    host.set_scene(semantic_page()).unwrap();
    assert_ne!(
        host.semantic_revision(),
        scrolled,
        "a new scene replaces the nodes"
    );
}

#[test]
fn the_semantic_tree_is_written_as_json_once_per_change_and_handed_back_until_the_next() {
    let builds = |host: &SceneHost| {
        host.semantic_json_builds
            .load(std::sync::atomic::Ordering::Relaxed)
    };
    let mut host = SceneHost::new();
    host.set_scene(semantic_page()).unwrap();
    let first = host.semantic_tree_json();
    let written = builds(&host);
    assert!(
        first.contains("\"role\":\"button\""),
        "control: the tree is in the JSON: {first}"
    );
    for _ in 0..3 {
        assert_eq!(host.semantic_tree_json(), first);
    }
    assert_eq!(
        builds(&host),
        written,
        "an unchanged tree is handed back, not written again"
    );
    host.scroll_by(50.0);
    let scrolled = host.semantic_tree_json();
    assert_ne!(scrolled, first, "a scroll moves the rects in the JSON");
    assert_eq!(
        builds(&host),
        written + 1,
        "control: a change is written once"
    );
}

#[test]
fn a_scroll_to_request_moves_the_page_once_per_request_number() {
    let mut host = SceneHost::new();
    host.set_scene(scroll_to_page(Some(serde_json::json!({"y": 200, "n": 1}))))
        .unwrap();
    assert_eq!(host.page_scroll(), 200.0, "the request moves the page");
    host.scroll_by(50.0);
    host.set_scene(scroll_to_page(Some(serde_json::json!({"y": 200, "n": 1}))))
        .unwrap();
    assert_eq!(
        host.page_scroll(),
        250.0,
        "the same request number is not applied twice"
    );
    host.set_scene(scroll_to_page(Some(serde_json::json!({"y": 9999, "n": 2}))))
        .unwrap();
    assert_eq!(
        host.page_scroll(),
        500.0,
        "a new request is clamped to the content"
    );
}

#[test]
fn control_without_a_scroll_to_request_the_page_stays_where_the_reader_left_it() {
    let mut host = SceneHost::new();
    host.set_scene(scroll_to_page(None)).unwrap();
    assert_eq!(host.page_scroll(), 0.0);
    host.scroll_by(120.0);
    host.set_scene(scroll_to_page(None)).unwrap();
    assert_eq!(host.page_scroll(), 120.0);
}

#[test]
fn a_split_scene_reads_the_liveness_of_the_whole_one_and_only_its_new_drawables() {
    let scene = |text: &str| {
        serde_json::json!({"type": "canvas", "mode": "2d", "projection": "free", "scale": 1, "drawables": [
            {"id": "typed", "type": "draw-text", "text": text, "color": "#000000", "font": "12px sans-serif",
                "position": {"x": 5, "y": 5}, "reveal": {"startMs": 5000, "perGlyphMs": 100, "durationMs": 100}},
            {"id": "glow", "type": "draw-shape", "shape": "rect", "position": {"x": 0, "y": 0}, "width": 4, "height": 4,
                "material": {"wgsl": "x", "params": [], "live": true}}
        ], "children": [{"type": "draw-shape", "shape": "rect", "position": {"x": 1, "y": 1}, "width": 2, "height": 2}]})
    };
    let mut host = SceneHost::new();
    let first = orbital_canvas_base::scene_doc::SceneDoc::split(scene("hello"));
    let read = host.read_liveness(&first);
    assert_eq!(
        read,
        frame::Liveness::read(&scene("hello")),
        "the split scene is as live as the whole one"
    );
    assert_eq!(host.liveness_parts.len(), 2);
    let mut next = orbital_canvas_base::scene_doc::SceneDoc::split(scene("hello there"));
    std::sync::Arc::make_mut(next.drawables.as_mut().unwrap())[1] =
        std::sync::Arc::clone(&first.drawables.as_ref().unwrap()[1]);
    let kept = host
        .liveness_parts
        .get(&(std::sync::Arc::as_ptr(&first.drawables.as_ref().unwrap()[1]) as usize))
        .cloned();
    assert_eq!(
        host.read_liveness(&next),
        frame::Liveness::read(&scene("hello there")),
        "and stays so after a change"
    );
    let now = host
        .liveness_parts
        .get(&(std::sync::Arc::as_ptr(&first.drawables.as_ref().unwrap()[1]) as usize))
        .cloned();
    assert_eq!(
        kept.map(|k| k.1),
        now.map(|n| n.1),
        "the shared drawable's part is carried over"
    );
    assert_eq!(
        host.liveness_parts.len(),
        2,
        "control: parts of drawables that left are dropped"
    );
}

#[test]
fn a_press_on_a_drawable_in_an_origin_reports_that_origins_offset_and_a_page_drawable_reports_none()
{
    let mut r = SceneHost::new();
    r.set_scene(serde_json::json!({
        "type": "canvas", "mode": "2d", "projection": "free", "camera": {"zoom": 1}, "pointerDownEvent": "DOWN",
        "origins": {"card": {"x": 100, "y": 50}},
        "drawables": [
            {"type": "draw-shape", "id": "in", "shape": "rect", "anchor": "top-left", "origin": "card",
             "position": {"x": 0, "y": 0}, "width": 40, "height": 20, "fill": "#000000", "hit": true},
            {"type": "draw-shape", "id": "page", "shape": "rect", "anchor": "top-left",
             "position": {"x": 0, "y": 200}, "width": 40, "height": 20, "fill": "#000000", "hit": true}]
    }))
    .unwrap();
    r.input("touch-down", 110.0, 55.0, 0, None);
    let down = r.take_scene_events();
    assert_eq!(down[0].payload["target"], "in");
    assert_eq!(
        (
            down[0].payload["originX"].clone(),
            down[0].payload["originY"].clone(),
            down[0].payload["originScale"].clone()
        ),
        (
            serde_json::json!(100.0),
            serde_json::json!(50.0),
            serde_json::json!(1.0)
        )
    );
    r.input("touch-up", 110.0, 55.0, 0, None);
    r.take_scene_events();
    r.input("touch-down", 10.0, 205.0, 0, None);
    let down = r.take_scene_events();
    assert_eq!(down[0].payload["target"], "page");
    assert!(
        down[0].payload.get("originX").is_none(),
        "control: a page drawable's press names no origin"
    );
}

#[test]
fn a_press_in_a_scaled_origin_carries_the_origin_scale_and_lands_on_the_scaled_drawable() {
    let mut r = SceneHost::new();
    r.set_scene(serde_json::json!({
        "type": "canvas", "mode": "2d", "projection": "free", "camera": {"zoom": 1}, "pointerDownEvent": "DOWN",
        "origins": {"view": {"x": 100, "y": 50, "scale": 2}},
        "drawables": [
            {"type": "draw-shape", "id": "in", "shape": "rect", "anchor": "top-left", "origin": "view",
             "position": {"x": 10, "y": 0}, "width": 20, "height": 10, "fill": "#000000", "hit": true}]
    }))
    .unwrap();
    r.input("touch-down", 150.0, 65.0, 0, None);
    let down = r.take_scene_events();
    assert_eq!(
        down[0].payload["target"], "in",
        "the drawable covers 120..160 by 50..70 on the page"
    );
    assert_eq!(down[0].payload["originScale"], serde_json::json!(2.0));
    r.input("touch-up", 150.0, 65.0, 0, None);
    r.take_scene_events();
    r.input("touch-down", 115.0, 55.0, 0, None);
    let missed = r.take_scene_events();
    assert!(
        missed.iter().all(|e| e.payload["target"] != "in"),
        "control: left of the scaled drawable, where its unscaled box would reach, is not a hit"
    );
}

#[test]
fn a_canvas_reports_its_resolved_origins_once_per_change_and_a_canvas_without_the_event_reports_none(
) {
    let scene = |card_x: f64, event: bool| {
        let mut s = serde_json::json!({
            "type": "canvas", "mode": "2d", "projection": "free", "camera": {"zoom": 1},
            "origins": {"card": {"x": card_x, "y": 10}, "inner": {"x": 5, "y": 5, "origin": "card"}},
            "drawables": [{"type": "draw-shape", "id": "a", "shape": "rect", "anchor": "top-left", "origin": "inner",
                "position": {"x": 0, "y": 0}, "width": 4, "height": 4, "fill": "#000000"}]
        });
        if event {
            s["originsEvent"] = serde_json::json!("ORIGINS");
        }
        s
    };
    let mut r = SceneHost::new();
    r.set_scene(scene(100.0, true)).unwrap();
    let sent: Vec<_> = r
        .take_scene_events()
        .into_iter()
        .filter(|e| e.event == "ORIGINS")
        .collect();
    assert_eq!(sent.len(), 1);
    assert_eq!(
        sent[0].payload,
        serde_json::json!({"offsets": {"card": {"x": 100.0, "y": 10.0, "scale": 1.0}, "inner": {"x": 105.0, "y": 15.0, "scale": 1.0}}})
    );
    r.set_scene(scene(100.0, true)).unwrap();
    assert!(
        r.take_scene_events().iter().all(|e| e.event != "ORIGINS"),
        "unchanged origins are not reported again"
    );
    r.set_scene(scene(140.0, true)).unwrap();
    let moved: Vec<_> = r
        .take_scene_events()
        .into_iter()
        .filter(|e| e.event == "ORIGINS")
        .collect();
    assert_eq!(
        moved[0].payload["offsets"]["inner"],
        serde_json::json!({"x": 145.0, "y": 15.0, "scale": 1.0})
    );
    let mut quiet = SceneHost::new();
    quiet.set_scene(scene(100.0, false)).unwrap();
    assert!(
        quiet
            .take_scene_events()
            .iter()
            .all(|e| e.event != "ORIGINS"),
        "control: no originsEvent, no report"
    );
}

fn pinned_canvas_page(clip: bool, material: bool, scrolled_part: bool) -> serde_json::Value {
    let mut ground = serde_json::json!({"type": "draw-shape", "id": "stage:bg", "shape": "rect", "anchor": "top-left",
        "position": {"x": 0, "y": 0}, "width": 375, "height": 360, "fill": "#0b1020"});
    if material {
        ground["material"] = serde_json::json!({"wgsl": "fn shade(px: Pixel) -> vec4<f32> { return px.color; }", "params": [], "live": false});
    }
    let mut world = vec![
        serde_json::json!({"type": "draw-shape", "id": "stage:node", "shape": "rect", "anchor": "top-left",
        "position": {"x": 40, "y": 40}, "width": 120, "height": 60, "fill": "#182039"}),
    ];
    if scrolled_part {
        world.push(serde_json::json!({"type": "draw-shape", "id": "stage:late", "shape": "rect", "anchor": "top-left",
            "position": {"x": 200, "y": 40}, "width": 90, "height": 50, "fill": "#182039",
            "animation": {"clock": "scroll", "from": 100, "to": 400, "keyframes": [{"at": 0, "opacity": 0}, {"at": 1, "opacity": 1}]}}));
    }
    let mut inner = serde_json::json!({"type": "draw-group", "id": "stage-clip", "position": {"x": 0, "y": 0},
        "items": [ground, {"type": "draw-group", "id": "stage-world", "position": {"x": 0, "y": 0}, "items": world}]});
    if clip {
        inner["clip"] = serde_json::json!("M0 0H375V360H0Z");
    }
    let mut drawables = vec![
        serde_json::json!({"type": "draw-group", "id": "rasm:in:stage", "position": {"x": 0, "y": 0},
        "origin": "right", "items": [{"type": "draw-group", "id": "rasm:fixed:stage", "position": {"x": 0, "y": 0},
        "fixed": true, "items": [inner]}]}),
    ];
    for i in 0..30 {
        drawables.push(serde_json::json!({"type": "draw-shape", "id": format!("p{i}"), "shape": "rect", "anchor": "top-left",
            "position": {"x": 0, "y": 420 + i * 120}, "width": 340, "height": 80, "fill": "#eef1fa"}));
    }
    serde_json::json!({
        "type": "canvas", "mode": "2d", "projection": "free", "camera": {"zoom": 1}, "width": 375, "height": 812,
        "origins": {"tour": {"x": 0, "y": 0}, "right": {"x": 0, "y": 0, "origin": "tour"}},
        "scroll": {"height": 4200},
        "drawables": drawables
    })
}

fn draws_pinned_ground(packet: &GameRenderPacket) -> bool {
    packet.draw_commands.iter().any(|c| {
        format!("{c:?}").contains("w: 375.0, h: 360.0") && !format!("{c:?}").contains("y: -")
    })
}

#[test]
fn a_pinned_canvas_in_an_origin_is_still_drawn_after_the_page_scrolls() {
    for (clip, material, scrolled_part) in [
        (false, false, false),
        (true, false, false),
        (true, true, false),
        (true, true, true),
        (false, false, true),
    ] {
        let mut r = SceneHost::new();
        r.set_scene(pinned_canvas_page(clip, material, scrolled_part))
            .unwrap();
        assert!(
            draws_pinned_ground(&r.frame_packet().unwrap()),
            "drawn at rest: clip {clip} material {material} scrolled part {scrolled_part}"
        );
        r.wheel(10.0, 500.0, 0.0, 500.0, false);
        assert!(
            r.page_scroll() > 400.0,
            "the page scrolled: {}",
            r.page_scroll()
        );
        assert!(
            draws_pinned_ground(&r.frame_packet().unwrap()),
            "pinned after the scroll: clip {clip} material {material} scrolled part {scrolled_part}"
        );
    }
}

#[test]
fn a_pinned_canvas_in_an_origin_is_still_drawn_after_the_page_scrolls_on_the_epoch_clock() {
    for (clip, material, scrolled_part) in [
        (false, false, false),
        (true, true, false),
        (true, true, true),
    ] {
        for scroll_while_live in [true, false] {
            let mut page = pinned_canvas_page(clip, material, scrolled_part);
            page["drawables"].as_array_mut().unwrap().push(serde_json::json!({"type": "draw-shape", "id": "entering",
                "shape": "rect", "anchor": "top-left", "position": {"x": 0, "y": 430}, "width": 300, "height": 40, "fill": "#eef1fa",
                "animation": {"startMs": 1000, "durationMs": 500, "loop": false,
                    "keyframes": [{"at": 0, "opacity": 0, "offsetY": 14}, {"at": 1, "opacity": 1, "offsetY": 0}]}}));
            let mut r = SceneHost::new();
            r.set_scene(page).unwrap();
            r.set_epoch_clock(1200.0);
            assert!(
                draws_pinned_ground(&r.frame_packet().unwrap()),
                "drawn while the entry plays"
            );
            if !scroll_while_live {
                r.set_epoch_clock(5000.0);
                assert!(
                    draws_pinned_ground(&r.frame_packet().unwrap()),
                    "drawn once settled"
                );
            }
            r.wheel(10.0, 500.0, 0.0, 500.0, false);
            assert!(r.page_scroll() > 400.0);
            let label = format!("clip {clip} material {material} scrolled part {scrolled_part} scroll while live {scroll_while_live}");
            assert!(
                draws_pinned_ground(&r.frame_packet().unwrap()),
                "pinned right after the scroll: {label}"
            );
            r.set_epoch_clock(6000.0);
            assert!(
                draws_pinned_ground(&r.frame_packet().unwrap()),
                "pinned once settled after the scroll: {label}"
            );
        }
    }
}

#[test]
fn a_pinned_canvas_in_an_origin_is_still_drawn_when_a_scene_sent_as_text_reuses_it_after_a_scroll()
{
    for (clip, material, scrolled_part) in [
        (false, false, false),
        (true, true, false),
        (true, true, true),
    ] {
        let page = pinned_canvas_page(clip, material, scrolled_part);
        let mut r = SceneHost::new();
        r.set_scene_text(&page.to_string()).unwrap();
        assert!(
            draws_pinned_ground(&r.frame_packet().unwrap()),
            "drawn at rest"
        );
        r.wheel(10.0, 500.0, 0.0, 500.0, false);
        assert!(r.page_scroll() > 400.0);
        let label = format!("clip {clip} material {material} scrolled part {scrolled_part}");
        assert!(
            draws_pinned_ground(&r.frame_packet().unwrap()),
            "pinned after the scroll: {label}"
        );
        let mut again = page.clone();
        again["drawables"][3]["fill"] = serde_json::json!("#ffffff");
        r.set_scene_text(&again.to_string()).unwrap();
        assert!(
            draws_pinned_ground(&r.frame_packet().unwrap()),
            "pinned when another drawable changed: {label}"
        );
        r.set_scene_text(&again.to_string()).unwrap();
        assert!(
            draws_pinned_ground(&r.frame_packet().unwrap()),
            "pinned when the same scene came again: {label}"
        );
    }
}

fn after_an_empty_pinned_drawable(page: serde_json::Value) -> serde_json::Value {
    let mut page = page;
    let empty = serde_json::json!({"type": "draw-group", "id": "rasm:in:code", "position": {"x": 0, "y": 0}, "origin": "right",
        "items": [{"type": "draw-group", "id": "rasm:fixed:code", "position": {"x": 0, "y": 0}, "fixed": true, "items": []}]});
    page["drawables"].as_array_mut().unwrap().insert(0, empty);
    page
}

#[test]
fn a_pinned_canvas_right_after_an_empty_pinned_drawable_stays_pinned_when_the_scene_is_mapped_again(
) {
    let page = after_an_empty_pinned_drawable(pinned_canvas_page(true, true, false));
    let mut r = SceneHost::new();
    r.set_scene_text(&page.to_string()).unwrap();
    assert!(
        draws_pinned_ground(&r.frame_packet().unwrap()),
        "drawn at rest"
    );
    let mut again = page.clone();
    again["drawables"][4]["fill"] = serde_json::json!("#ffffff");
    r.set_scene_text(&again.to_string()).unwrap();
    r.wheel(10.0, 500.0, 0.0, 500.0, false);
    assert!(r.page_scroll() > 400.0);
    assert!(
        draws_pinned_ground(&r.frame_packet().unwrap()),
        "the canvas, replayed from the last mapping, keeps its pinned range"
    );
}

#[test]
fn control_a_fixed_group_still_folds_the_fixed_groups_nested_in_it_into_one_range() {
    let mut page = pinned_canvas_page(false, false, false);
    page["drawables"][0]["items"][0]["items"][0]["items"][1]["fixed"] = serde_json::json!(true);
    let mut r = SceneHost::new();
    r.set_scene_text(&page.to_string()).unwrap();
    let packet = r.frame_packet().unwrap();
    let ground = packet
        .draw_commands
        .iter()
        .position(|c| format!("{c:?}").contains("w: 375.0, h: 360.0"))
        .expect("the ground is drawn");
    let covering: Vec<_> = packet
        .pinned
        .iter()
        .filter(|&&(a, b)| a <= ground && ground < b)
        .collect();
    assert_eq!(
        covering.len(),
        1,
        "one range covers the pinned group and what is pinned inside it: {:?}",
        packet.pinned
    );
    r.wheel(10.0, 500.0, 0.0, 500.0, false);
    assert!(draws_pinned_ground(&r.frame_packet().unwrap()));
}

#[test]
fn a_frame_replaying_an_unchanged_scene_shares_its_commands_with_the_last_frame() {
    let mut r = SceneHost::new();
    r.set_scene(serde_json::json!({"type": "svg-ring", "r": 30}))
        .unwrap();
    r.set_motion(false);
    r.set_clock(100.0);
    let first = r.frame_packet().unwrap();
    r.set_clock(350.0);
    let second = r.frame_packet().unwrap();
    assert!(!first.draw_commands.is_empty());
    assert!(
        first.draw_commands.shares_with(&second.draw_commands),
        "the second frame holds the first frame's command list, not a copy"
    );
}

fn ground_scene(fill: &str) -> serde_json::Value {
    let tiles: Vec<_> = (0..40)
        .map(|i| {
            serde_json::json!({"type": "draw-shape", "shape": "rect", "position": {"x": i * 4, "y": 3},
                "width": 3, "height": 6, "fill": fill, "id": format!("tile{i}")})
        })
        .collect();
    serde_json::json!({
        "type": "canvas", "mode": "2d", "projection": "free", "scale": 1,
        "drawables": [
            {"type": "draw-group", "id": "ground", "position": {"x": 0, "y": 40},
             "target": {"id": "ground", "width": 160, "height": 16}, "items": tiles},
            {"type": "draw-text", "text": "hi", "color": "#000000",
             "font": "12px sans-serif", "position": {"x": 5, "y": 5},
             "animation": {"startMs": 5000, "durationMs": 1000, "loop": true,
                "keyframes": [{"at": 0, "opacity": 1}, {"at": 1, "opacity": 0.25}]}}]
    })
}

fn ground_commands(renderer: &Canvas) -> packet::Commands {
    renderer
        .frame_packet()
        .unwrap()
        .draw_commands
        .iter()
        .find_map(|c| match c {
            packet::DrawCommand::Target { id, commands, .. } if id == "ground" => {
                Some(commands.clone())
            }
            _ => None,
        })
        .expect("the ground target")
}

#[test]
fn target_commands_shared_between_two_frames_of_a_live_timed_scene() {
    let _assets = hold_assets();
    let mut renderer = Canvas::new_headless().unwrap();
    renderer.set_motion(true);
    renderer.set_scene(ground_scene("#00ff00")).unwrap();
    renderer.set_epoch_clock(5300.0);
    let first = ground_commands(&renderer);
    renderer.set_epoch_clock(5400.0);
    let second = ground_commands(&renderer);
    assert!(first.len() >= 40, "the target holds its tiles");
    assert!(
        first.shares_with(&second),
        "the unchanged target's tiles are the one list in both frames, not a copy"
    );
}

#[test]
fn target_commands_shared_control_changed_content_gives_an_unshared_list() {
    let _assets = hold_assets();
    let mut renderer = Canvas::new_headless().unwrap();
    renderer.set_motion(true);
    renderer.set_scene(ground_scene("#00ff00")).unwrap();
    renderer.set_epoch_clock(5300.0);
    let first = ground_commands(&renderer);
    renderer.set_scene(ground_scene("#ff0000")).unwrap();
    renderer.set_epoch_clock(5400.0);
    let second = ground_commands(&renderer);
    assert!(
        !first.shares_with(&second),
        "control: a changed tile colour is a new list"
    );
}

fn selectable_text_host() -> (SceneHost, mappers::scene::TextHit) {
    let mut r = SceneHost::new();
    r.set_scene(serde_json::json!({
        "type": "canvas", "mode": "2d", "projection": "free", "camera": {"zoom": 1},
        "pointerDownEvent": "DOWN", "pointerUpEvent": "UP", "pointerMoveEvent": "MOVE", "pointerHoldEvent": "HOLD",
        "drawables": [
            {"type": "draw-text", "id": "t", "text": "hello world", "position": {"x": 0, "y": 0}, "anchor": "top-left",
             "color": "#ffffff", "font": "20px sans-serif", "align": "left", "baseline": "middle", "hit": true},
            {"type": "draw-shape", "id": "b", "shape": "rect", "anchor": "top-left", "position": {"x": 0, "y": 100},
             "width": 100, "height": 40, "fill": "#000000", "hit": true}]
    }))
    .unwrap();
    let hit = r
        .text_hits
        .iter()
        .find(|h| h.id == "t")
        .expect("caret positions")
        .clone();
    (r, hit)
}

#[test]
fn a_drag_on_a_hit_text_reports_the_index_on_every_move_and_on_release() {
    let (mut r, hit) = selectable_text_host();
    let y = hit.lines[0].top + 1.0;
    r.input("touch-down", hit.lines[0].edges[1] + 0.5, y, 0, None);
    r.take_scene_events();
    r.input("touch-move", hit.lines[0].edges[5] + 0.5, y, 0, None);
    let moved = r.take_scene_events();
    let mv = moved.iter().find(|e| e.event == "MOVE").expect("a move");
    assert_eq!(
        mv.payload["index"],
        serde_json::json!(5),
        "{:?}",
        mv.payload
    );
    r.input("touch-up", hit.lines[0].edges[7] + 0.5, y, 0, None);
    let up = r.take_scene_events();
    let release = up.iter().find(|e| e.event == "UP").expect("a release");
    assert_eq!(
        release.payload["index"],
        serde_json::json!(7),
        "{:?}",
        release.payload
    );
}

#[test]
fn a_release_past_the_text_carries_the_nearest_index_of_the_text_that_holds_capture() {
    let (mut r, hit) = selectable_text_host();
    let y = hit.lines[0].top + 1.0;
    r.input("touch-down", hit.lines[0].edges[1] + 0.5, y, 0, None);
    r.take_scene_events();
    r.input("touch-up", 900.0, y + 300.0, 0, None);
    let up = r.take_scene_events();
    let release = up
        .iter()
        .find(|e| e.event == "UP" && e.payload["target"] == "t")
        .expect("released on t");
    assert_eq!(
        release.payload["index"],
        serde_json::json!(11),
        "clamped to the end: {:?}",
        release.payload
    );
}

#[test]
fn a_pending_press_names_its_next_poll_and_nothing_else_does() {
    let (mut r, _) = selectable_text_host();
    assert_eq!(r.hold_due_ms(0.0), None, "control: nothing pressed");
    r.input("touch-down", 10.0, 120.0, 0, None);
    r.poll_hold(1000.0);
    assert_eq!(r.hold_due_ms(1100.0), Some(HOLD_MS - 100.0));
    r.poll_hold(1000.0 + HOLD_MS);
    assert_eq!(r.hold_due_ms(2000.0), None, "fired: not until a write");
    r.input("touch-up", 10.0, 120.0, 0, None);
    r.input("touch-down", 10.0, 120.0, 0, None);
    r.input("touch-up", 10.0, 120.0, 0, None);
    assert_eq!(r.hold_due_ms(2000.0), None, "control: a released press");
}

#[test]
fn a_long_press_on_a_hit_text_is_a_hold_with_its_index_and_a_shape_hold_has_none() {
    let (mut r, hit) = selectable_text_host();
    let y = hit.lines[0].top + 1.0;
    r.input("touch-down", hit.lines[0].edges[3] + 0.5, y, 0, None);
    r.take_scene_events();
    r.input("long-press", hit.lines[0].edges[3] + 0.5, y, 0, None);
    let held = r.take_scene_events();
    let hold = held.iter().find(|e| e.event == "HOLD").expect("a hold");
    assert_eq!(hold.payload["target"], serde_json::json!("t"));
    assert_eq!(
        hold.payload["index"],
        serde_json::json!(3),
        "{:?}",
        hold.payload
    );
    r.input("touch-up", hit.lines[0].edges[3] + 0.5, y, 0, None);
    r.take_scene_events();
    r.input("touch-down", 10.0, 120.0, 0, None);
    r.take_scene_events();
    r.input("long-press", 10.0, 120.0, 0, None);
    let shape = r.take_scene_events();
    let hold = shape
        .iter()
        .find(|e| e.event == "HOLD")
        .expect("a shape hold");
    assert!(
        hold.payload.get("index").is_none(),
        "control: a shape hold carries no index: {:?}",
        hold.payload
    );
}

#[test]
fn control_a_long_press_with_nothing_held_sends_no_hold() {
    let (mut r, _) = selectable_text_host();
    r.input("long-press", 500.0, 500.0, 0, None);
    assert!(r.take_scene_events().iter().all(|e| e.event != "HOLD"));
}

#[test]
fn a_held_press_is_recognized_as_a_long_press_once() {
    let (mut r, _) = selectable_text_host();
    r.input("touch-down", 10.0, 120.0, 0, None);
    r.take_scene_events();
    assert!(!r.poll_hold(1000.0));
    assert!(!r.poll_hold(1000.0 + HOLD_MS - 1.0));
    assert!(r.poll_hold(1000.0 + HOLD_MS));
    assert!(r.take_scene_events().iter().any(|e| e.event == "HOLD"));
    assert!(!r.poll_hold(5000.0));
}

#[test]
fn control_a_moved_released_or_two_finger_press_is_no_long_press() {
    let (mut r, _) = selectable_text_host();
    r.input("touch-down", 10.0, 120.0, 0, None);
    assert!(!r.poll_hold(0.0));
    r.input("touch-move", 10.0 + TAP_SLOP + 1.0, 120.0, 0, None);
    r.input("touch-move", 10.0, 120.0, 0, None);
    assert!(!r.poll_hold(HOLD_MS));
    r.input("touch-up", 10.0, 120.0, 0, None);
    r.input("touch-down", 10.0, 120.0, 0, None);
    assert!(!r.poll_hold(0.0));
    r.input("touch-up", 10.0, 120.0, 0, None);
    assert!(!r.poll_hold(HOLD_MS));
    r.input_pointer("touch-down", 10.0, 120.0, 0, None, 1);
    assert!(!r.poll_hold(0.0));
    r.input_pointer("touch-down", 60.0, 120.0, 0, None, 2);
    assert!(!r.poll_hold(HOLD_MS));
}

fn modifier_host() -> SceneHost {
    let mut r = SceneHost::new();
    r.set_scene(serde_json::json!({
        "type": "canvas", "mode": "2d", "projection": "free", "camera": {"zoom": 1},
        "pointerDownEvent": "DOWN", "pointerUpEvent": "UP", "pointerContextEvent": "CONTEXT",
        "drawables": [{"type": "draw-shape", "id": "b", "shape": "rect", "anchor": "top-left",
            "position": {"x": 0, "y": 0}, "width": 100, "height": 40, "fill": "#000000", "hit": true}]
    }))
    .unwrap();
    r
}

#[test]
fn a_press_carries_the_modifier_keys_the_host_reports() {
    let mut r = modifier_host();
    r.set_modifiers(true, false, false, true);
    r.input("touch-down", 10.0, 10.0, 0, None);
    let down = r.take_scene_events();
    let press = down.iter().find(|e| e.event == "DOWN").expect("a press");
    assert_eq!(press.payload["shift"], serde_json::json!(true));
    assert_eq!(press.payload["meta"], serde_json::json!(true));
    assert_eq!(press.payload["alt"], serde_json::json!(false));
    r.input("touch-up", 10.0, 10.0, 0, None);
    r.take_scene_events();
    r.set_modifiers(false, false, false, false);
    r.input("touch-down", 10.0, 10.0, 0, None);
    let plain = r.take_scene_events();
    let press = plain.iter().find(|e| e.event == "DOWN").expect("a press");
    assert_eq!(
        press.payload["shift"],
        serde_json::json!(false),
        "control: released keys report false"
    );
}

#[test]
fn a_right_button_press_is_a_context_event_on_the_region_and_never_a_press() {
    let mut r = modifier_host();
    r.input("touch-down", 10.0, 10.0, 2, None);
    let events = r.take_scene_events();
    assert!(
        events
            .iter()
            .any(|e| e.event == "CONTEXT" && e.payload["target"] == "b"),
        "{events:?}"
    );
    assert!(
        events.iter().all(|e| e.event != "DOWN"),
        "a right press is not a press: {events:?}"
    );
    r.input("touch-up", 10.0, 10.0, 2, None);
    assert!(
        r.take_scene_events().iter().all(|e| e.event != "UP"),
        "nor is its release a release"
    );
}

#[test]
fn control_a_right_press_on_the_ground_sends_no_context() {
    let mut r = modifier_host();
    r.input("touch-down", 500.0, 500.0, 2, None);
    assert!(r.take_scene_events().iter().all(|e| e.event != "CONTEXT"));
}

fn double_host(declared: bool) -> SceneHost {
    let mut r = SceneHost::new();
    let mut scene = serde_json::json!({
        "type": "canvas", "mode": "2d", "projection": "free", "camera": {"zoom": 1},
        "pointerDownEvent": "DOWN",
        "drawables": [{"type": "draw-shape", "id": "node", "shape": "rect", "anchor": "top-left",
            "position": {"x": 0, "y": 0}, "width": 100, "height": 40, "fill": "#000000", "hit": true}]
    });
    if declared {
        scene["pointerDoubleEvent"] = serde_json::json!("DOUBLE");
    }
    r.set_scene(scene).unwrap();
    r
}

#[test]
fn a_double_tap_on_a_region_is_its_declared_double_event() {
    let mut r = double_host(true);
    r.set_modifiers(true, false, false, false);
    r.input("double-tap", 10.0, 10.0, 0, None);
    let events = r.take_scene_events();
    let double = events
        .iter()
        .find(|e| e.event == "DOUBLE")
        .expect("a double on the region");
    assert_eq!(double.payload["target"], serde_json::json!("node"));
    assert_eq!(double.payload["shift"], serde_json::json!(true));
}

#[test]
fn control_a_double_tap_off_every_region_or_without_the_event_fires_nothing() {
    let mut r = double_host(true);
    r.input("double-tap", 300.0, 300.0, 0, None);
    assert!(r.take_scene_events().iter().all(|e| e.event != "DOUBLE"));
    let mut undeclared = double_host(false);
    undeclared.input("double-tap", 10.0, 10.0, 0, None);
    assert!(undeclared.take_scene_events().is_empty());
}

fn hit_text_host(hit_text: Option<&str>) -> SceneHost {
    let mut r = SceneHost::new();
    let mut drawable = serde_json::json!({"type": "draw-shape", "id": "row", "shape": "rect", "anchor": "top-left",
        "position": {"x": 0, "y": 0}, "width": 100, "height": 40, "fill": "#000000", "hit": true});
    if let Some(text) = hit_text {
        drawable["hitText"] = serde_json::json!(text);
    }
    r.set_scene(serde_json::json!({
        "type": "canvas", "mode": "2d", "projection": "free", "camera": {"zoom": 1},
        "pointerDownEvent": "DOWN",
        "drawables": [drawable]
    }))
    .unwrap();
    r
}

#[test]
fn a_press_on_a_region_that_declared_hit_text_carries_that_text() {
    let mut r = hit_text_host(Some("Learn Python for data work"));
    r.input("touch-down", 10.0, 10.0, 0, None);
    let events = r.take_scene_events();
    let down = events
        .iter()
        .find(|e| e.event == "DOWN")
        .expect("a press on the region");
    assert_eq!(
        down.payload["text"],
        serde_json::json!("Learn Python for data work")
    );
}

#[test]
fn control_a_press_on_a_region_without_hit_text_carries_no_text() {
    let mut r = hit_text_host(None);
    r.input("touch-down", 10.0, 10.0, 0, None);
    let events = r.take_scene_events();
    let down = events
        .iter()
        .find(|e| e.event == "DOWN")
        .expect("a press on the region");
    assert!(down.payload.get("text").is_none());
}

#[test]
fn a_kept_frame_draws_as_a_fresh_frame_across_clocks_and_a_new_scene() {
    let mut host = SceneHost::new();
    host.set_scene(pulse_scene()).unwrap();
    let drawn = |host: &SceneHost| {
        serde_json::to_value(host.with_frame_packet(|p| p.clone()).unwrap()).unwrap()
    };
    let fresh = |host: &SceneHost| serde_json::to_value(host.frame_packet().unwrap()).unwrap();
    let mut seen = Vec::new();
    for t in [0.0, 300.0, 900.0, 1700.0, 4100.0, 250.0] {
        host.set_clock(t);
        assert_eq!(drawn(&host), fresh(&host), "at {t} ms");
        seen.push(drawn(&host));
    }
    assert_ne!(
        seen[0], seen[2],
        "control: the kept frame moves with the clock"
    );
    host.set_scene(serde_json::json!({
        "type": "canvas", "mode": "2d", "projection": "free", "scale": 1,
        "drawables": [{"type": "draw-shape", "shape": "rect", "id": "a", "anchor": "top-left",
            "position": {"x": 5, "y": 5}, "width": 10, "height": 10, "fill": "#ff0000",
            "animation": {"startMs": 5000, "durationMs": 1000, "loop": true,
                "keyframes": [{"at": 0, "opacity": 1}, {"at": 1, "opacity": 0.25}]}}]
    }))
    .unwrap();
    host.input("touch-move", 7.0, 8.0, 0, None);
    for epoch in [5100.0, 5600.0, 7300.0] {
        host.set_epoch_clock(epoch);
        assert_eq!(drawn(&host), fresh(&host), "a new scene, at epoch {epoch}");
    }
    assert_ne!(
        drawn(&host),
        seen[seen.len() - 1],
        "control: the new scene is drawn, not the kept one"
    );
    host.set_scene(serde_json::json!({
        "type": "canvas", "mode": "2d", "projection": "free", "scale": 1,
        "drawables": [{"type": "draw-text", "text": "hi", "color": "#000000", "font": "12px sans-serif",
            "position": {"x": 5, "y": 5},
            "animation": {"startMs": 5000, "durationMs": 1000, "loop": false,
                "keyframes": [{"at": 0, "opacity": 1}, {"at": 1, "opacity": 0.25}]}},
            {"type": "draw-shape", "shape": "rect", "id": "b", "anchor": "top-left",
            "position": {"x": 20, "y": 5}, "width": 10, "height": 10, "fill": "#00ff00"}]
    }))
    .unwrap();
    for epoch in [5200.0, 5700.0, 6500.0, 8000.0, 9000.0] {
        host.set_epoch_clock(epoch);
        assert_eq!(
            drawn(&host),
            fresh(&host),
            "a timed scene, at epoch {epoch}"
        );
    }
    let mut page = SceneHost::new();
    page.set_viewport(200, 100);
    page.set_scene(serde_json::json!({
        "type": "canvas", "mode": "2d", "projection": "free", "scale": 1, "scroll": {"height": 2000},
        "drawables": [
            {"type": "draw-shape", "shape": "rect", "id": "near", "anchor": "top-left",
             "position": {"x": 5, "y": 5}, "width": 10, "height": 10, "fill": "#ff0000"},
            {"type": "draw-shape", "shape": "rect", "id": "far", "anchor": "top-left",
             "position": {"x": 5, "y": 1500}, "width": 10, "height": 10, "fill": "#0000ff"}]
    }))
    .unwrap();
    for _ in 0..2 {
        assert_eq!(
            drawn(&page),
            fresh(&page),
            "a page that scrolls keeps the commands near its view"
        );
    }
    assert!(
        page.frame_packet().unwrap().draw_commands.len()
            < page.whole_frame_packet().unwrap().draw_commands.len(),
        "control: the far command is cut"
    );
}

fn chunk_in_view(view_x: f64) -> serde_json::Value {
    chunk_in_view_filled(view_x, "#ff0000")
}

fn chunk_in_view_filled(view_x: f64, fill: &str) -> serde_json::Value {
    serde_json::json!({
        "type": "canvas", "mode": "2d", "projection": "free", "camera": {"zoom": 1},
        "origins": {"view": {"x": view_x, "y": 50, "scale": 1}},
        "drawables": [{"type": "draw-group", "id": "in:chunk", "origin": "view", "position": {"x": 0, "y": 0}, "items": [
            {"type": "draw-group", "id": "chunk:t", "position": {"x": 0, "y": 0}, "target": {"id": "chunk", "width": 40, "height": 40},
             "items": [{"type": "draw-shape", "id": "tile", "shape": "rect", "anchor": "top-left",
                "position": {"x": 4, "y": 4}, "width": 10, "height": 10, "fill": fill}]},
            {"type": "draw-sprite", "id": "chunk:s", "texture": "target:chunk", "anchor": "top-left",
             "position": {"x": 0, "y": 0}, "width": 40, "height": 40}]}]
    })
}

fn target_and_sprite(host: &SceneHost) -> (serde_json::Value, serde_json::Value) {
    let drawn = serde_json::to_value(host.with_frame_packet(|p| p.clone()).unwrap()).unwrap();
    let commands = drawn["draw_commands"].as_array().unwrap().clone();
    let target = commands
        .iter()
        .find(|c| c["kind"] == "Target")
        .cloned()
        .unwrap();
    let sprite = commands
        .iter()
        .find(|c| c["kind"] == "Sprite")
        .cloned()
        .unwrap();
    (target, sprite)
}

#[test]
fn a_target_in_a_camera_origin_keeps_its_contents_while_the_camera_pans_and_only_its_sprite_moves()
{
    let _assets = hold_assets();
    let mut host = SceneHost::new();
    host.set_scene(chunk_in_view(100.0)).unwrap();
    let (before, sprite_before) = target_and_sprite(&host);
    host.set_scene(chunk_in_view(160.0)).unwrap();
    let (after, sprite_after) = target_and_sprite(&host);
    assert_eq!(
        before, after,
        "a pan leaves the target's contents, and so its content hash, as they were"
    );
    assert_ne!(
        sprite_before, sprite_after,
        "control: the sprite that composites the target moves with the camera"
    );
    assert!(
        before["content"].is_u64(),
        "the walk keys the target's contents once: {before}"
    );
    host.set_scene(chunk_in_view_filled(160.0, "#00ff00"))
        .unwrap();
    let (recoloured, _) = target_and_sprite(&host);
    assert_ne!(
        before["content"], recoloured["content"],
        "control: other contents, another key"
    );
}

#[test]
fn a_scene_put_into_a_target_drops_that_target_content_key_and_the_keys_around_it() {
    let mut host = SceneHost::new();
    host.set_viewport(800, 600);
    host.set_scene(board_3d()).unwrap();
    let scene = host
        .frame_packet()
        .unwrap()
        .draw_commands
        .iter()
        .find_map(|c| match c {
            packet::DrawCommand::Scene3D { scene } => Some(scene.as_ref().clone()),
            _ => None,
        })
        .unwrap();
    let keyed = |id: &str, commands: Vec<packet::DrawCommand>| packet::DrawCommand::Target {
        id: id.into(),
        width: 8,
        height: 8,
        live: false,
        commands: commands.into(),
        content: Some(7),
    };
    let mut commands = vec![
        keyed("outer", vec![keyed("inner", Vec::new())]),
        keyed("other", Vec::new()),
    ];
    assert!(frame::replace_target_scene(&mut commands, "inner", scene));
    let key = |c: &packet::DrawCommand| match c {
        packet::DrawCommand::Target {
            content, commands, ..
        } => (*content, commands.first().cloned()),
        _ => panic!("a target"),
    };
    let (outer, inner) = key(&commands[0]);
    assert_eq!(outer, None, "a target holding the replaced one changed too");
    assert_eq!(
        key(&inner.unwrap()).0,
        None,
        "the replaced target's children are new"
    );
    assert_eq!(
        key(&commands[1]).0,
        Some(7),
        "control: a target elsewhere keeps its key"
    );
}

const ASSET_PNG: &str = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg==";
const ASSET_BROKEN: &str = "data:image/png;base64,!!!";

fn asset_sprite(id: &str, url: &str) -> serde_json::Value {
    serde_json::json!({"type": "draw-sprite", "id": id, "anchor": "top-left", "position": {"x": 0, "y": 0},
        "width": 10, "height": 10, "asset": {"url": url}})
}

#[test]
fn a_declared_assets_event_reports_the_images_the_scene_asks_for_once_and_on_change() {
    let _assets = hold_assets();
    let mut r = host_with(serde_json::json!({"assetsEvent": "ASSETS",
        "drawables": [asset_sprite("a", ASSET_PNG), asset_sprite("b", ASSET_BROKEN)]}));
    let sent = r.take_scene_events();
    let assets: Vec<_> = sent.iter().filter(|e| e.event == "ASSETS").collect();
    assert_eq!(assets.len(), 1, "one report: {sent:?}");
    assert_eq!(
        assets[0].payload,
        serde_json::json!({"total": 2, "ready": 1, "failed": 1, "pending": 0})
    );
    let node = r.scene().unwrap();
    r.set_scene(node.clone()).unwrap();
    assert!(
        !events(&mut r).contains(&"ASSETS".to_string()),
        "the same counts: nothing"
    );
    let mut one = node;
    one["drawables"] = serde_json::json!([asset_sprite("a", ASSET_PNG)]);
    r.set_scene(one).unwrap();
    assert_eq!(
        r.take_scene_events()
            .into_iter()
            .find(|e| e.event == "ASSETS")
            .map(|e| e.payload),
        Some(serde_json::json!({"total": 1, "ready": 1, "failed": 0, "pending": 0})),
        "a removed image leaves the count"
    );
}

#[test]
fn an_unchanged_drawable_replayed_from_the_cache_still_counts_its_image() {
    let _assets = hold_assets();
    let mut r = host_with(serde_json::json!({"assetsEvent": "ASSETS",
        "drawables": [asset_sprite("a", ASSET_PNG), asset_sprite("b", ASSET_BROKEN)]}));
    let mut node = r.scene().unwrap();
    r.set_scene(node.clone()).unwrap();
    r.take_scene_events();
    node["drawables"][1] = asset_sprite("b", ASSET_PNG);
    r.set_scene(node).unwrap();
    assert!(
        r.memory.drawables.reused >= 1,
        "`a` was replayed, not walked"
    );
    assert_eq!(
        r.take_scene_events()
            .into_iter()
            .find(|e| e.event == "ASSETS")
            .map(|e| e.payload),
        Some(serde_json::json!({"total": 1, "ready": 1, "failed": 0, "pending": 0})),
        "`a` is replayed, `b` now names the same image: one image, ready"
    );
}

#[test]
fn control_a_scene_without_an_assets_event_reports_no_images() {
    let _assets = hold_assets();
    let mut r = host_with(serde_json::json!({"drawables": [asset_sprite("a", ASSET_PNG)]}));
    assert!(!events(&mut r).contains(&"ASSETS".to_string()));
}

#[test]
fn a_wall_clock_epoch_steps_a_sheet_sprite_in_the_host() {
    let _assets = hold_assets();
    let Ok(mut canvas) = Canvas::new_headless() else {
        return;
    };
    canvas.set_motion(true);
    canvas.set_viewport(32, 32);
    canvas
        .set_scene(serde_json::json!({
            "type": "canvas", "mode": "2d", "projection": "free", "scale": 1.0,
            "backgroundColor": "#00000000",
            "drawables": [{
                "type": "draw-sprite", "id": "s", "position": {"x": 0, "y": 0}, "width": 16, "height": 16,
                "asset": {"url": ASSET_PNG}, "frame": {"x": 0, "y": 0, "w": 16, "h": 16},
                "animation": {"startMs": 0, "durationMs": 1000, "loop": true,
                    "keyframes": [
                        {"at": 0, "frame": {"x": 0, "y": 0, "w": 16, "h": 16}},
                        {"at": 0.5, "frame": {"x": 16, "y": 0, "w": 16, "h": 16}},
                        {"at": 1, "frame": {"x": 16, "y": 0, "w": 16, "h": 16}}
                    ]}
            }]
        }))
        .unwrap();
    canvas.settle_assets(std::time::Duration::from_secs(2));
    let src_x = |canvas: &mut Canvas, epoch: f64| {
        canvas.set_epoch_clock(epoch);
        let packet = canvas.frame_packet().unwrap();
        let x = packet
            .draw_commands
            .iter()
            .find_map(|command| match command {
                DrawCommand::Sprite { src, .. } => Some(src.x),
                _ => None,
            });
        (x, canvas.wants_frames())
    };
    assert_eq!(src_x(&mut canvas, 1_797_000_000_300.0), (Some(0.0), true));
    assert_eq!(src_x(&mut canvas, 1_797_000_000_600.0), (Some(16.0), true));
}

fn sprite_src_x(commands: &[DrawCommand]) -> Option<f32> {
    use DrawCommand::*;
    for command in commands {
        match command {
            Sprite { src, .. } => return Some(src.x),
            Target { commands, .. } => {
                if let Some(x) = sprite_src_x(commands) {
                    return Some(x);
                }
            }
            ClipGroup { commands, .. }
            | AdditiveGroup { commands }
            | Faded { commands, .. }
            | Shadow { commands, .. } => {
                if let Some(x) = sprite_src_x(commands) {
                    return Some(x);
                }
            }
            _ => {}
        }
    }
    None
}

#[test]
fn a_kept_scene_plays_a_sheet_sprite_animation() {
    let _assets = hold_assets();
    use orbital_core_base::value::Value as K;
    let Ok(mut canvas) = Canvas::new_headless() else {
        return;
    };
    canvas.set_motion(true);
    canvas.set_viewport(32, 32);
    let node = serde_json::json!({
        "type": "canvas", "mode": "2d", "projection": "free", "scale": 1.0,
        "backgroundColor": "#00000000", "origins": {"card": {"x": 50, "y": 50, "clip": {"x": 0, "y": 0, "width": 32, "height": 32}}},
        "drawables": [{"type": "draw-group", "position": {"x": 0, "y": 0}, "origin": "card", "animation": {"startMs": 0, "durationMs": 1000000, "loop": true, "keyframes": [{"at": 0, "opacity": 1}, {"at": 1, "opacity": 0.5}]}, "items": [{
            "type": "draw-sprite", "id": "s", "position": {"x": 0, "y": 0}, "width": 16, "height": 16,
            "asset": {"url": ASSET_PNG}, "frame": {"x": 0, "y": 0, "w": 16, "h": 16},
            "animation": {"startMs": 0, "durationMs": 1000, "loop": true,
                "keyframes": [
                    {"at": 0, "frame": {"x": 0, "y": 0, "w": 16, "h": 16}},
                    {"at": 0.5, "frame": {"x": 16, "y": 0, "w": 16, "h": 16}},
                    {"at": 1, "frame": {"x": 16, "y": 0, "w": 16, "h": 16}}
                ]}
        }]}]
    });
    let props: K = orbital_core_base::json_value::from_json_value(&node).unwrap();
    let list = match &props {
        K::Object(p) => p.get("drawables").cloned().unwrap(),
        _ => unreachable!(),
    };
    let mut frame = node.clone();
    frame.as_object_mut().unwrap().remove("drawables");
    canvas.set_scene_kept(&frame.to_string(), &list).unwrap();
    canvas.settle_assets(std::time::Duration::from_secs(2));
    canvas.set_scene_kept(&frame.to_string(), &list).unwrap();
    canvas.settle_assets(std::time::Duration::from_secs(2));
    let src_x = |canvas: &mut Canvas, epoch: f64| {
        canvas.set_epoch_clock(epoch);
        let packet = canvas.frame_packet().unwrap();
        sprite_src_x(&packet.draw_commands)
    };
    assert_eq!(src_x(&mut canvas, 1_797_000_000_300.0), Some(0.0));
    assert_eq!(src_x(&mut canvas, 1_797_000_000_600.0), Some(16.0));
    let presented = |canvas: &mut Canvas, epoch: f64| {
        canvas.set_epoch_clock(epoch);
        canvas
            .with_frame_packet(|packet| sprite_src_x(&packet.draw_commands))
            .flatten()
    };
    assert_eq!(presented(&mut canvas, 1_797_000_000_300.0), Some(0.0));
    assert_eq!(presented(&mut canvas, 1_797_000_000_600.0), Some(16.0));
}

#[test]
fn a_lone_sprite_epoch_animation_plays_through_the_host_frame() {
    let _assets = hold_assets();
    let Ok(mut canvas) = Canvas::new_headless() else {
        return;
    };
    canvas.set_motion(true);
    canvas.set_viewport(32, 32);
    canvas
        .set_scene(serde_json::json!({
            "type": "canvas", "mode": "2d", "projection": "free", "scale": 1.0,
            "backgroundColor": "#00000000",
            "drawables": [{
                "type": "draw-sprite", "id": "s", "position": {"x": 0, "y": 0}, "width": 16, "height": 16,
                "asset": {"url": ASSET_PNG}, "frame": {"x": 0, "y": 0, "w": 16, "h": 16},
                "animation": {"startMs": 0, "durationMs": 1000, "loop": true,
                    "keyframes": [
                        {"at": 0, "frame": {"x": 0, "y": 0, "w": 16, "h": 16}},
                        {"at": 0.5, "frame": {"x": 16, "y": 0, "w": 16, "h": 16}},
                        {"at": 1, "frame": {"x": 16, "y": 0, "w": 16, "h": 16}}
                    ]}
            }]
        }))
        .unwrap();
    canvas.settle_assets(std::time::Duration::from_secs(2));
    let shown = |canvas: &mut Canvas, epoch: f64| {
        canvas.set_epoch_clock(epoch);
        canvas
            .with_frame_packet(|packet| sprite_src_x(&packet.draw_commands))
            .flatten()
    };
    canvas.set_epoch_clock(1_797_000_000_300.0);
    assert!(canvas.wants_frames());
    assert_eq!(shown(&mut canvas, 1_797_000_000_300.0), Some(0.0));
    assert_eq!(shown(&mut canvas, 1_797_000_000_600.0), Some(16.0));
}

#[test]
fn a_clipped_sheet_sprite_animation_survives_the_scroll_frames_view_cut() {
    let _assets = hold_assets();
    let Ok(mut canvas) = Canvas::new_headless() else {
        return;
    };
    canvas.set_motion(true);
    canvas.set_viewport(32, 32);
    canvas
        .set_scene(serde_json::json!({
            "type": "canvas", "mode": "2d", "projection": "free", "scale": 1.0,
            "backgroundColor": "#00000000",
            "scroll": {"height": 600},
            "origins": {"card": {"x": 0, "y": 0, "scale": 1, "clip": {"x": 0, "y": 0, "width": 32, "height": 32}}},
            "drawables": [{
                "type": "draw-group", "id": "card", "position": {"x": 0, "y": 0}, "origin": "card",
                "items": [
                    {"type": "draw-shape", "shape": "rect", "position": {"x": 0, "y": 0}, "width": 2, "height": 2, "fill": "#111111"},
                    {"type": "draw-shape", "shape": "rect", "position": {"x": 2, "y": 0}, "width": 2, "height": 2, "fill": "#222222"},
                    {"type": "draw-shape", "shape": "rect", "position": {"x": 4, "y": 0}, "width": 2, "height": 2, "fill": "#333333"},
                    {"type": "draw-shape", "shape": "rect", "position": {"x": 6, "y": 0}, "width": 2, "height": 2, "fill": "#444444"},
                    {"type": "draw-sprite", "id": "s", "position": {"x": 0, "y": 0}, "width": 16, "height": 16,
                        "asset": {"url": ASSET_PNG}, "frame": {"x": 0, "y": 0, "w": 16, "h": 16},
                        "animation": {"startMs": 0, "durationMs": 1000, "loop": true,
                            "keyframes": [
                                {"at": 0, "frame": {"x": 0, "y": 0, "w": 16, "h": 16}},
                                {"at": 0.5, "frame": {"x": 16, "y": 0, "w": 16, "h": 16}},
                                {"at": 1, "frame": {"x": 16, "y": 0, "w": 16, "h": 16}}
                            ]}
                    }
                ]
            }]
        }))
        .unwrap();
    canvas.settle_assets(std::time::Duration::from_secs(2));
    let shown = |canvas: &mut Canvas, epoch: f64| {
        canvas.set_epoch_clock(epoch);
        canvas
            .with_frame_packet(|packet| sprite_src_x(&packet.draw_commands))
            .flatten()
    };
    assert_eq!(shown(&mut canvas, 1_797_000_000_300.0), Some(0.0));
    assert_eq!(shown(&mut canvas, 1_797_000_000_600.0), Some(16.0));
}

/// A 3D model playing a named clip, filmed through the host's own frame loop: the frames a browser draws differ.
/// `ORB_FILM_GLB` films that model instead of the fixture rig, `ORB_FILM_CLIP` its clip, and `ORB_FILM_DIR` keeps
/// each frame there as raw RGBA.
#[test]
fn a_model_playing_a_clip_films_moving_frames_through_the_host() {
    use orbital_canvas_paint::scene3d::gltf::fixtures::{rig, rig_material};
    let _assets = hold_assets();
    let (url, bytes) = match std::env::var("ORB_FILM_GLB") {
        Ok(path) => (
            "film://model.glb",
            std::fs::read(path).expect("ORB_FILM_GLB"),
        ),
        Err(_) => ("test://host/film-rig.glb", rig(rig_material())),
    };
    orbital_canvas_paint::asset::register_asset(url, bytes.into(), Some("model/gltf-binary"));
    let clip = std::env::var("ORB_FILM_CLIP").unwrap_or_else(|_| "walk".to_string());
    let Ok(mut host) = Canvas::new_headless() else {
        return;
    };
    host.set_motion(true);
    host.set_scene(serde_json::json!({
        "type": "canvas", "projection": "free", "scale": 1.0, "width": 240, "height": 240,
        "backgroundColor": "#dde3ea",
        "drawables": [{"type": "draw-scene3d", "id": "stage",
            "position": {"x": 0, "y": 0}, "width": 240, "height": 240,
            "scene": {"drawables": [{"type": "draw-sprite", "id": "guard",
                "position": {"x": 0, "y": 0}, "width": 4,
                "asset": {"url": url, "role": "unit", "category": "character", "dimension": "3d"},
                "animation": clip}]}}]
    }))
    .unwrap();
    let epoch: f64 = std::env::var("ORB_FILM_EPOCH")
        .ok()
        .and_then(|e| e.parse().ok())
        .unwrap_or(1_797_613_000_000.0);
    host.set_epoch_clock(epoch);
    assert!(
        host.wants_frames(),
        "a model playing a clip keeps the host drawing"
    );
    let dir = std::env::var("ORB_FILM_DIR").ok();
    let mut frames = Vec::new();
    for i in 0..24 {
        host.set_epoch_clock(epoch + f64::from(i) * 1000.0 / 24.0);
        let packet = host.frame_packet().expect("frame");
        if let Some(dir) = &dir {
            let Ok(rgba) = host.render_packet_to_rgba(&packet) else {
                return;
            };
            std::fs::write(format!("{dir}/frame-{i:02}.rgba"), &rgba).unwrap();
        }
        frames.push(format!("{:?}", packet.draw_commands));
    }
    assert!(
        frames[0] != frames[8] && frames[8] != frames[16] && frames[0] != frames[16],
        "the clip draws a new pose every third of a second"
    );
}

/// The shipped fantasy-town guard (SkinTokens rig, retargeted clips) played through the host at a browser clock:
/// every clip draws a new pose on every frame of a 24 fps second.
#[test]
fn the_rigged_guard_plays_every_clip_a_new_pose_each_frame() {
    let _assets = hold_assets();
    let url = "test://host/guard-st-animated.glb";
    let bytes = include_bytes!("../../tests/fixtures/guard-st-animated.glb");
    orbital_canvas_paint::asset::register_asset(
        url,
        bytes.to_vec().into(),
        Some("model/gltf-binary"),
    );
    let model = orbital_canvas_paint::scene3d::gltf::Model::from_glb(bytes, url).unwrap();
    let names: Vec<&str> = model.clips.iter().map(|c| c.name.as_str()).collect();
    assert_eq!(
        names,
        ["idle", "walk", "run", "attack", "hit", "death", "jump"]
    );
    for clip in &model.clips {
        // a browser clock, at the start of the clip's own loop: its held ending (death lies still) is not a frame
        let period = f64::from(clip.duration) * 1000.0;
        let epoch = (1_797_613_000_000.0 / period).floor() * period + 1.0;
        let clip = clip.name.as_str();
        let Ok(mut host) = Canvas::new_headless() else {
            return;
        };
        host.set_motion(true);
        host.set_scene(serde_json::json!({
            "type": "canvas", "projection": "free", "scale": 1.0, "width": 240, "height": 240,
            "drawables": [{"type": "draw-scene3d", "id": "stage",
                "position": {"x": 0, "y": 0}, "width": 240, "height": 240,
                "scene": {"drawables": [{"type": "draw-sprite", "id": "guard",
                    "position": {"x": 0, "y": 0}, "width": 4,
                    "asset": {"url": url, "role": "unit", "category": "character", "dimension": "3d"},
                    "animation": clip}]}}]
        }))
        .unwrap();
        host.set_epoch_clock(epoch);
        assert!(
            host.wants_frames(),
            "{clip}: a playing clip keeps the host drawing"
        );
        let frames: Vec<String> = (0..24)
            .map(|i| {
                host.set_epoch_clock(epoch + f64::from(i) * 1000.0 / 24.0);
                format!("{:?}", host.frame_packet().expect("frame").draw_commands)
            })
            .collect();
        let still: Vec<usize> = (1..24).filter(|&i| frames[i] == frames[i - 1]).collect();
        assert!(
            still.is_empty(),
            "{clip}: frames {still:?} repeat the pose before them"
        );
    }
}

const SHADE_FILL: &str =
    "fn shade(px: Pixel) -> vec4<f32> { return vec4<f32>(0.2, 0.4, 0.1, 1.0); }";

fn terrain_fx_scene(material: Option<bool>, with_fx: bool, start: i64) -> String {
    let origins = serde_json::json!({
        "page": {"x": 0, "y": 0, "scale": 1, "origin": ""},
        "stage": {"x": 0, "y": 0, "scale": 1, "origin": "page"},
        "board:space": {"x": 640, "y": 136.1, "scale": 111.1, "origin": "stage", "clip": {"x": 0, "y": 0, "width": 1280, "height": 600}}
    });
    let mut items = vec![
        serde_json::json!({"type": "draw-group", "id": "terrain:cells", "position": {"x": 0, "y": 0}, "target": {"id": "terrain:cells", "width": 8, "height": 8},
        "items": [{"type": "draw-shape", "id": "terrain:cell", "shape": "rect", "anchor": "top-left", "position": {"x": 0, "y": 0}, "width": 8, "height": 8, "fill": "#8a6a2c"}]}),
    ];
    if let Some(live) = material {
        items.push(serde_json::json!({"type": "draw-shape", "id": "terrain:0:0:0", "shape": "rect", "anchor": "top-left", "position": {"x": -4.4, "y": -0.275, "z": 4},
            "width": 8.8, "height": 4.4, "fill": "#000000",
            "material": {"live": live, "params": [], "targets": ["terrain:cells"], "wgsl": SHADE_FILL, "wrap": "repeat", "fps": 12}}));
    }
    let terrain = serde_json::json!({"type": "draw-group", "id": "rasm:in:terrain", "position": {"x": 0, "y": 0, "z": 4}, "origin": "board:space", "items": items});
    let mut drawables = vec![terrain];
    if with_fx {
        drawables.push(serde_json::json!({"type": "draw-group", "id": "rasm:in:fx", "position": {"x": 0, "y": 0, "z": 7}, "origin": "board:space", "items": [
            {"type": "draw-emitter", "id": "fx:7:1", "position": {"x": 1.1, "y": 1.1, "z": 7}, "burst": 10, "gravity": 0, "lifetime": 0.45,
                "rate": 0, "seed": 8, "speed": [1.2, 2.4], "spread": [0, 6.2832], "startMs": start,
                "over": {"opacity": [1, 1, 0], "scale": [1, 0.4]}, "ease": "out", "align": true, "stretch": 0.4,
                "template": [{"type": "draw-shape", "id": "fx:7:1:dot", "shape": "ellipse", "anchor": "center",
                    "position": {"x": 0, "y": 0, "z": 7}, "radiusX": 0.3, "radiusY": 0.03, "fill": "#ff8a2b", "blendMode": "lighter"}]}]}));
    }
    serde_json::json!({"type": "canvas", "mode": "2d", "projection": "free", "scale": 1.0, "origins": origins, "drawables": drawables}).to_string()
}

fn second_frame_len(material: Option<bool>, with_fx: bool) -> usize {
    let _assets = hold_assets();
    let start = 1_797_810_746_322_i64;
    let mut r = SceneHost::new();
    r.set_scene_text(&terrain_fx_scene(material, with_fx, start))
        .unwrap();
    r.set_epoch_clock(start as f64 - 5000.0);
    r.frame_packet().expect("frame 1");
    r.set_epoch_clock(start as f64 + 100.0);
    serde_json::to_string(&r.frame_packet().expect("frame 2").draw_commands)
        .unwrap()
        .len()
}

#[test]
fn fx_after_a_live_material_with_a_target_in_one_origin_still_draws() {
    for (name, material) in [
        ("live material", Some(true)),
        ("control: no material", None),
        ("control: static material", Some(false)),
    ] {
        let with = second_frame_len(material, true);
        let without = second_frame_len(material, false);
        assert!(
            with > without,
            "{name}: frame 2 holds the particles: {with} commands text with fx, {without} without"
        );
    }
}

#[test]
fn fx_after_a_live_material_with_a_target_paints_on_the_kept_frame_path_too() {
    let _assets = hold_assets();
    let start = 1_797_810_746_322_i64;
    let len = |fx: bool| {
        let mut r = SceneHost::new();
        r.set_scene_text(&terrain_fx_scene(Some(true), fx, start))
            .unwrap();
        r.set_epoch_clock(start as f64 - 5000.0);
        r.with_frame_packet(|_| ()).expect("frame 1");
        r.set_epoch_clock(start as f64 + 100.0);
        r.with_frame_packet(|p| serde_json::to_string(&p.draw_commands).unwrap().len())
            .expect("frame 2")
    };
    assert!(
        len(true) > len(false),
        "the kept frame path shows the particles"
    );
}

#[test]
fn a_held_material_scene_maps_its_emitters_at_the_frame_epoch() {
    const SHADE: &str = "fn shade(px: Pixel) -> vec4<f32> { return px.color * 0.25; }";
    let quoted = serde_json::to_string(SHADE).unwrap();
    let start = 1_700_000_000_000u64;
    let scene = |wgsl: &str, with_emitter: bool| {
        let emitter = r##"{"type":"draw-emitter","id":"fx:1","position":{"x":1,"y":1,"z":7},"burst":10,"gravity":0,"lifetime":0.45,"over":{"opacity":[1,1,0],"scale":[1,0.4]},"rate":0,"seed":8,"speed":[1.2,2.4],"spread":[0,6.2832],"startMs":START,"template":[{"type":"draw-shape","id":"fx:1:dot","shape":"ellipse","anchor":"center","position":{"x":0,"y":0},"radiusX":0.3,"radiusY":0.03,"fill":"#ff8a2b"}]}"##.replace("START", &start.to_string());
        let shape = format!(
            r##"{{"type":"draw-shape","id":"m","shape":"rect","anchor":"top-left","position":{{"x":0,"y":0}},"width":10,"height":10,"fill":"#00000000","material":{{"wgsl":{wgsl},"params":[],"live":false}}}}"##
        );
        let items = if with_emitter {
            format!("{shape},{emitter}")
        } else {
            shape
        };
        format!(
            r#"{{"type":"canvas","mode":"2d","projection":"free","scale":1.0,"drawables":[{items}]}}"#
        )
    };
    let commands = |r: &SceneHost| {
        serde_json::to_string(&r.frame_packet().expect("a frame").draw_commands)
            .unwrap()
            .len()
    };
    let at = start as f64 + 100.0;

    let mut inline = SceneHost::new();
    inline.set_scene_text(&scene(&quoted, true)).unwrap();
    inline.set_epoch_clock(at);
    let mut bare = SceneHost::new();
    bare.set_scene_text(&scene(&quoted, false)).unwrap();
    bare.set_epoch_clock(at);
    assert!(
        commands(&inline) > commands(&bare),
        "control: inline WGSL paints the particles at startMs + 100 ms"
    );

    let mut held = SceneHost::new();
    held.set_scene_text(&scene(&format!(r#"{{"$held":7,"value":{quoted}}}"#), true))
        .unwrap();
    held.set_epoch_clock(at);
    assert_eq!(
        commands(&held),
        commands(&inline),
        "a held material scene paints the particles as the inline one does"
    );
}

/// One page 3D scene that a material plays on the clock, its camera at `x` and gliding, its walker at `walker` and
/// gliding too; `live` false takes the clock out of the material.
fn gliding_scene(x: f64, walker: f64, live: bool) -> serde_json::Value {
    let wgsl = if live {
        "fn shade(px: Pixel) -> vec4<f32> { return vec4<f32>(fract(px.time), 0.0, 0.0, 1.0); }"
    } else {
        "fn shade(px: Pixel) -> vec4<f32> { return vec4<f32>(1.0, 0.0, 0.0, 1.0); }"
    };
    serde_json::json!({"type": "canvas", "mode": "2d", "projection": "free", "drawables": [
        {"type": "draw-scene3d", "id": "field", "position": {"x": 0, "y": 0}, "width": 400, "height": 300, "hit": true, "scene": {
            "pixelsPerUnit": 1,
            "glide": {"ms": 200, "ids": ["walker"], "camera": true},
            "camera": {"mode": "perspective", "pos": {"x": x, "y": 2.0, "z": 12.0}, "target": {"x": x, "y": 0.5, "z": 0.0}},
            "drawables": [
                {"type": "draw-mesh", "id": "sand", "shape": "box", "position": {"x": 0, "y": 0}, "material": {"kind": "shader", "wgsl": wgsl}},
                {"type": "draw-mesh", "id": "walker", "shape": "box", "position": {"x": walker, "y": 1}}]}}]})
}

fn glide_host(live: bool) -> SceneHost {
    let mut r = SceneHost::new();
    r.set_surface(400, 300, 1.0).unwrap();
    r.set_scene(gliding_scene(0.0, 3.0, live)).unwrap();
    tick(&mut r, 0.0);
    r
}

fn tick(r: &mut SceneHost, ms: f64) {
    r.set_clock(ms);
    r.set_epoch_clock(1_000_000.0 + ms);
}

fn drawn_scene(r: &SceneHost) -> orbital_canvas_base::scene3d::Scene3D {
    let packet = r.frame_packet().unwrap();
    packet
        .draw_commands
        .iter()
        .find_map(|c| match c {
            DrawCommand::Target { commands, .. } => commands.iter().find_map(|c| match c {
                DrawCommand::Scene3D { scene } => Some(scene.as_ref().clone()),
                _ => None,
            }),
            _ => None,
        })
        .expect("the page draws its scene")
}

#[test]
fn a_gliding_camera_alone_moves_what_is_drawn_and_picked_without_mapping_the_page_again() {
    let _assets = hold_assets();
    let mut r = glide_host(true);
    let first = drawn_scene(&r).camera;
    r.set_scene(gliding_scene(4.0, 3.0, true)).unwrap();
    assert_eq!(
        drawn_scene(&r).camera,
        first,
        "the glide starts where the camera is shown"
    );
    let mapped = r.packet_generation;
    tick(&mut r, 100.0);
    let half = drawn_scene(&r);
    assert!(
        (half.camera.eye[0] - first.eye[0] - 2.0).abs() < 1e-4,
        "half way: {:?}",
        half.camera
    );
    assert!((half.camera.target[0] - first.target[0] - 2.0).abs() < 1e-4);
    assert_eq!(
        half.meshes.len(),
        2,
        "the scene around the camera is still drawn"
    );
    let picked = |r: &SceneHost| {
        let region = r
            .pointer_regions
            .iter()
            .find(|region| region.id == "field")
            .expect("the scene takes a hit");
        super::pointer::scene_pick(region, 200.0, 290.0)
            .unwrap()
            .ground
            .unwrap()[0]
    };
    let ground = picked(&r);
    assert!(
        (ground - 2.0).abs() < 1e-3,
        "a pick reads the camera on screen: {ground}"
    );
    assert_eq!(
        r.packet_generation, mapped,
        "a camera on its way maps nothing"
    );
    tick(&mut r, 250.0);
    assert!(
        (drawn_scene(&r).camera.eye[0] - first.eye[0] - 4.0).abs() < 1e-4,
        "it arrives"
    );
    assert_eq!(
        r.packet_generation,
        mapped + 1,
        "at rest the page is mapped once more"
    );
    assert!((picked(&r) - 4.0).abs() < 1e-3);
}

#[test]
fn control_a_glide_of_more_than_a_live_scenes_camera_maps_the_page() {
    let _assets = hold_assets();
    // a figure moves with the camera
    let mut r = glide_host(true);
    let (eye, walker) = (
        drawn_scene(&r).camera.eye[0],
        drawn_scene(&r).meshes[1].transform[12],
    );
    r.set_scene(gliding_scene(4.0, 5.0, true)).unwrap();
    let mapped = r.packet_generation;
    tick(&mut r, 100.0);
    assert!((drawn_scene(&r).camera.eye[0] - eye - 2.0).abs() < 1e-4);
    assert!((drawn_scene(&r).meshes[1].transform[12] - walker - 1.0).abs() < 1e-4);
    assert_eq!(r.packet_generation, mapped + 1);
    // a scene no frame maps by itself
    let mut still = glide_host(false);
    let eye = drawn_scene(&still).camera.eye[0];
    still.set_scene(gliding_scene(4.0, 3.0, false)).unwrap();
    assert!((drawn_scene(&still).camera.eye[0] - eye).abs() < 1e-4);
    tick(&mut still, 100.0);
    assert!((drawn_scene(&still).camera.eye[0] - eye - 2.0).abs() < 1e-4);
    // reduced motion cuts to the end
    let mut cut = glide_host(true);
    cut.set_motion(false);
    cut.set_scene(gliding_scene(4.0, 3.0, true)).unwrap();
    assert!((drawn_scene(&cut).camera.eye[0] - eye - 4.0).abs() < 1e-4);
    // motion turned off on the way
    let mut off = glide_host(true);
    off.set_scene(gliding_scene(4.0, 3.0, true)).unwrap();
    tick(&mut off, 100.0);
    off.set_motion(false);
    assert!((drawn_scene(&off).camera.eye[0] - eye - 4.0).abs() < 1e-4);
}

fn hover_renderer(on_hover: bool) -> Canvas {
    let mut scene = serde_json::json!({
        "type": "learning-canvas", "width": 600, "height": 400, "backgroundColor": "", "interactive": true,
        "shapes": [{"type": "circle", "id": "dot", "x": 300, "y": 200, "radius": 20}]
    });
    if on_hover {
        scene["onShapeHover"] = serde_json::json!("PART_HOVER");
    }
    let mut r = Canvas::new_headless().unwrap();
    r.set_viewport(600, 400);
    r.set_scene(scene).unwrap();
    r
}

#[test]
fn a_resting_pointer_over_a_shape_sends_its_hover_once() {
    let mut r = hover_renderer(true);
    r.input("hover", 300.0, 200.0, 0, None);
    let first = r.take_scene_events();
    assert_eq!(first.len(), 1);
    assert_eq!(first[0].event, "PART_HOVER");
    assert_eq!(first[0].payload["id"], serde_json::json!("dot"));
    r.input("hover", 305.0, 202.0, 0, None);
    assert!(
        r.take_scene_events().is_empty(),
        "moving within the shape sends nothing more"
    );
    r.input("hover", 20.0, 20.0, 0, None);
    r.take_scene_events();
    r.input("hover", 300.0, 200.0, 0, None);
    assert_eq!(r.take_scene_events().len(), 1, "coming back sends it again");
}

#[test]
fn moving_off_a_shape_sends_its_hover_with_no_part_so_a_note_clears() {
    let mut r = hover_renderer(true);
    r.input("hover", 300.0, 200.0, 0, None);
    r.take_scene_events();
    r.input("hover", 20.0, 20.0, 0, None);
    let off = r.take_scene_events();
    assert_eq!(off.len(), 1, "moving to empty space says the part was left");
    assert_eq!(off[0].event, "PART_HOVER");
    assert_eq!(off[0].payload, serde_json::json!({}));
    r.input("hover", 300.0, 200.0, 0, None);
    r.take_scene_events();
    r.input("leave", 0.0, 0.0, 0, None);
    let out = r.take_scene_events();
    assert_eq!(out.len(), 1, "leaving the canvas from a shape says so too");
    assert_eq!(out[0].payload, serde_json::json!({}));
    r.input("leave", 0.0, 0.0, 0, None);
    assert!(
        r.take_scene_events().is_empty(),
        "control: leaving again from nothing sends nothing"
    );
}

#[test]
fn a_redrawn_scene_keeps_the_hovered_shape_so_moving_off_still_clears_it() {
    let mut r = hover_renderer(true);
    r.input("hover", 300.0, 200.0, 0, None);
    r.take_scene_events();
    let again = serde_json::json!({
        "type": "learning-canvas", "width": 600, "height": 400, "backgroundColor": "", "interactive": true,
        "onShapeHover": "PART_HOVER",
        "shapes": [{"type": "circle", "id": "dot", "x": 300, "y": 200, "radius": 20, "lineWidth": 4}]
    });
    r.set_scene(again).unwrap();
    r.input("hover", 305.0, 202.0, 0, None);
    assert!(
        r.take_scene_events().is_empty(),
        "the redraw that lit the dot does not make it hovered anew"
    );
    r.input("hover", 20.0, 20.0, 0, None);
    let off = r.take_scene_events();
    assert_eq!(
        off.len(),
        1,
        "moving off after the redraw still says the part was left"
    );
    assert_eq!(off[0].payload, serde_json::json!({}));
}

#[test]
fn control_without_on_shape_hover_a_resting_pointer_sends_nothing() {
    let mut r = hover_renderer(false);
    r.input("hover", 300.0, 200.0, 0, None);
    assert!(r.take_scene_events().is_empty());
}
