//! `draw-emitter` (rasm floor contract §14.8): particles that instantiate a template subtree, each a pure function of
//! the paint clock, the emitter's `seed` and the particle's index.

use orbital_canvas_base::color::parse_css_color;
use serde_json::Value;
use std::borrow::Cow;

#[derive(Debug, PartialEq)]
pub(crate) struct EmitterError {
    pub field: &'static str,
    pub detail: String,
}

const MAX_LIVE: f64 = 10_000.0;
const BURST_BASE: u64 = 1 << 40;
const MAX_STRETCH: f64 = 8.0;

struct Spec<'a> {
    position: &'a Value,
    template: &'a [Value],
    colors: Option<Vec<[f32; 4]>>,
    rate: f64,
    burst: u64,
    lifetime: f64,
    spread: [f64; 2],
    speed: [f64; 2],
    gravity: f64,
    seed: u64,
    start_ms: f64,
    over: &'a Value,
    area: Option<Area>,
    ease: Ease,
    size_jitter: Option<[f64; 2]>,
    align: bool,
    stretch: f64,
}

#[derive(Clone, Copy, PartialEq)]
enum Ease {
    Linear,
    Out,
    InOut,
}

impl Ease {
    fn parse(v: &Value, field: &'static str) -> Result<Ease, EmitterError> {
        match v.as_str() {
            Some("linear") => Ok(Ease::Linear),
            Some("out") => Ok(Ease::Out),
            Some("in-out") => Ok(Ease::InOut),
            _ => Err(err(field, "ease is \"linear\", \"out\" or \"in-out\"")),
        }
    }

    fn apply(self, t: f64) -> f64 {
        let t = t.clamp(0.0, 1.0);
        match self {
            Ease::Linear => t,
            Ease::Out => 1.0 - (1.0 - t) * (1.0 - t),
            Ease::InOut => t * t * (3.0 - 2.0 * t),
        }
    }
}

#[derive(Clone, Copy)]
enum Area {
    Disc(f64),
    Rect(f64, f64),
}

fn err(field: &'static str, detail: &str) -> EmitterError {
    EmitterError {
        field,
        detail: detail.to_owned(),
    }
}

fn number(node: &Value, key: &'static str) -> Result<Option<f64>, EmitterError> {
    match node.get(key).filter(|v| !v.is_null()) {
        None => Ok(None),
        Some(v) => v
            .as_f64()
            .filter(|n| n.is_finite())
            .map(Some)
            .ok_or_else(|| err(key, "must be a finite number")),
    }
}

fn pair(node: &Value, key: &'static str) -> Result<Option<[f64; 2]>, EmitterError> {
    let Some(v) = node.get(key).filter(|v| !v.is_null()) else {
        return Ok(None);
    };
    let bad = || err(key, "must be [min, max]");
    match v.as_array().map(Vec::as_slice) {
        Some([a, b]) => Ok(Some([
            a.as_f64().ok_or_else(bad)?,
            b.as_f64().ok_or_else(bad)?,
        ])),
        _ => Err(bad()),
    }
}

fn spec(node: &Value) -> Result<Spec<'_>, EmitterError> {
    let position = node
        .get("position")
        .filter(|p| {
            p.get("x").and_then(Value::as_f64).is_some()
                && p.get("y").and_then(Value::as_f64).is_some()
        })
        .ok_or_else(|| err("position", "a draw-emitter needs position {x, y}"))?;
    let template = node
        .get("template")
        .and_then(Value::as_array)
        .ok_or_else(|| err("template", "a draw-emitter needs a template list"))?;
    let lifetime = number(node, "lifetime")?
        .filter(|l| *l > 0.0)
        .ok_or_else(|| err("lifetime", "must be above zero seconds"))?;
    let rate = number(node, "rate")?
        .filter(|r| *r >= 0.0)
        .ok_or_else(|| err("rate", "must be zero or more per second"))?;
    let burst = number(node, "burst")?.unwrap_or(0.0);
    if burst < 0.0 || burst.fract() != 0.0 {
        return Err(err("burst", "must be a whole number of particles"));
    }
    if rate * lifetime + burst > MAX_LIVE {
        return Err(err("rate", "more than 10000 particles would live at once"));
    }
    let speed =
        pair(node, "speed")?.ok_or_else(|| err("speed", "must be [min, max] px per second"))?;
    let spread = pair(node, "spread")?.unwrap_or([0.0, std::f64::consts::TAU]);
    let seed = number(node, "seed")?.ok_or_else(|| err("seed", "a draw-emitter needs a seed"))?;
    let over = node
        .get("over")
        .filter(|o| o.is_object())
        .ok_or_else(|| err("over", "a draw-emitter needs an over object"))?;
    for key in ["opacity", "scale", "rotate"] {
        if let Some(v) = over.get(key).filter(|v| !v.is_null()) {
            if !v
                .as_array()
                .is_some_and(|a| !a.is_empty() && a.iter().all(|n| n.as_f64().is_some()))
            {
                return Err(err("over", "each track is a non-empty list of numbers"));
            }
        }
    }
    let colors = match over.get("color").filter(|v| !v.is_null()) {
        None => None,
        Some(list) => Some(
            list.as_array()
                .filter(|a| !a.is_empty())
                .and_then(|a| {
                    a.iter()
                        .map(|c| c.as_str().and_then(parse_css_color))
                        .collect::<Option<Vec<_>>>()
                })
                .ok_or_else(|| err("over", "`color` is a non-empty list of css colours"))?,
        ),
    };
    let area = match node.get("area").filter(|v| !v.is_null()) {
        None => None,
        Some(a) => {
            let size = |key: &str| a.get(key).and_then(Value::as_f64).filter(|n| n.is_finite() && *n >= 0.0);
            match (size("radius"), size("w"), size("h")) {
                (Some(r), None, None) => Some(Area::Disc(r)),
                (None, Some(w), Some(h)) => Some(Area::Rect(w, h)),
                _ => return Err(err("area", "is {radius} or {w, h}, each zero or more")),
            }
        }
    };
    let ease = match node.get("ease").filter(|v| !v.is_null()) {
        None => Ease::Linear,
        Some(v) => Ease::parse(v, "ease")?,
    };
    if let Some(eases) = over.get("ease").filter(|v| !v.is_null()) {
        let ok = eases.as_object().is_some_and(|m| {
            m.iter().all(|(k, v)| {
                ["opacity", "scale", "rotate", "color"].contains(&k.as_str())
                    && Ease::parse(v, "over").is_ok()
            })
        });
        if !ok {
            return Err(err("over", "`ease` maps opacity/scale/rotate/color to linear, out or in-out"));
        }
    }
    let size_jitter = pair(node, "sizeJitter")?;
    if size_jitter.is_some_and(|[lo, hi]| lo <= 0.0 || hi < lo) {
        return Err(err("sizeJitter", "is [min, max] with 0 < min <= max"));
    }
    let align = match node.get("align").filter(|v| !v.is_null()) {
        None => false,
        Some(v) => v.as_bool().ok_or_else(|| err("align", "must be true or false"))?,
    };
    let stretch = number(node, "stretch")?.unwrap_or(0.0);
    if stretch < 0.0 {
        return Err(err("stretch", "must be zero or more"));
    }
    Ok(Spec {
        position,
        template,
        colors,
        rate,
        burst: burst as u64,
        lifetime,
        spread,
        speed,
        gravity: number(node, "gravity")?.unwrap_or(0.0),
        seed: seed as i64 as u64,
        start_ms: number(node, "startMs")?.unwrap_or(0.0),
        over,
        area,
        ease,
        size_jitter,
        align,
        stretch,
    })
}

fn local_seconds(spec: &Spec, epoch_now_ms: f64) -> f64 {
    (epoch_now_ms.max(0.0) - spec.start_ms) / 1000.0
}

fn mix(mut z: u64) -> u64 {
    z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn unit(seed: u64, index: u64, channel: u64) -> f64 {
    let h = mix(mix(seed ^ mix(index)) ^ channel);
    (h >> 11) as f64 / (1u64 << 53) as f64
}

fn sample(track: Option<&Value>, age: f64, rest: f64) -> f64 {
    let Some(values) = track.and_then(Value::as_array) else {
        return rest;
    };
    let at = |i: usize| values[i].as_f64().unwrap_or(rest);
    if values.len() == 1 {
        return at(0);
    }
    let pos = age.clamp(0.0, 1.0) * (values.len() - 1) as f64;
    let i = (pos.floor() as usize).min(values.len() - 2);
    at(i) + (at(i + 1) - at(i)) * (pos - i as f64)
}

fn sample_color(colors: &[[f32; 4]], age: f64) -> [f32; 4] {
    if colors.len() == 1 {
        return colors[0];
    }
    let pos = age.clamp(0.0, 1.0) * (colors.len() - 1) as f64;
    let i = (pos.floor() as usize).min(colors.len() - 2);
    let f = (pos - i as f64) as f32;
    std::array::from_fn(|c| colors[i][c] + (colors[i + 1][c] - colors[i][c]) * f)
}

/// Each sprite under `node` starts its animation at frame 0 at birth (`clockMs` is the particle's age); the
/// particle's colour tints its sprites and text and fills its shapes; `stretch` lengthens each shape's `radiusX`
/// and `width` (the template's local x, along the velocity once aligned). A subtree nothing changes stays borrowed.
fn decorate<'a>(
    node: &'a Value,
    tint: Option<&str>,
    clock_ms: f64,
    stretch: Option<f64>,
) -> Cow<'a, Value> {
    match node {
        Value::Array(list) => {
            let list: Vec<Cow<Value>> = list
                .iter()
                .map(|i| decorate(i, tint, clock_ms, stretch))
                .collect();
            if list.iter().all(|i| matches!(i, Cow::Borrowed(_))) {
                Cow::Borrowed(node)
            } else {
                Cow::Owned(Value::Array(list.into_iter().map(Cow::into_owned).collect()))
            }
        }
        Value::Object(map) => {
            let mut set: Vec<(&str, Value)> = Vec::new();
            match map.get("type").and_then(Value::as_str) {
                Some("draw-sprite") => {
                    set.extend(tint.map(|t| ("tint", t.into())));
                    if !map.contains_key("clockMs") {
                        set.push(("clockMs", clock_ms.into()));
                    }
                }
                Some("draw-shape") => {
                    set.extend(tint.map(|t| ("fill", t.into())));
                    if let Some(factor) = stretch {
                        for key in ["radiusX", "width"] {
                            if let Some(v) = map.get(key).and_then(Value::as_f64) {
                                set.push((key, (v * factor).into()));
                            }
                        }
                    }
                }
                Some("draw-text") => set.extend(tint.map(|t| ("color", t.into()))),
                _ => {}
            }
            if let Some(Cow::Owned(children)) = map
                .get("items")
                .map(|c| decorate(c, tint, clock_ms, stretch))
            {
                set.push(("items", children));
            }
            if set.is_empty() {
                return Cow::Borrowed(node);
            }
            let mut owned = map.clone();
            owned.extend(set.into_iter().map(|(k, v)| (k.to_owned(), v)));
            Cow::Owned(Value::Object(owned))
        }
        _ => Cow::Borrowed(node),
    }
}

/// One live particle: a `draw-group` without its `items`, and the template nodes it paints.
#[derive(Debug, PartialEq)]
pub(crate) struct Particle<'a> {
    pub group: Value,
    pub items: Vec<Cow<'a, Value>>,
}

fn track_ease(spec: &Spec, key: &str) -> Ease {
    spec.over
        .get("ease")
        .and_then(|m| m.get(key))
        .and_then(|v| Ease::parse(v, "over").ok())
        .unwrap_or(Ease::Linear)
}

fn particle<'a>(spec: &Spec<'a>, index: u64, age: f64) -> Particle<'a> {
    let angle = spec.spread[0] + (spec.spread[1] - spec.spread[0]) * unit(spec.seed, index, 1);
    let speed = spec.speed[0] + (spec.speed[1] - spec.speed[0]) * unit(spec.seed, index, 2);
    let (ox, oy) = match spec.area {
        None => (0.0, 0.0),
        Some(Area::Disc(radius)) => {
            let r = radius * unit(spec.seed, index, 3).sqrt();
            let turn = std::f64::consts::TAU * unit(spec.seed, index, 4);
            (r * turn.cos(), r * turn.sin())
        }
        Some(Area::Rect(w, h)) => (
            (unit(spec.seed, index, 3) - 0.5) * w,
            (unit(spec.seed, index, 4) - 0.5) * h,
        ),
    };
    let travel = spec.ease.apply(age / spec.lifetime) * spec.lifetime;
    let along = match spec.ease {
        Ease::Linear => 1.0,
        Ease::Out => 2.0 * (1.0 - (age / spec.lifetime).clamp(0.0, 1.0)),
        Ease::InOut => {
            let t = (age / spec.lifetime).clamp(0.0, 1.0);
            6.0 * t * (1.0 - t)
        }
    };
    let (vx, vy) = (
        angle.cos() * speed * along,
        angle.sin() * speed * along + spec.gravity * age,
    );
    let x = spec.position["x"].as_f64().unwrap_or(0.0) + ox + angle.cos() * speed * travel;
    let y = spec.position["y"].as_f64().unwrap_or(0.0)
        + oy
        + angle.sin() * speed * travel
        + 0.5 * spec.gravity * age * age;
    let u = age / spec.lifetime;
    let tint = spec.colors.as_deref().map(|colors| {
        let [r, g, b, a] = sample_color(colors, track_ease(spec, "color").apply(u));
        format!("rgba({},{},{},{})", r * 255.0, g * 255.0, b * 255.0, a)
    });
    let jitter = spec
        .size_jitter
        .map_or(1.0, |[lo, hi]| lo + (hi - lo) * unit(spec.seed, index, 5));
    let stretch = (spec.stretch > 0.0)
        .then(|| (1.0 + spec.stretch * vx.hypot(vy)).min(MAX_STRETCH));
    let items = spec
        .template
        .iter()
        .map(|item| decorate(item, tint.as_deref(), age * 1000.0, stretch))
        .collect();
    let heading = if spec.align { vy.atan2(vx) } else { 0.0 };
    let group = serde_json::json!({
        "type": "draw-group",
        "position": {"x": x, "y": y},
        "scale": sample(spec.over.get("scale"), track_ease(spec, "scale").apply(u), 1.0) * jitter,
        "rotate": heading + sample(spec.over.get("rotate"), track_ease(spec, "rotate").apply(u), 0.0),
        "opacity": sample(spec.over.get("opacity"), track_ease(spec, "opacity").apply(u), 1.0),
    });
    Particle { group, items }
}

pub(crate) fn expand(node: &Value, epoch_now_ms: f64) -> Result<Vec<Particle<'_>>, EmitterError> {
    let spec = spec(node)?;
    let t = local_seconds(&spec, epoch_now_ms);
    let mut out = Vec::new();
    if t < 0.0 {
        return Ok(out);
    }
    if spec.rate > 0.0 {
        let first = (((t - spec.lifetime) * spec.rate).floor() + 1.0).max(0.0) as u64;
        let last = (t * spec.rate).floor() as u64;
        for index in first..=last {
            let age = t - index as f64 / spec.rate;
            if (0.0..spec.lifetime).contains(&age) {
                out.push(particle(&spec, index, age));
            }
        }
    }
    if t < spec.lifetime {
        for j in 0..spec.burst {
            out.push(particle(&spec, BURST_BASE + j, t));
        }
    }
    Ok(out)
}

fn emitters(node: &Value, f: &mut dyn FnMut(&Value)) {
    if node.get("type").and_then(Value::as_str) == Some("draw-emitter") {
        f(node);
    }
    for key in ["props", "drawables", "children", "items"] {
        match node.get(key) {
            Some(Value::Array(items)) => items.iter().for_each(|i| emitters(i, f)),
            Some(child @ Value::Object(_)) => emitters(child, f),
            _ => {}
        }
    }
}

pub fn has_emitter(node: &Value) -> bool {
    let mut found = false;
    emitters(node, &mut |_| found = true);
    found
}

/// Whether any emitter under `node` still has particles to paint or to be born at the clock.
pub fn any_live(node: &Value, epoch_now_ms: f64) -> bool {
    live_until(node).is_some_and(|until| epoch_now_ms.max(0.0) < until)
}

/// The epoch instant every emitter under `node` has painted its last particle by: infinite while one streams
/// (`rate` above zero), else the latest burst's start plus its lifetime; `None` without a live emitter.
pub fn live_until(node: &Value) -> Option<f64> {
    let mut until: Option<f64> = None;
    emitters(node, &mut |e| {
        if let Ok(spec) = spec(e) {
            let end = if spec.rate > 0.0 {
                Some(f64::INFINITY)
            } else {
                (spec.burst > 0).then_some(spec.start_ms + spec.lifetime * 1000.0)
            };
            if let Some(end) = end {
                until = Some(until.map_or(end, |u| u.max(end)));
            }
        }
    });
    until
}

/// An emitter node for the tests here and in the crates that host a mapped scene.
#[cfg(any(test, feature = "test-support"))]
pub mod fixtures {
    use serde_json::{json, Value};

    pub fn emitter(extra: Value) -> Value {
        let mut node = json!({
            "type": "draw-emitter", "id": "sparks", "position": {"x": 100, "y": 100},
            "template": [{"type": "draw-shape", "shape": "rect", "anchor": "top-left",
                "position": {"x": 0, "y": 0}, "width": 10, "height": 10, "fill": "#ff0000"}],
            "rate": 10, "lifetime": 1.0, "speed": [50, 50], "spread": [0, std::f64::consts::TAU], "seed": 7,
            "over": {}
        });
        for (key, value) in extra.as_object().unwrap() {
            node[key] = value.clone();
        }
        node
    }
}

#[cfg(test)]
mod tests {
    use super::fixtures::emitter;
    use super::*;
    use crate::game_canvas_2d::from_props_mapped;
    use orbital_canvas_base::packet::{DrawCommand, GameRenderPacket};
    use serde_json::json;

    fn scene(node: Value) -> Value {
        json!({"width": 400, "height": 400, "scale": 1.0, "projection": "free",
            "bgColor": "#00000000", "drawables": [node]})
    }

    fn frame(node: Value, at_ms: f64) -> GameRenderPacket {
        from_props_mapped(&scene(node), at_ms).unwrap().0
    }

    fn rects(packet: &GameRenderPacket) -> Vec<(f32, f32, f32, f32)> {
        packet
            .draw_commands
            .iter()
            .filter_map(|c| match c {
                DrawCommand::Quad { rect, color } => Some((rect.x, rect.y, rect.w, color[3])),
                _ => None,
            })
            .collect()
    }

    #[test]
    fn the_same_seed_and_clock_give_the_same_frame_and_another_seed_a_different_one() {
        let a = rects(&frame(emitter(json!({})), 2500.0));
        let b = rects(&frame(emitter(json!({})), 2500.0));
        assert!(!a.is_empty(), "particles are alive at 2.5 s");
        assert_eq!(a, b);
        let other = rects(&frame(emitter(json!({"seed": 8})), 2500.0));
        assert_eq!(a.len(), other.len(), "control: the same count");
        assert_ne!(a, other);
    }

    #[test]
    fn a_particle_past_its_lifetime_is_gone() {
        let burst = |at: f64| rects(&frame(emitter(json!({"rate": 0, "burst": 5})), at));
        assert_eq!(burst(0.0).len(), 5, "a burst is born at t0");
        assert_eq!(
            burst(999.0).len(),
            5,
            "control: still alive just before the lifetime"
        );
        assert!(burst(1000.0).is_empty());
        let continuous = rects(&frame(
            emitter(json!({"rate": 10, "lifetime": 0.5})),
            3000.0,
        ));
        assert_eq!(
            continuous.len(),
            5,
            "rate x lifetime particles live at once"
        );
    }

    #[test]
    fn over_interpolates_opacity_and_scale_by_age() {
        let over = json!({"over": {"opacity": [1.0, 0.0], "scale": [1.0, 3.0]}});
        let at = |ms: f64| {
            let r = rects(&frame(
                emitter(json!({"rate": 0, "burst": 1, "over": over["over"]})),
                ms,
            ));
            (r[0].2, r[0].3)
        };
        let (w0, o0) = at(0.0);
        let (w1, o1) = at(500.0);
        assert!(
            (w0 - 10.0).abs() < 0.01 && (o0 - 1.0).abs() < 0.01,
            "{w0} {o0}"
        );
        assert!(
            (w1 - 20.0).abs() < 0.01 && (o1 - 0.5).abs() < 0.01,
            "{w1} {o1}"
        );
        let flat = rects(&frame(emitter(json!({"rate": 0, "burst": 1})), 500.0));
        assert!(
            (flat[0].2 - 10.0).abs() < 0.01 && (flat[0].3 - 1.0).abs() < 0.01,
            "control: no `over` leaves both"
        );
    }

    #[test]
    fn gravity_bends_the_path() {
        let still = json!({"rate": 0, "burst": 1, "spread": [0, 0], "speed": [100, 100]});
        let y_at = |extra: Value| {
            let mut node = emitter(still.clone());
            for (k, v) in extra.as_object().unwrap() {
                node[k] = v.clone();
            }
            rects(&frame(node, 500.0))[0]
        };
        let free = y_at(json!({}));
        let pulled = y_at(json!({"gravity": 200}));
        assert!(
            (free.0 - 150.0).abs() < 0.01 && (free.1 - 100.0).abs() < 0.01,
            "{free:?}"
        );
        assert!((pulled.0 - 150.0).abs() < 0.01, "gravity leaves x alone");
        assert!(
            (pulled.1 - 125.0).abs() < 0.01,
            "y = 0.5 g t^2 = 25: {pulled:?}"
        );
    }

    #[test]
    fn start_ms_moves_t0_and_nothing_paints_before_it() {
        let burst = emitter(json!({"rate": 0, "burst": 3, "startMs": 5000}));
        assert!(rects(&frame(burst.clone(), 4000.0)).is_empty());
        assert_eq!(rects(&frame(burst, 5200.0)).len(), 3);
    }

    #[test]
    fn a_malformed_emitter_is_a_scene_error() {
        let bad = from_props_mapped(&scene(emitter(json!({"lifetime": 0}))), 1000.0).unwrap_err();
        assert!(format!("{bad:?}").contains("lifetime"), "{bad:?}");
        let bad = from_props_mapped(&scene(emitter(json!({"speed": [1]}))), 1000.0).unwrap_err();
        assert!(format!("{bad:?}").contains("speed"), "{bad:?}");
    }

    fn sprite_emitter(extra: Value) -> Value {
        let mut node = emitter(json!({"rate": 0, "burst": 1, "speed": [0, 0], "lifetime": 2.0}));
        node["template"] = json!([{"type": "draw-sprite", "position": {"x": 0, "y": 0},
            "asset": {"url": "fire.png", "atlas": "fire.atlas", "role": "fx", "category": "c"},
            "animation": "burn"}]);
        for (key, value) in extra.as_object().unwrap() {
            node[key] = value.clone();
        }
        node
    }

    fn born(node: &Value, at_ms: f64) -> Value {
        let particle = expand(node, at_ms).unwrap().remove(0);
        let mut group = particle.group;
        group["items"] = particle.items.into_iter().map(Cow::into_owned).collect();
        group
    }

    #[test]
    fn particles_share_one_parsed_colour_list() {
        let node = emitter(json!({"rate": 0, "burst": 2, "over": {"color": ["#ff0000", "#0000ff"]}}));
        let parsed = spec(&node).unwrap();
        assert_eq!(
            parsed.colors.as_deref(),
            Some(&[[1.0, 0.0, 0.0, 1.0], [0.0, 0.0, 1.0, 1.0]][..])
        );
        assert!(spec(&emitter(json!({}))).unwrap().colors.is_none(), "control: no color, no list");
    }

    #[test]
    fn an_untouched_template_node_is_borrowed_and_control_a_tinted_one_is_copied() {
        let plain = emitter(json!({"rate": 0, "burst": 1}));
        assert!(matches!(expand(&plain, 0.0).unwrap()[0].items[0], Cow::Borrowed(_)));
        let tinted = emitter(json!({"rate": 0, "burst": 1, "over": {"color": ["#ff0000"]}}));
        assert!(matches!(expand(&tinted, 0.0).unwrap()[0].items[0], Cow::Owned(_)));
    }

    #[test]
    fn over_color_lerps_into_the_sprite_tint_and_control_no_color_leaves_it_alone() {
        let node = sprite_emitter(json!({"over": {"color": ["#ff0000", "#0000ff"]}}));
        let tint = |ms: f64| {
            let p = born(&node, ms);
            parse_css_color(p["items"][0]["tint"].as_str().expect("a tint")).unwrap()
        };
        let start = tint(0.0);
        let mid = tint(1000.0);
        assert!((start[0] - 1.0).abs() < 1e-3 && start[2].abs() < 1e-3, "{start:?}");
        assert!((mid[0] - 0.5).abs() < 1e-3 && (mid[2] - 0.5).abs() < 1e-3, "{mid:?}");
        let plain = born(&sprite_emitter(json!({})), 1000.0);
        assert!(plain["items"][0].get("tint").is_none(), "control: no color, no tint");
        let bad = expand(&sprite_emitter(json!({"over": {"color": ["nope"]}})), 0.0).unwrap_err();
        assert_eq!(bad.field, "over");
    }

    #[test]
    fn a_sprite_particle_plays_from_frame_zero_at_its_birth() {
        let node = sprite_emitter(json!({"startMs": 5000}));
        assert_eq!(born(&node, 5000.0)["items"][0]["clockMs"], json!(0.0));
        assert_eq!(born(&node, 5500.0)["items"][0]["clockMs"], json!(500.0));
        let authored = sprite_emitter(json!({"startMs": 5000, "template": [{"type": "draw-sprite",
            "position": {"x": 0, "y": 0}, "clockMs": 123}]}));
        assert_eq!(
            born(&authored, 5000.0)["items"][0]["clockMs"],
            json!(123),
            "control: an authored clockMs stays"
        );
    }

    #[test]
    fn an_area_spreads_the_spawn_inside_its_bounds_deterministically() {
        let burst = |extra: Value| {
            let mut base = json!({"rate": 0, "burst": 60, "speed": [0, 0], "lifetime": 2.0,
                "seed": 3, "position": {"x": 100, "y": 200}});
            for (key, value) in extra.as_object().unwrap() {
                base[key] = value.clone();
            }
            expand(&emitter(base), 0.0)
                .unwrap()
                .iter()
                .map(|p| {
                    (
                        p.group["position"]["x"].as_f64().unwrap(),
                        p.group["position"]["y"].as_f64().unwrap(),
                    )
                })
                .collect::<Vec<_>>()
        };
        let disc = burst(json!({"area": {"radius": 20}}));
        assert!(disc.iter().all(|(x, y)| ((x - 100.0).hypot(y - 200.0)) <= 20.0 + 1e-9));
        assert!(disc.iter().any(|(x, _)| (x - 100.0).abs() > 1.0), "it spreads");
        let rect = burst(json!({"area": {"w": 40, "h": 10}}));
        assert!(rect
            .iter()
            .all(|(x, y)| (x - 100.0).abs() <= 20.0 && (y - 200.0).abs() <= 5.0));
        assert_eq!(rect, burst(json!({"area": {"w": 40, "h": 10}})), "same seed, same spawn");
        let none = burst(json!({}));
        assert!(none.iter().all(|p| *p == (100.0, 200.0)), "control: no area is the point");
        let bad = expand(&emitter(json!({"area": {"radius": -1}})), 0.0).unwrap_err();
        assert_eq!(bad.field, "area");
    }

    #[test]
    fn over_color_fills_shape_particles_and_control_no_color_keeps_the_authored_fill() {
        let node = emitter(json!({"rate": 0, "burst": 1, "speed": [0, 0], "lifetime": 2.0,
            "over": {"color": ["#ff0000", "#0000ff"]}}));
        let fill = |ms: f64| {
            let p = born(&node, ms);
            parse_css_color(p["items"][0]["fill"].as_str().expect("a fill")).unwrap()
        };
        let start = fill(0.0);
        let mid = fill(1000.0);
        assert!((start[0] - 1.0).abs() < 1e-3 && start[2].abs() < 1e-3, "{start:?}");
        assert!((mid[0] - 0.5).abs() < 1e-3 && (mid[2] - 0.5).abs() < 1e-3, "{mid:?}");
        let plain = emitter(json!({"rate": 0, "burst": 1, "speed": [0, 0], "lifetime": 2.0}));
        assert_eq!(born(&plain, 1000.0)["items"][0]["fill"], "#ff0000", "control: authored fill stays");
    }

    #[test]
    fn ease_out_moves_farther_early_same_end() {
        let at = |ease: &str, ms: f64| {
            let n = emitter(json!({"rate": 0, "burst": 1, "spread": [0, 0], "speed": [100, 100], "ease": ease}));
            born(&n, ms)["position"]["x"].as_f64().unwrap()
        };
        assert!(at("out", 250.0) > at("linear", 250.0) + 1.0);
        assert!((at("out", 999.999) - at("linear", 999.999)).abs() < 0.01);
        assert!(expand(&emitter(json!({"ease": "bounce"})), 0.0).is_err());
    }

    #[test]
    fn ease_in_out_on_opacity_track() {
        let at = |over: Value, ms: f64| {
            let n = emitter(json!({"rate": 0, "burst": 1, "over": over}));
            born(&n, ms)["opacity"].as_f64().unwrap()
        };
        let lin = at(json!({"opacity": [0.0, 1.0]}), 250.0);
        let eased = at(json!({"opacity": [0.0, 1.0], "ease": {"opacity": "in-out"}}), 250.0);
        assert!((lin - 0.25).abs() < 1e-9);
        assert!((eased - 0.15625).abs() < 1e-9, "{eased}");
        let mid = at(json!({"opacity": [0.0, 1.0], "ease": {"opacity": "in-out"}}), 500.0);
        assert!((mid - 0.5).abs() < 1e-9);
    }

    #[test]
    fn size_jitter_is_deterministic_and_in_range() {
        let sizes = || {
            let n = emitter(json!({"rate": 0, "burst": 40, "sizeJitter": [0.5, 2.0]}));
            expand(&n, 0.0).unwrap().iter().map(|p| p.group["scale"].as_f64().unwrap()).collect::<Vec<_>>()
        };
        let a = sizes();
        assert_eq!(a, sizes());
        assert!(a.iter().all(|s| (0.5..=2.0).contains(s)));
        assert!(a.iter().any(|s| (s - a[0]).abs() > 1e-6));
    }

    #[test]
    fn no_ease_no_jitter_unchanged() {
        let base = emitter(json!({"rate": 0, "burst": 5, "over": {"scale": [1.0, 3.0], "opacity": [1.0, 0.0]}}));
        let explicit = emitter(json!({"rate": 0, "burst": 5, "ease": "linear",
            "over": {"scale": [1.0, 3.0], "opacity": [1.0, 0.0], "ease": {"opacity": "linear"}}}));
        assert_eq!(expand(&base, 400.0).unwrap(), expand(&explicit, 400.0).unwrap());
        let p = born(&emitter(json!({"rate": 0, "burst": 1, "spread": [0, 0], "speed": [100, 100]})), 500.0);
        assert!((p["position"]["x"].as_f64().unwrap() - 150.0).abs() < 1e-9);
        assert_eq!(p["scale"], json!(1.0));
    }

    fn travel(extra: Value, ms: f64) -> Value {
        let mut base = json!({"rate": 0, "burst": 1, "spread": [0, 0], "speed": [100, 100]});
        for (k, v) in extra.as_object().unwrap() {
            base[k] = v.clone();
        }
        born(&emitter(base), ms)
    }

    #[test]
    fn align_turns_a_particle_to_its_velocity_and_control_no_align_leaves_rotate_alone() {
        let down = travel(json!({"spread": [1.5707963267948966, 1.5707963267948966], "align": true}), 100.0);
        assert!((down["rotate"].as_f64().unwrap() - 1.5707963267948966).abs() < 1e-9, "{down}");
        let plain = travel(json!({"spread": [1.5707963267948966, 1.5707963267948966]}), 100.0);
        assert_eq!(plain["rotate"], json!(0.0), "control: no align, no turn");
        let spun = travel(json!({"align": true, "over": {"rotate": [0.5, 0.5]}}), 100.0);
        assert!((spun["rotate"].as_f64().unwrap() - 0.5).abs() < 1e-9, "added to over.rotate");
    }

    #[test]
    fn align_follows_gravity_into_the_current_travel_direction() {
        let at = |g: f64, ms: f64| travel(json!({"align": true, "gravity": g}), ms)["rotate"].as_f64().unwrap();
        assert!(at(0.0, 500.0).abs() < 1e-9, "control: no gravity keeps the launch heading");
        let bent = at(200.0, 500.0);
        let want = (200.0_f64 * 0.5).atan2(100.0);
        assert!((bent - want).abs() < 1e-9, "{bent} vs {want}");
    }

    #[test]
    fn stretch_lengthens_the_template_along_velocity_up_to_a_cap() {
        let width = |extra: Value| {
            let mut base = json!({"align": true});
            for (k, v) in extra.as_object().unwrap() {
                base[k] = v.clone();
            }
            travel(base, 100.0)["items"][0]["width"].as_f64().unwrap()
        };
        assert!((width(json!({})) - 10.0).abs() < 1e-9, "control: no stretch");
        assert!((width(json!({"stretch": 0.01})) - 20.0).abs() < 1e-9, "1 + 0.01 * 100 = 2x");
        assert!((width(json!({"stretch": 10.0})) - 10.0 * MAX_STRETCH).abs() < 1e-9, "capped");
        let bad = expand(&emitter(json!({"stretch": -1})), 0.0).unwrap_err();
        assert_eq!(bad.field, "stretch");
        let bad = expand(&emitter(json!({"align": "yes"})), 0.0).unwrap_err();
        assert_eq!(bad.field, "align");
    }

    #[test]
    fn stretch_scales_an_ellipse_radius_x_too() {
        let node = emitter(json!({"rate": 0, "burst": 1, "spread": [0, 0], "speed": [100, 100], "stretch": 0.01,
            "template": [{"type": "draw-shape", "shape": "ellipse", "position": {"x": 0, "y": 0}, "radiusX": 4, "radiusY": 2}]}));
        let p = born(&node, 100.0);
        assert!((p["items"][0]["radiusX"].as_f64().unwrap() - 8.0).abs() < 1e-9);
        assert_eq!(p["items"][0]["radiusY"], json!(2));
    }

    #[test]
    fn over_color_tints_text_particles_and_control_no_color_keeps_the_authored_colour() {
        let text = |extra: Value| {
            let mut node = emitter(json!({"rate": 0, "burst": 1, "speed": [0, 0], "lifetime": 2.0,
                "template": [{"type": "draw-text", "text": "x", "position": {"x": 0, "y": 0}, "color": "#00ff00"}]}));
            for (k, v) in extra.as_object().unwrap() {
                node[k] = v.clone();
            }
            born(&node, 0.0)
        };
        let tinted = text(json!({"over": {"color": ["#ff0000", "#0000ff"]}}));
        let c = parse_css_color(tinted["items"][0]["color"].as_str().unwrap()).unwrap();
        assert!((c[0] - 1.0).abs() < 1e-3 && c[1].abs() < 1e-3, "{c:?}");
        assert_eq!(text(json!({}))["items"][0]["color"], "#00ff00", "control: authored colour stays");
    }
}
