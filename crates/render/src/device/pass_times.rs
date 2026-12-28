//! What each drawing pass and each compute job costs the graphics card, for a trace stream that asked for cost
//! (EXEC-COST-1). Off, a pass reads one flag and nothing is made or kept. On, the passes one submission encodes write
//! timestamps into sections of query sets no other submission uses until they are read back, so submissions
//! under way together never mix. When every section is under way, a pass runs untimed and is counted.

use std::cell::RefCell;
use std::collections::VecDeque;
use std::sync::{Arc, Mutex, MutexGuard};

use orbital_core_base::cost::CostMeter;

/// Passes a section of a query set times. A submission takes sections as it needs them and gives them back once read.
const SECTION: u32 = 64;
/// Query sets a device gets, and the sections of one: 4096 queries is the most a set may have. Metal refuses more than
/// 32 sets, and a refused set would fail the submission it times.
const SETS: usize = 4;
const SECTIONS: u32 = 4096 / (SECTION * 2);
/// Of so many jobs one has each dispatch timed in a pass of its own, the others are timed whole: a phone's driver keeps
/// memory for every pass, and all of them apart filled 5 GB in ten seconds of a fight.
const APART: u64 = 32;
/// The most submissions kept until the host takes them; the oldest goes first and is counted.
const KEPT: usize = 512;

#[derive(Debug, Clone, PartialEq, serde::Serialize)]
pub struct PassTime {
    pub name: String,
    /// How many passes of that name the submission ran.
    pub count: u32,
    /// The time the card gave them alone: where two overlap, the later one counts from the end of the earlier.
    pub ns: u64,
}

/// One submission as the card ran it.
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
#[serde(rename_all = "camelCase")]
pub struct GraphicsTimes {
    /// `picture` for a drawn frame, `job` for a program's `gpu/submit`, `window` for a native window's own drawing.
    pub kind: &'static str,
    /// When it was handed to the card, on the host's clock.
    pub start_ns: u64,
    /// What encoding it took the host before that.
    pub encode_ns: u64,
    /// From the start of its first pass to the end of its last, on the card.
    pub ns: u64,
    /// From `start_ns` until the host heard the card had finished: what is past `ns` it waited for the card, or the host
    /// for the news.
    pub heard_ns: u64,
    pub passes: Vec<PassTime>,
    pub untimed: u32,
}

/// What the host takes: the finished submissions, how many were dropped before it asked or ran untimed, and why there are none.
#[derive(Debug, Default, PartialEq)]
pub struct Taken {
    pub times: Vec<GraphicsTimes>,
    pub dropped: u64,
    pub notice: Option<&'static str>,
}

#[derive(Default)]
struct Meter {
    /// The sections nothing is using, and how many sets each device has.
    free: Vec<Section>,
    made: Vec<(wgpu::Device, usize)>,
    clock: Option<Arc<dyn CostMeter>>,
    /// Counts the times it was switched: a submission of an earlier switch reports to nobody.
    round: u64,
    /// The jobs begun since it was switched.
    jobs: u64,
    done: VecDeque<GraphicsTimes>,
    dropped: u64,
    notice: Option<&'static str>,
}

/// The part of a query set one submission writes at a time.
struct Section {
    device: wgpu::Device,
    queries: wgpu::QuerySet,
    first: u32,
    /// The last mark an earlier submission left: marks up to it are not this one's.
    latest: u64,
}

impl Meter {
    /// A section of `device` nothing is using; a new set is made while the device has fewer than [`SETS`].
    fn section(&mut self, device: &wgpu::Device) -> Option<Section> {
        if let Some(at) = self.free.iter().position(|section| section.device == *device) {
            return Some(self.free.swap_remove(at));
        }
        let at = self.made.iter().position(|(of, _)| of == device).unwrap_or_else(|| {
            self.made.push((device.clone(), 0));
            self.made.len() - 1
        });
        let made = &mut self.made[at].1;
        if *made == SETS {
            return None;
        }
        *made += 1;
        let queries = device.create_query_set(&wgpu::QuerySetDescriptor {
            label: Some("pass times"),
            ty: wgpu::QueryType::Timestamp,
            count: SECTIONS * SECTION * 2,
        });
        let section =
            |n| Section { device: device.clone(), queries: queries.clone(), first: n * SECTION * 2, latest: 0 };
        self.free.extend((1..SECTIONS).map(section));
        Some(section(0))
    }
}

static ON: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static METER: Mutex<Meter> = Mutex::new(Meter {
    free: Vec::new(),
    made: Vec::new(),
    clock: None,
    round: 0,
    jobs: 0,
    done: VecDeque::new(),
    dropped: 0,
    notice: None,
});

/// Held by a test that measures, and by one whose passes measuring would change: measuring holds for the whole process.
#[cfg(test)]
pub(crate) fn alone() -> MutexGuard<'static, ()> {
    static ALONE: Mutex<()> = Mutex::new(());
    ALONE.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
}

fn meter() -> MutexGuard<'static, Meter> {
    METER.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
}

struct Open {
    kind: &'static str,
    round: u64,
    /// Whether each dispatch gets a pass of its own.
    apart: bool,
    /// When the host began to encode it.
    begun_ns: u64,
    clock: Arc<dyn CostMeter>,
    device: wgpu::Device,
    sections: Vec<Section>,
    names: Vec<String>,
    untimed: u32,
}

thread_local! {
    static OPEN: RefCell<Option<Open>> = const { RefCell::new(None) };
}

/// Measure with the host's `clock`, or stop and drop what was not taken. Asking for what already holds changes nothing.
pub fn measure(clock: Option<Arc<dyn CostMeter>>) {
    let mut meter = meter();
    if clock.is_some() == meter.clock.is_some() {
        return;
    }
    ON.store(clock.is_some(), std::sync::atomic::Ordering::Release);
    meter.clock = clock;
    meter.round += 1;
    meter.jobs = 0;
    meter.done.clear();
    meter.dropped = 0;
    meter.notice = None;
}

/// The submissions the card finished since the last take.
pub fn take() -> Taken {
    let mut meter = meter();
    Taken {
        times: std::mem::take(&mut meter.done).into(),
        dropped: std::mem::take(&mut meter.dropped),
        notice: meter.notice.take(),
    }
}

/// What [`take`] gives, as the items a trace carries (EXEC-COST-1); what was dropped, and why there are none, is logged.
pub fn take_items() -> Vec<serde_json::Value> {
    let taken = take();
    if let Some(notice) = taken.notice {
        tracing::warn!("{notice}");
    }
    if taken.dropped > 0 {
        tracing::warn!(dropped = taken.dropped, "graphics times nobody took in time were dropped");
    }
    taken.times.iter().map(|times| serde_json::json!({ "type": "trace", "graphics": times })).collect()
}

/// A submission of `kind` starts: the passes this thread encodes until [`end`] belong to it.
pub fn begin(device: &wgpu::Device, kind: &'static str) {
    if !ON.load(std::sync::atomic::Ordering::Acquire) {
        return;
    }
    let mut meter = meter();
    let Some(clock) = meter.clock.clone() else { return };
    if !device.features().contains(wgpu::Features::TIMESTAMP_QUERY) {
        meter.notice = Some("this graphics device has no timestamp-query: its passes are not timed");
        return;
    }
    let apart = kind == "job" && meter.jobs % APART == 0;
    meter.jobs += u64::from(kind == "job");
    let open = Open {
        kind,
        apart,
        round: meter.round,
        begun_ns: clock.now_ns(),
        clock,
        device: device.clone(),
        sections: Vec::new(),
        names: Vec::new(),
        untimed: 0,
    };
    drop(meter);
    OPEN.with(|slot| *slot.borrow_mut() = Some(open));
}

/// Where one pass writes its start and end.
pub struct Stamp {
    set: wgpu::QuerySet,
    first: u32,
}

impl Stamp {
    /// The query set and the index of the start, the end lying behind it: for a pass another library opens.
    pub fn marks(self) -> (wgpu::QuerySet, u32) {
        (self.set, self.first)
    }

    pub fn render(&self) -> wgpu::RenderPassTimestampWrites<'_> {
        wgpu::RenderPassTimestampWrites {
            query_set: &self.set,
            beginning_of_pass_write_index: Some(self.first),
            end_of_pass_write_index: Some(self.first + 1),
        }
    }

    pub fn compute(&self) -> wgpu::ComputePassTimestampWrites<'_> {
        wgpu::ComputePassTimestampWrites {
            query_set: &self.set,
            beginning_of_pass_write_index: Some(self.first),
            end_of_pass_write_index: Some(self.first + 1),
        }
    }
}

/// The next pass, called `name`; `None` while nothing measures.
pub fn pass(name: &str) -> Option<Stamp> {
    pass_with(|| name.to_string())
}

/// [`pass`] whose name is made only while something measures.
pub fn pass_with(name: impl FnOnce() -> String) -> Option<Stamp> {
    if !ON.load(std::sync::atomic::Ordering::Acquire) {
        return None;
    }
    OPEN.with(|slot| {
        let mut slot = slot.borrow_mut();
        let open = slot.as_mut()?;
        let at = open.names.len() as u32;
        if at % SECTION == 0 {
            let Some(section) = meter().section(&open.device) else {
                open.untimed += 1;
                return None;
            };
            open.sections.push(section);
        }
        let section = open.sections.last()?;
        let stamp = Stamp { set: section.queries.clone(), first: section.first + at % SECTION * 2 };
        open.names.push(name());
        Some(stamp)
    })
}

/// Whether the open submission times each dispatch apart; otherwise dispatches in a row are timed as the one pass they share.
pub fn apart() -> bool {
    ON.load(std::sync::atomic::Ordering::Acquire) && OPEN.with(|slot| slot.borrow().as_ref().is_some_and(|open| open.apart))
}

/// The submission was handed to `queue`: its times are read back once the card has run it.
pub fn end(device: &wgpu::Device, queue: &wgpu::Queue) {
    let Some(open) = OPEN.with(|slot| slot.borrow_mut().take()) else { return };
    let Open { kind, round, clock, begun_ns, mut sections, names, untimed, .. } = open;
    if names.is_empty() {
        meter().dropped += u64::from(untimed > 0);
        return;
    }
    let start_ns = clock.now_ns();
    let encode_ns = start_ns.saturating_sub(begun_ns);
    let (device, after) = (device.clone(), queue.clone());
    // Metal does not order a resolve behind the passes before it: resolved at once, the last ones answered with the marks
    // of the submission before.
    queue.on_submitted_work_done(move || {
        let heard_ns = clock.now_ns().saturating_sub(start_ns);
        let queue = after;
        let bytes = u64::from(SECTION) * 16;
        let size = sections.len() as u64 * bytes;
        let buffer = |label, usage| {
            device.create_buffer(&wgpu::BufferDescriptor { label: Some(label), size, usage, mapped_at_creation: false })
        };
        let resolved = buffer("pass times", wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC);
        let read = buffer("pass times read", wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ);
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("pass times") });
        let mut left = names.len() as u32 * 2;
        for (at, section) in (0u64..).zip(&sections) {
            let marks = left.min(SECTION * 2);
            encoder.resolve_query_set(&section.queries, section.first..section.first + marks, &resolved, at * bytes);
            left -= marks;
        }
        encoder.copy_buffer_to_buffer(&resolved, 0, &read, 0, size);
        queue.submit([encoder.finish()]);
        let period = f64::from(queue.get_timestamp_period());
        let mapped = read.clone();
        read.slice(..).map_async(wgpu::MapMode::Read, move |outcome| {
            let marks: Vec<u64> = match outcome {
                Ok(()) => bytemuck::pod_collect_to_vec(&mapped.slice(..).get_mapped_range()),
                Err(_) => Vec::new(),
            };
            mapped.destroy();
            resolved.destroy();
            let before = sections.iter().map(|s| s.latest).max().unwrap_or(0);
            let latest = marks.iter().copied().fold(before, u64::max);
            sections.iter_mut().for_each(|s| s.latest = latest);
            let mut meter = meter();
            meter.free.append(&mut sections);
            if outcome.is_err() || meter.round != round {
                return;
            }
            let (ns, passes) = shares(&names, &marks, before, period);
            if meter.done.len() == KEPT {
                meter.done.pop_front();
                meter.dropped += 1;
            }
            meter.done.push_back(GraphicsTimes { kind, start_ns, encode_ns, ns, heard_ns, passes, untimed });
        });
    });
}

/// The whole span and each name's own share of it, dearest first. A pass the card never ran has no mark, or one
/// no later than `before`, which an earlier submission left.
fn shares(names: &[String], marks: &[u64], before: u64, period: f64) -> (u64, Vec<PassTime>) {
    let mut ran: Vec<(u64, u64, &str)> = names
        .iter()
        .zip(marks.chunks_exact(2))
        .filter(|(_, mark)| mark[0] > before && mark[1] >= mark[0])
        .map(|(name, mark)| (mark[0], mark[1], name.as_str()))
        .collect();
    ran.sort_unstable();
    let first = ran.first().map_or(0, |r| r.0);
    let mut reached = first;
    let mut passes: Vec<(PassTime, u64)> = Vec::new();
    for (begun, ended, name) in ran {
        let own = ended.saturating_sub(begun.max(reached));
        reached = reached.max(ended);
        match passes.iter_mut().find(|(p, _)| p.name == name) {
            Some((pass, ticks)) => {
                pass.count += 1;
                *ticks += own;
            }
            None => passes.push((PassTime { name: name.to_string(), count: 1, ns: 0 }, own)),
        }
    }
    let ns = |ticks: u64| (ticks as f64 * period).round() as u64;
    let mut passes: Vec<PassTime> =
        passes.into_iter().map(|(pass, ticks)| PassTime { ns: ns(ticks), ..pass }).collect();
    passes.sort_by(|a, b| b.ns.cmp(&a.ns));
    (ns(reached - first), passes)
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Seven;

    impl CostMeter for Seven {
        fn now_ns(&self) -> u64 {
            7
        }
        fn allocations(&self) -> (u64, u64) {
            (0, 0)
        }
    }

    /// One nanosecond passes each time it is read.
    #[derive(Default)]
    struct Ticking(std::sync::atomic::AtomicU64);

    impl CostMeter for Ticking {
        fn now_ns(&self) -> u64 {
            self.0.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1
        }
        fn allocations(&self) -> (u64, u64) {
            (0, 0)
        }
        fn counts_allocations(&self) -> bool {
            false
        }
    }

    fn named(names: &[&str]) -> Vec<String> {
        names.iter().map(|n| n.to_string()).collect()
    }

    #[test]
    fn overlapping_passes_share_their_span_without_counting_it_twice() {
        let (ns, passes) = shares(
            &named(&["shadow", "lit", "post", "post", "skipped", "stale"]),
            &[100, 200, 150, 500, 500, 510, 520, 540, 0, 0, 40, 60],
            90,
            2.0,
        );
        assert_eq!(ns, 880);
        let of = |name: &str, count, ns| PassTime { name: name.into(), count, ns };
        assert_eq!(passes, [of("lit", 1, 600), of("shadow", 1, 200), of("post", 2, 60)]);
    }

    #[test]
    fn a_measured_picture_names_its_passes_and_an_unmeasured_one_leaves_nothing() {
        let Ok(shared) = crate::device::shared_device() else { return };
        if !shared.device.features().contains(wgpu::Features::TIMESTAMP_QUERY) {
            return;
        }
        let (device, queue) = (&shared.device, &shared.queue);
        let view = device
            .create_texture(&wgpu::TextureDescriptor {
                label: None,
                size: wgpu::Extent3d { width: 64, height: 64, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8Unorm,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                view_formats: &[],
            })
            .create_view(&Default::default());
        let under_way = |names: &[&str]| {
            begin(device, "picture");
            let mut encoder = device.create_command_encoder(&Default::default());
            for &name in names {
                encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some(name),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes: pass(name).as_ref().map(Stamp::render),
                    occlusion_query_set: None,
                });
            }
            queue.submit([encoder.finish()]);
            end(device, queue);
        };
        let _alone = alone();
        // A poll on another test's thread may be the one that hears the card: the marks are read once every section is free.
        let finish = || {
            for _ in 0..5_000 {
                device.poll(wgpu::PollType::Wait).expect("the card finishes");
                let meter = meter();
                let made = meter.made.iter().find(|(of, _)| *of == **device).map_or(0, |m| m.1) * SECTIONS as usize;
                if meter.free.iter().filter(|section| section.device == **device).count() == made {
                    return;
                }
                drop(meter);
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
            panic!("the marks of a picture were never read");
        };
        let picture = || {
            under_way(&["first", "second", "second"]);
            finish();
        };
        // Pictures of other tests are measured too, and read the same clock.
        let own_items = || -> Vec<serde_json::Value> {
            let own = |item: &serde_json::Value| {
                item["graphics"]["passes"].as_array().is_some_and(|passes| passes.iter().any(|p| p["name"] == "first"))
            };
            take_items().into_iter().filter(own).collect()
        };
        measure(None);
        picture();
        assert_eq!(take(), Taken::default(), "nobody measures");
        measure(Some(Arc::new(Seven)));
        picture();
        let taken = take();
        picture();
        let items = own_items();
        assert_eq!(items.len(), 1, "{items:?}");
        assert_eq!((&items[0]["type"], &items[0]["graphics"]["kind"]), (&"trace".into(), &"picture".into()));
        assert_eq!(items[0]["graphics"]["startNs"], 7);
        assert!(own_items().is_empty(), "taken once");
        measure(None);
        measure(Some(Arc::new(Ticking::default())));
        picture();
        let told = own_items();
        let told = &told[0]["graphics"];
        let [start, encode, heard] = ["startNs", "encodeNs", "heardNs"].map(|field| told[field].as_u64().unwrap_or(0));
        assert!(encode >= 1 && start > encode && heard >= 1, "{told}");
        measure(None);
        measure(Some(Arc::new(Seven)));
        let timed_apart = || {
            begin(device, "job");
            let is = apart();
            OPEN.with(|slot| slot.borrow_mut().take());
            is
        };
        // Jobs of other tests may count in between.
        let some = (0..APART * 4).filter(|_| timed_apart()).count();
        assert!((1..=8).contains(&some), "{some} of {} jobs were timed dispatch by dispatch", APART * 4);
        let wide = SECTION as usize * 2 + 22;
        for _ in 0..SETS * SECTIONS as usize {
            under_way(&vec!["crowd"; wide]);
            finish();
        }
        let crowds: Vec<_> = take().times.into_iter().filter(|t| t.passes.iter().any(|p| p.name == "crowd")).collect();
        assert_eq!(crowds.len(), SETS * SECTIONS as usize, "sections that were read time the next pictures");
        for crowd in &crowds {
            assert_eq!(
                (crowd.passes[0].count as usize, crowd.untimed),
                (wide, 0),
                "one picture spans several sections"
            );
            assert!(crowd.ns < 1_000_000_000, "marks of the picture before are not counted: {crowd:?}");
        }
        let mut held: Vec<Section> = Vec::new();
        while held.len() < SETS * SECTIONS as usize {
            held.extend(std::iter::from_fn(|| meter().section(device)));
            device.poll(wgpu::PollType::Poll).expect("the card answers");
        }
        take();
        under_way(&["first", "second", "second"]);
        let without = take();
        meter().free.append(&mut held);
        measure(None);
        assert!(
            without.dropped > 0 && without.times.is_empty(),
            "with no section left a picture runs untimed: {without:?}"
        );
        let made = meter().made.iter().find(|(of, _)| *of == **device).map_or(0, |m| m.1);
        assert!(made <= SETS, "{made}");
        let own: Vec<_> =
            taken.times.iter().filter(|t| t.start_ns == 7 && t.passes.iter().any(|p| p.name == "first")).collect();
        assert_eq!(own.len(), 1, "{taken:?}");
        let mut names: Vec<_> = own[0].passes.iter().map(|p| (p.name.as_str(), p.count)).collect();
        names.sort_unstable();
        assert_eq!((own[0].kind, names), ("picture", vec![("first", 1), ("second", 2)]));
    }
}
